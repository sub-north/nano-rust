# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run's flow (run_flow): the steps a run took, the path through its stages, where it is now and
who is working, read from the run's records for a page that assumes no order of stages.

The journals here are written by hand in the shape job_tools writes them (session, decision, start
and op lines); test_run_dashboard's live tests serve the same model from a real run."""
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from nanolize import run_dashboard as rd
from nanolize import run_flow

CONTROLLER = {"strategy": {"name": "controller", "owner_attends": False}}
FIXED = {"strategy": {"name": "fixed"}}
TIME = "2026-11-14T10:00:%02d+00:00"


def session(seq, reason="start", number=1):
    return {"kind": "session", "seq": seq, "session": number, "reason": reason, "time": TIME % seq}


def decision(seq, number, tools, outcome="applied", default=None, advice=None, **extra):
    calls = [{"tool": tool, "params": {}} for tool in tools]
    return {"kind": "decision", "seq": seq, "session": 1, "tool": "controller", "caller": "strategy:controller", "time": TIME % seq,
            "outcome": outcome, "result": {"round": number, "outcome": outcome, "calls": calls if outcome == "applied" else [],
                                           "dropped": [], "default": default or (tools[0] if tools else None),
                                           "advice": advice and {"action": advice}, "tokens": 110, "duration_seconds": 1.2, **extra}}


def start(seq, tool, number=None, index=0, caller="strategy:controller", **params):
    ref = {"ref": {"round": number, "index": index}} if number else {}
    return {"kind": "start", "seq": seq, "process": None,
            "op": {"kind": "op", "session": 1, "tool": tool, "caller": caller, "params": params, "started_at": TIME % seq,
                   "candidate": None, **ref}}


def op(seq, tool, outcome="done", number=None, index=0, status="ok", caller="strategy:controller", started=None, **extra):
    ref = {"ref": {"round": number, "index": index}} if number else {}
    return {"kind": "op", "seq": seq, "session": 1, "tool": tool, "caller": caller, "status": status, "outcome": outcome,
            "params": extra.pop("params", {}), "result": extra.pop("result", {}), "started_at": TIME % (started or seq),
            "duration_seconds": 1.5, **({"id": "op-" + str(started)} if started else {}), **ref, **extra}


def job(status="running", phases=("queued", "controller"), **extra):
    return {"job_id": "a" * 32, "status": status, "phase": phases[-1],
            "events": [{"phase": phase, "message": phase, "time": ""} for phase in phases], **extra}


def view(job_record=None, discover="done", scope="done", review=True, steps=None, progress=None):
    value = {"stages": {"discover": {"status": discover, **({"steps": steps} if steps is not None else {})},
                        "scope": {"status": scope}},
             "review": {"review_id": "b" * 32, "status": "ready"} if review else None, "job": job_record,
             "progress": progress or {}}
    value["model"] = rd.stage_model(value)
    return value


def flow(job_record, journal, config=CONTROLLER, **options):
    return run_flow.build(view(job_record, **options), journal, config)


def names(steps, kind="tool"):
    return [step["tool"] for step in steps if step["kind"] == kind]


# A controller job that froze its contract in one batch, wrote, compared, repaired and compared again.
FREEZE = ("create_workspace", "capture_baseline", "design_leaf_tests", "capture_baseline", "seal_contract")
REPAIRED = [
    session(1),
    decision(2, 1, FREEZE),
    *[op(3 + index, tool, "created" if index == 0 else "done", 1, index) for index, tool in enumerate(FREEZE)],
    decision(8, 2, ["run_agent", "save_candidate", "compare_behavior"], advice="initial"),
    op(9, "run_agent", "completed", 2, 0, params={"role": "implement", "instructions": "SECRET INSTRUCTIONS"},
       result={"mode": "initial", "attempt": 1, "exit_code": 0}),
    op(10, "save_candidate", "done", 2, 1, artifacts=[{"id": "candidate-1", "kind": "candidate", "sha256": "0" * 64}]),
    op(11, "compare_behavior", "regressed", 2, 2, candidate="candidate-1",
       result={"scope": "full", "failed_checks_total": 1, "failed_checks": ["check-1"], "failed_capabilities": ["core"]}),
    decision(12, 3, ["get_feedback_history", "run_agent", "save_candidate", "compare_behavior"], advice="behavior_repair",
             default="run_agent"),
    op(13, "get_feedback_history", "page", 3, 0, candidate="candidate-1"),
]


class CatalogTests(unittest.TestCase):
    def test_every_registered_tool_has_a_stage_and_an_actor_the_catalog_lists(self):
        catalog = run_flow.catalog(rd.STAGES)
        from nanolize.job_tools import tools
        stages, actors = {stage["id"] for stage in catalog["stages"]}, {actor["id"] for actor in catalog["actors"]}
        self.assertEqual([stage["id"] for stage in catalog["stages"]], rd.STAGE_IDS)
        self.assertEqual(set(catalog["tools"]), {spec.name for spec in tools()})
        for name, entry in catalog["tools"].items():
            self.assertIn(entry["stage"], stages, name)
            self.assertIn(entry["actor"], actors, name)
        actor = lambda name: catalog["tools"][name]["actor"]
        self.assertEqual([actor(name) for name in ("run_agent", "run_workspace_agents", "design_leaf_tests",
                                                    "compare_behavior", "check_installation", "save_candidate")],
                         ["author", "author", "test_agents", "verifier", "verifier", "worker"])
        self.assertNotIn("write_test_facts", run_flow.TOOL_TITLES)  # no step writes test facts
        self.assertEqual(next(item["does"] for item in catalog["actors"] if item["id"] == "test_agents"), "Design leaf tests")
        # Choosing what to deliver opens the delivery; a query never moves the run, a workspace author does.
        self.assertEqual(catalog["tools"]["select_candidate"]["stage"], "deliver")
        moves = lambda name: catalog["tools"][name]["moves"]
        self.assertEqual([moves("get_run_state"), moves("evaluate_acceptance"), moves("run_workspace_agents"), moves("deliver")],
                         [False, False, True, True])
        self.assertTrue(catalog["tools"]["get_run_state"]["query"])

    def test_the_catalog_names_every_tool_stage_and_discovery_step_for_someone_new_to_the_run(self):
        # The page showed tool ids (seal_contract, run_agent) and step ids (env, doctor) to a reader who had
        # read neither docs/job-tools.md nor the skill. Each now has a few words; the id stays the handle.
        catalog = run_flow.catalog(rd.STAGES)
        from nanolize.job_tools import tools
        self.assertEqual(set(run_flow.TOOL_TITLES), {spec.name for spec in tools()}, "a tool without a title, or a title of no tool")
        titles = [entry["title"] for entry in catalog["tools"].values()]
        self.assertEqual(len(set(titles)), len(titles), "two tools the page could not tell apart")
        for name, entry in catalog["tools"].items():
            self.assertRegex(entry["title"], r"^[A-Z][A-Za-z' ]{3,39}$", name)
            self.assertNotIn("_", entry["title"], name)
        self.assertEqual((catalog["tools"]["compare_behavior"]["title"], catalog["tools"]["run_agent"]["title"]),
                         ("Compare with the original", "Author call"))
        self.assertEqual(set(run_flow.STAGE_DOES), set(rd.STAGE_IDS))
        self.assertTrue(all(stage["does"] and len(stage["does"]) <= 60 for stage in catalog["stages"]), catalog["stages"])
        self.assertEqual(set(catalog["host_steps"]), set(rd.DISCOVER_STEP_IDS))
        # The index step is named for what it is, not for the tool that builds it, and binding the manifest to
        # the index is a step of its own, after the contract and before the plan.
        self.assertEqual(list(catalog["host_steps"]), ["env", "evidence", "graph", "manifest", "knowledge", "bind", "plan", "audit", "doctor"])
        self.assertEqual((catalog["host_steps"]["graph"], catalog["host_steps"]["bind"]), ("Structure index", "Bind to the index"))
        self.assertNotRegex(" ".join(catalog["host_steps"].values()).lower(), "graphify|codegraph")

    def test_the_progress_tools_description_names_the_step_ids_the_page_places(self):
        # The host agent learns the ids from the description of record_run_progress. A step added to the page and
        # not named there has an id nobody is told (the description once could have gone on listing eight of nine).
        import ast
        import re
        from pathlib import Path
        source = (Path(__file__).resolve().parents[1] / "src" / "nanolize" / "mcp_server.py").read_text(encoding="utf-8")
        tool = next(node for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.FunctionDef) and node.name == "record_run_progress")
        named = re.search(r"ids (.*?) place a step", " ".join(ast.get_docstring(tool).split())).group(1)
        self.assertEqual(re.findall(r"[a-z]+", named.replace(" and ", ", ")), list(run_flow.HOST_STEPS))

    def test_every_actor_stands_in_a_layer_the_catalog_lists_and_work_passes_down_them(self):
        catalog = run_flow.catalog(rd.STAGES)
        layers = [layer["id"] for layer in catalog["layers"]]
        self.assertEqual(layers, ["people", "entry", "orchestration", "tools", "called"])
        self.assertEqual({actor["id"]: actor["layer"] for actor in catalog["actors"]},
                         {"owner": "people", "host": "entry", "controller": "orchestration", "policy": "orchestration", "worker": "tools",
                          "author": "called", "test_agents": "called", "verifier": "called"})
        # A layer says how work reaches it from the one above; nothing hands work to the first.
        self.assertEqual(["arrives" in layer for layer in catalog["layers"]], [False, True, True, True, True])
        # Whoever does a tool's work is called by a tool, or is the worker that runs it.
        placed = {actor["id"]: actor["layer"] for actor in catalog["actors"]}
        self.assertEqual({placed[entry["actor"]] for entry in catalog["tools"].values()}, {"tools", "called"})

    def test_a_new_tool_and_a_stage_only_it_declares_need_no_entry_here(self):
        spec = lambda name, stage, effects, neutral=False: SimpleNamespace(name=name, stage=stage, effects=effects, neutral=neutral,
                                                                           summary="Audit the licences. And more.")
        added = [spec("audit_licences", "licences", ("execute_checks", "write_evidence")),
                 spec("summarize", "verify", ("read_state",), True), spec("ask_model", "licences", ("invoke_runner",))]
        saved = run_flow._CATALOG
        self.addCleanup(setattr, run_flow, "_CATALOG", saved)
        run_flow._CATALOG = None
        with mock.patch("nanolize.job_tools.tools", return_value=added):
            catalog = run_flow.catalog(rd.STAGES)
        # A stage and a tool nobody named here are shown by their ids: no purpose, no title.
        self.assertEqual(catalog["stages"][-1], {"id": "licences", "title": "Licences", "role": "other", "does": ""})
        self.assertEqual(catalog["tools"]["audit_licences"], {"stage": "licences", "actor": "verifier", "title": "", "moves": True,
                                                              "query": False, "summary": "Audit the licences"})
        self.assertEqual((catalog["tools"]["ask_model"]["actor"], catalog["tools"]["summarize"]["moves"]), ("author", False))
        # Its calls are drawn like any other: a visit of the new stage, after the listed ones.
        journal = [session(1), decision(2, 1, ["audit_licences"]), start(3, "audit_licences", 1)]
        with mock.patch.object(run_flow, "_CATALOG", catalog):
            built = flow(job(), journal)
        self.assertEqual((built["focus"]["stage"], built["focus"]["actor"], built["visits"][-1]["stage"]),
                         ("licences", "verifier", "licences"))
        self.assertIn({"id": "licences", "state": "active", "visits": 1}, built["stages"])


class BeforeTheJobTests(unittest.TestCase):
    def test_the_host_agents_steps_and_the_wait_for_submit(self):
        steps = [{"id": "env", "status": "done"}, {"id": "evidence", "status": "active"}, {"label": "Asked about a fixture", "status": "done"}]
        mapping = run_flow.build(view(discover="active", scope="pending", review=False, steps=steps))
        self.assertEqual([(step["name"], step["state"], step["actor"]) for step in mapping["steps"]],
                         [("env", "done", "host"), ("evidence", "active", "host"), (None, "done", "host")])
        self.assertEqual(mapping["steps"][2]["label"], "Asked about a fixture")
        self.assertEqual((mapping["focus"]["state"], mapping["focus"]["actor"], mapping["focus"]["stage"], mapping["focus"]["what"]),
                         ("active", "host", "discover", "evidence"))
        self.assertEqual([visit["stage"] for visit in mapping["visits"]], ["discover"])
        self.assertEqual(mapping["path"], {"direction": "down", "actors": ["owner", "host"]}, "the host agent works for the owner")
        waiting = run_flow.build(view(scope="active"))
        self.assertEqual(waiting["path"], {"direction": "up", "actors": ["host", "owner"]}, "the review waits for the owner's Submit")
        self.assertEqual((waiting["focus"]["state"], waiting["focus"]["actor"], waiting["focus"]["what"]), ("attention", "owner", "submit"))
        lanes = {lane["actor"]: lane["state"] for lane in waiting["lanes"]}
        self.assertEqual((lanes["owner"], lanes["host"], lanes["controller"], lanes["author"]), ("attention", "idle", "pending", "pending"))
        self.assertEqual([m["id"] for m in waiting["milestones"] if m["reached"]], ["mapped"])
        self.assertEqual(run_flow.build(view(discover="pending", scope="pending", review=False))["steps"], [])

    def test_an_unattended_runs_submit_is_the_host_agents_step_and_waits_for_nobody(self):
        """A real unattended run (tqdm, 2026-11-24) drew "owner: submitted the scope", and for the seconds
        before the job existed the page said it waited for its owner's Submit: the host agent submits such a
        run with the review's code, and nobody is asked."""
        alone = view(scope="active")
        alone["review"]["unattended"] = True
        waiting = run_flow.build(alone)
        submit = waiting["steps"][-1]
        self.assertEqual((submit["kind"], submit["name"], submit["actor"], submit["by"], submit["state"], submit.get("unattended")),
                         ("owner", "submit", "host", "host", "active", True))
        self.assertEqual((waiting["focus"]["state"], waiting["focus"]["actor"], waiting["focus"]["stage"], waiting["focus"]["what"]),
                         ("active", "host", "scope", "submit"))
        self.assertEqual(waiting["path"], {"direction": "down", "actors": ["owner", "host"]})  # the host agent works; nobody is waited for
        lanes = {lane["actor"]: lane["state"] for lane in waiting["lanes"]}
        self.assertEqual((lanes["owner"], lanes["host"]), ("pending", "active"))  # the owner has no part in it
        done = view({"status": "running", "phase": "preparing", "events": []})
        done["review"]["unattended"] = True
        submitted = run_flow.build(done, [], CONTROLLER)["steps"]
        self.assertEqual([(step["name"], step["actor"], step["state"], step.get("unattended")) for step in submitted if step.get("stage") == "scope"],
                         [("review", "host", "done", None), ("submit", "host", "done", True)])
        # An attended run is as before: the owner's step.
        attended = run_flow.build(view({"status": "running", "phase": "preparing", "events": []}), [], CONTROLLER)["steps"]
        self.assertEqual([(step["actor"], "unattended" in step) for step in attended if step.get("name") == "submit"], [("owner", False)])


class ControllerJobTests(unittest.TestCase):
    def test_a_round_before_any_tool_is_the_jobs_first_stage_and_the_controllers_turn(self):
        built = flow(job(), [session(1)])
        self.assertEqual((built["focus"]["actor"], built["focus"]["what"], built["focus"]["round"], built["focus"]["stage"]),
                         ("controller", "choosing", 1, "freeze"))
        self.assertEqual([visit["stage"] for visit in built["visits"]], ["discover", "scope", "freeze"])
        states = {stage["id"]: stage["state"] for stage in built["stages"]}
        self.assertEqual((states["scope"], states["freeze"], states["rewrite"]), ("done", "active", "pending"))
        lanes = {lane["actor"]: lane["state"] for lane in built["lanes"]}
        self.assertEqual((lanes["controller"], lanes["worker"], lanes["owner"], lanes["policy"]), ("active", "waiting", "away", "off"))
        self.assertEqual(built["path"], {"direction": None, "actors": ["controller"]}, "a controller chooses by itself")

    def test_the_running_call_is_the_focus_and_the_rest_of_its_batch_waits_in_order(self):
        journal = REPAIRED + [start(14, "run_agent", 3, 1, role="repair", capabilities=["core"], instructions="SECRET INSTRUCTIONS")]
        built = flow(job(phases=("queued", "controller", "refactoring")), journal)
        steps = built["steps"]
        focus = steps[built["focus"]["step"]]
        self.assertEqual((built["focus"]["actor"], built["focus"]["stage"], built["focus"]["what"], built["focus"]["by"]),
                         ("author", "rewrite", "run_agent", "controller"))
        self.assertEqual((focus["state"], focus["round"], focus["detail"]), ("active", 3, {"role": "repair", "capabilities": 1}))
        queued = [step for step in steps if step["state"] == "queued"]
        self.assertEqual([(step["tool"], step["round"], step["index"]) for step in queued],
                         [("save_candidate", 3, 2), ("compare_behavior", 3, 3)])
        self.assertEqual(steps[-2:], queued, "what waits comes after everything that started")
        # The path: one lap to the first comparison, a second one for the repair; what is planned is not walked.
        path = [(visit["stage"], visit["lap"], visit["state"]) for visit in built["visits"]]
        self.assertEqual(path, [("discover", 0, "done"), ("scope", 0, "done"), ("freeze", 0, "done"), ("rewrite", 0, "done"),
                                ("verify", 0, "done"), ("rewrite", 1, "active"), ("verify", 1, "queued")])
        self.assertEqual(built["laps"], 2)
        states = {stage["id"]: (stage["state"], stage["visits"]) for stage in built["stages"]}
        self.assertEqual((states["freeze"], states["rewrite"], states["verify"], states["deliver"]),
                         (("done", 1), ("active", 2), ("looped", 1), ("pending", 0)))
        lanes = {lane["actor"]: lane["state"] for lane in built["lanes"]}
        self.assertEqual((lanes["author"], lanes["controller"], lanes["worker"], lanes["verifier"]), ("active", "waiting", "waiting", "idle"))
        # The hand-over in flight: the controller chose the call, the worker runs it, the author does its work.
        self.assertEqual(built["path"], {"direction": "down", "actors": ["controller", "worker", "author"]})
        # The worker runs every tool: the author's call is its step too, and each call counts once for it.
        last = {lane["actor"]: (lane["last"], lane["steps"]) for lane in built["lanes"]}
        self.assertEqual(last["worker"][0], built["focus"]["step"])
        self.assertEqual(last["worker"][1], 1 + sum(1 for step in steps if step["kind"] == "tool" and step["state"] != "queued"),
                         "its launch and every call that has started")
        # A lookup joins the visit the run is in and moves nothing.
        lookup = next(step for step in steps if step.get("tool") == "get_feedback_history")
        self.assertEqual((lookup["moves"], built["visits"][lookup["visit"]]["stage"]), (False, "verify"))

    def test_a_step_is_ids_enums_and_counts_only(self):
        journal = REPAIRED + [start(14, "run_agent", 3, 1, role="repair", capabilities=["core"], instructions="SECRET INSTRUCTIONS")]
        text = json.dumps(flow(job(), journal))
        for private in ("SECRET INSTRUCTIONS", "check-1", '"core"', "sha256"):
            self.assertNotIn(private, text)
        compare = next(step for step in flow(job(), journal)["steps"] if step.get("tool") == "compare_behavior" and step["state"] == "done")
        self.assertEqual((compare["outcome"], compare["tone"], compare["candidate"], compare["detail"]),
                         ("regressed", "bad", "candidate-1", {"scope": "full", "failed_checks_total": 1}))
        saved = next(step for step in flow(job(), journal)["steps"] if step.get("tool") == "save_candidate" and step["state"] == "done")
        self.assertEqual((saved["made"], saved["tone"], saved["seconds"]), ("candidate-1", "good", 1.5))

    def test_rounds_name_what_they_chose_and_whether_the_advice_was_followed(self):
        journal = REPAIRED + [decision(14, 4, [], outcome="unavailable", default="run_agent")]
        rounds = [step for step in flow(job(), journal)["steps"] if step["kind"] == "round"]
        self.assertEqual([(step["round"], step["state"], step["followed"]) for step in rounds],
                         [(1, "done", True), (2, "done", True), (3, "done", False), (4, "blocked", None),
                          (5, "active", None)])  # the fifth is being chosen now
        self.assertEqual((rounds[2]["advice"], rounds[2]["tools"][:2], rounds[2]["tokens"]),
                         ("behavior_repair", ["get_feedback_history", "run_agent"], 110))
        self.assertEqual((rounds[3]["outcome"], rounds[3]["tone"]), ("unavailable", "warn"))

    def test_the_advised_step_of_a_controller_job_is_the_fixed_orders(self):
        journal = [session(1), decision(2, 1, [], outcome="unavailable", default="create_workspace"),
                   op(3, "create_workspace", "created", caller="strategy:fixed"), start(4, "design_leaf_tests", caller="strategy:fixed")]
        built = flow(job(), journal)
        self.assertEqual([step["by"] for step in built["steps"] if step["kind"] == "tool"], ["policy", "policy"])
        lanes = {lane["actor"]: lane["state"] for lane in built["lanes"]}
        self.assertEqual((built["focus"]["actor"], lanes["policy"], lanes["test_agents"]), ("test_agents", "idle", "active"))

    def test_selecting_and_delivering_are_the_delivery(self):
        journal = REPAIRED[:11] + [decision(12, 3, ["select_candidate", "deliver"]), op(13, "select_candidate", "selected", 3, 0),
                                   start(14, "deliver", 3, 1)]
        built = flow(job(), journal)
        self.assertEqual((built["focus"]["stage"], built["focus"]["actor"], built["visits"][-1]["stage"], built["laps"]),
                         ("deliver", "worker", "deliver", 1))
        self.assertEqual(built["path"], {"direction": "down", "actors": ["controller", "worker"]}, "a tool the worker runs by itself")
        ended = flow(job("completed_with_gaps", ("queued", "controller", "completed")), journal[:-1] + [op(15, "deliver", "completed_with_gaps", 3, 1, started=14)])
        self.assertEqual((ended["focus"]["state"], ended["focus"]["what"], ended["focus"]["stage"]), ("ended", "completed_with_gaps", "deliver"))
        self.assertFalse(any(step["state"] in {"queued", "active"} for step in ended["steps"]))
        self.assertTrue(all(lane["state"] in {"idle", "off"} for lane in ended["lanes"]))
        self.assertEqual(ended["path"], {"direction": None, "actors": []}, "nothing is in flight once the run has ended")

    def test_a_paused_job_waits_for_its_owner_where_it_stopped(self):
        paused = job("paused", ("queued", "controller", "refactoring", "paused"),
                     pause={"reason": "awaiting_clarification", "awaiting": ["clarification-1"]})
        built = flow(paused, REPAIRED, config={"strategy": {"name": "controller", "owner_attends": True}})
        self.assertEqual(built["focus"], {"state": "attention", "actor": "owner", "stage": "verify", "what": "awaiting_clarification",
                                          "awaiting": ["clarification-1"]})
        lanes = {lane["actor"]: lane["state"] for lane in built["lanes"]}
        self.assertEqual(lanes["owner"], "attention")
        self.assertEqual({stage["id"]: stage["state"] for stage in built["stages"]}["verify"], "paused")
        self.assertEqual(built["path"], {"direction": "up", "actors": ["worker", "owner"]}, "the job waits for the one above it")

    def test_a_job_that_has_run_no_tool_is_where_its_events_say(self):
        # The trial of the job's runners comes before any tool: the job is in its first stage, and waits there when it fails.
        trying = flow(job(phases=("queued", "preparing")), [])
        self.assertEqual((trying["focus"]["stage"], {stage["id"]: stage["state"] for stage in trying["stages"]}["freeze"]), ("freeze", "active"))
        failed = flow(job("paused", ("queued", "preparing", "paused"), pause={"reason": "runner_trial_failed", "awaiting": []}), [])
        states = {stage["id"]: stage["state"] for stage in failed["stages"]}
        self.assertEqual((failed["focus"]["stage"], failed["focus"]["what"], states["scope"], states["freeze"]),
                         ("freeze", "runner_trial_failed", "done", "paused"))

    def test_a_resume_is_the_owners_and_a_new_launch(self):
        steps = flow(job(), [session(1), op(2, "create_workspace", "created", caller="strategy:fixed"), session(3, "resume", 2)])["steps"]
        launches = [(step["name"], step["by"]) for step in steps if step["kind"] == "session"]
        self.assertEqual(launches, [("start", "worker"), ("resume", "owner")])

    def test_milestones_and_budgets(self):
        progress = {"freeze": {"checkpoint": {"phase": "edited", "attempt": 1}}, "counters": {"author_attempts": 2, "author_tokens": 2040},
                    "limits": {"max_attempts": None, "job_timeout": 7200, "deadline_epoch": 1000.0, "max_total_tokens": 50000},
                    "strategy": {"name": "controller", "rounds": 3, "max_rounds": 100, "tokens": 330, "owner_attends": False},
                    "attempts": [], "ledger": {"operations": [], "candidates": [{"id": "candidate-1", "accepted": False},
                                                                             {"id": "candidate-2", "accepted": True}]}}
        built = flow(job(), REPAIRED, progress=progress)
        self.assertEqual([m["id"] for m in built["milestones"] if m["reached"]], ["mapped", "submitted", "sealed", "candidate", "accepted"])
        self.assertEqual(built["budgets"], {"rounds": {"used": 3, "limit": 100}, "author_calls": {"used": 2, "limit": None},
                                            "tokens": {"used": 2370, "limit": 50000},
                                            "seconds": {"limit": 7200, "deadline_epoch": 1000.0}, "tool_calls": 9})
        delivered = flow(job("delivered_with_failures", ("queued", "completed")), REPAIRED, progress=progress)
        self.assertEqual(delivered["milestones"][-1], {"id": "delivered", "title": "Delivered", "reached": True, "state": "failed"})

    def test_a_long_run_keeps_its_newest_steps_and_says_how_many_it_left_out(self):
        journal = [session(1)]
        for number in range(1, 260):
            journal += [decision(len(journal) + 1, number, ["get_run_state"]), op(len(journal) + 2, "get_run_state", "snapshot", number)]
        journal.append(start(len(journal) + 1, "create_workspace", 260))
        with mock.patch.object(run_flow, "MAX_STEPS", 50):
            built = flow(job(), journal)
        self.assertEqual((len(built["steps"]), built["omitted_steps"] > 400), (50, True))
        self.assertEqual(built["steps"][built["focus"]["step"]]["tool"], "create_workspace")
        self.assertEqual([step["n"] for step in built["steps"]], list(range(built["omitted_steps"], built["omitted_steps"] + 50)))
        for visit in built["visits"]:
            self.assertTrue(all(0 <= position < 50 for position in visit["steps"]))
        for lane in built["lanes"]:
            self.assertTrue(lane["last"] is None or 0 <= lane["last"] < 50)


class FixedJobTests(unittest.TestCase):
    def test_a_fixed_job_shows_what_it_journaled_and_what_its_phase_says_is_running(self):
        journal = [session(1)] + [op(2 + index, tool, "done", caller="strategy:fixed")
                                  for index, tool in enumerate(("create_workspace", "prepare_environment", "capture_baseline", "seal_contract"))]
        built = flow(job(phases=("queued", "preparing", "baseline", "refactoring")), journal, config=FIXED)
        self.assertEqual(built["strategy"], "fixed")
        running = built["steps"][built["focus"]["step"]]
        self.assertEqual((running["tool"], running["state"], running["inferred"], running["by"], built["focus"]["actor"]),
                         ("run_agent", "active", True, "policy", "author"))
        self.assertEqual(running["detail"], {"mode": "initial"}, "what the call is for, as the pipeline's events say")
        self.assertEqual([visit["stage"] for visit in built["visits"]][-2:], ["freeze", "rewrite"])
        lanes = {lane["actor"]: lane["state"] for lane in built["lanes"]}
        self.assertEqual((lanes["controller"], lanes["policy"], lanes["author"]), ("off", "waiting", "active"))
        self.assertEqual(built["path"], {"direction": "down", "actors": ["policy", "worker", "author"]}, "the fixed order names the step")
        # A controller job never infers: its journal names every call as it starts.
        between = flow(job(phases=("queued", "controller", "preparing")), journal[:2])
        self.assertFalse(any(step.get("inferred") for step in between["steps"]))


    def test_a_phase_stands_for_its_tool_only_until_that_tool_has_ended_in_it(self):
        # A fixed job stays in "verifying" after its comparison: it checks an installation nobody configured,
        # records its decision and starts the delivery. The page said the comparison was still running.
        def fixed(seq, tool, outcome="done", **extra):
            return op(seq, tool, outcome, caller="strategy:fixed", **extra)
        phases = (("queued", 1), ("preparing", 2), ("baseline", 4), ("refactoring", 7), ("verifying", 10))
        record = {**job(), "phase": "verifying", "events": [{"phase": phase, "message": phase, "time": TIME % at} for phase, at in phases]}
        frozen = [session(1), fixed(2, "create_workspace"), fixed(4, "capture_baseline"), fixed(6, "seal_contract"),
                  fixed(7, "run_agent", "completed"), fixed(9, "save_candidate")]
        comparing = flow(record, frozen, config=FIXED)
        running = comparing["steps"][comparing["focus"]["step"]]
        self.assertEqual((running["tool"], running.get("inferred"), comparing["focus"]["actor"]), ("compare_behavior", True, "verifier"))
        # The comparison ended in this phase: nothing is known to run, and the job is said to be where it is.
        compared = flow(record, [*frozen, fixed(11, "compare_behavior", "regressed")], config=FIXED)
        self.assertFalse(any(step.get("inferred") for step in compared["steps"]))
        self.assertEqual((compared["focus"]["actor"], compared["focus"]["stage"], compared["focus"]["what"]),
                         ("worker", "verify", "verifying"))
        self.assertEqual(compared["laps"], 1)
        # A comparison that ended before the phase began is an earlier round's: this round's is running.
        again = {**record, "events": [*record["events"], {"phase": "refactoring", "message": "", "time": TIME % 20},
                                      {"phase": "verifying", "message": "", "time": TIME % 30}]}
        repaired = flow(again, [*frozen, fixed(11, "compare_behavior", "regressed"), fixed(20, "run_agent", "completed"),
                                fixed(25, "save_candidate")], config=FIXED)
        self.assertEqual(repaired["steps"][repaired["focus"]["step"]]["tool"], "compare_behavior")
        self.assertTrue(repaired["steps"][repaired["focus"]["step"]]["inferred"])

    def test_a_call_that_had_nothing_to_do_takes_the_run_nowhere(self):
        # The fixed order asks for the installation check after every comparison, also in a job whose
        # owner configured none: such a call is counted apart and is no step the run moved by.
        journal = [session(1), op(2, "create_workspace", caller="strategy:fixed"), op(3, "seal_contract", caller="strategy:fixed"),
                   op(4, "run_agent", "completed", caller="strategy:fixed"), op(5, "save_candidate", caller="strategy:fixed"),
                   op(6, "compare_behavior", "checks_passed", caller="strategy:fixed"),
                   op(7, "check_installation", "not_configured", caller="strategy:fixed"),
                   op(8, "deliver", "succeeded", caller="strategy:fixed")]
        built = flow(job("succeeded", ("queued", "completed")), journal, config=FIXED)
        steps = {step["tool"]: step for step in built["steps"] if step["kind"] == "tool"}
        self.assertEqual([(name, steps[name].get("off"), steps[name]["moves"]) for name in ("check_installation", "compare_behavior")],
                         [("check_installation", True, False), ("compare_behavior", None, True)])
        self.assertEqual([visit["stage"] for visit in built["visits"] if not visit["host"]], ["freeze", "rewrite", "verify", "deliver"])
        self.assertEqual(built["steps"][built["visits"][-2]["steps"][-1]]["tool"], "check_installation", "it stays a step of the visit it ran in")
        self.assertEqual(built["laps"], 1)


class PerformanceAcceptanceTests(unittest.TestCase):
    """compare_performance, the one tool only a job with performance acceptance on runs: its step
    shows the outcome and counts of the comparison, and a job without the switch draws nothing of it."""

    # The tool's answer as the journal keeps it (performance_evidence.result): counts, and the failed
    # criteria by id with their capability.
    RESULT = {"outcome": "failed", "artifact": "performance-3", "criteria": 7, "passed": 5, "slower": 2, "error": 0,
              "timed_out": 0, "inconclusive": 0, "widened": 1, "not_criteria": 2, "failed_total": 2, "place": "slurm",
              "failed": [{"id": "perf-1", "capability": "core", "kind": "time", "slower_percent": 43.0, "allowed_percent": 20,
                          "clock": "processor"},
                         {"id": "perf-3", "capability": "extra", "kind": "count", "result": "bound_exceeded"}]}

    def fixed(self, seq, tool, outcome="done", **extra):
        return op(seq, tool, outcome, caller="strategy:fixed", **extra)

    def test_the_comparison_is_a_step_of_the_verification_with_its_outcome_and_counts(self):
        journal = REPAIRED[:11] + [decision(12, 3, ["compare_performance"]),
                                   op(13, "compare_performance", "failed", 3, 0, candidate="candidate-1", result=self.RESULT)]
        built = flow(job(), journal)
        step = next(step for step in built["steps"] if step.get("tool") == "compare_performance")
        self.assertEqual((step["stage"], step["actor"], step["outcome"], step["tone"], step["moves"], step["candidate"]),
                         ("verify", "verifier", "failed", "bad", True, "candidate-1"))
        self.assertEqual(step["detail"], {"criteria": 7, "slower": 2, "failed_total": 2})
        # Which benchmarks failed, and of which capability, stays in the journal.
        for private in ("perf-1", "perf-3", '"core"', "bound_exceeded"):
            self.assertNotIn(private, json.dumps(built))

    def test_a_comparison_that_measured_nothing_is_no_pass(self):
        self.assertEqual([run_flow.tone(value) for value in ("passed", "failed", "inconclusive", "no_criteria", "not_evaluated")],
                         ["good", "bad", "warn", "warn", "warn"])

    def test_a_fixed_job_that_is_measuring_shows_the_comparison_as_the_step_that_runs(self):
        phases = (("queued", 1), ("preparing", 2), ("refactoring", 7), ("verifying", 10), ("performance", 13))
        record = {**job(), "phase": "performance",
                  "events": [{"phase": phase, "message": phase, "time": TIME % at} for phase, at in phases]}
        journal = [session(1), self.fixed(2, "create_workspace"), self.fixed(6, "seal_contract"), self.fixed(7, "run_agent", "completed"),
                   self.fixed(9, "save_candidate"), self.fixed(11, "compare_behavior", "checks_passed")]
        measuring = flow(record, journal, config=FIXED)
        running = measuring["steps"][measuring["focus"]["step"]]
        self.assertEqual((running["tool"], running["state"], running.get("inferred"), measuring["focus"]["actor"],
                          measuring["focus"]["stage"]), ("compare_performance", "active", True, "verifier", "verify"))
        # Once the journal holds the comparison, nothing is said to run any more.
        measured = flow(record, [*journal, self.fixed(14, "compare_performance", "passed")], config=FIXED)
        self.assertFalse(any(step.get("inferred") for step in measured["steps"]))

    def test_a_job_without_performance_acceptance_draws_no_step_of_the_comparison(self):
        # Called by hand on such a job the tool answers "disabled": it is counted apart and moves nothing.
        journal = [session(1), self.fixed(2, "create_workspace"), self.fixed(3, "seal_contract"), self.fixed(4, "run_agent", "completed"),
                   self.fixed(5, "save_candidate"), self.fixed(6, "compare_behavior", "checks_passed"),
                   op(7, "compare_performance", "disabled", caller="owner", result={"outcome": "disabled"}),
                   self.fixed(8, "deliver", "succeeded")]
        built = flow(job("succeeded", ("queued", "completed")), journal, config=FIXED)
        step = next(step for step in built["steps"] if step.get("tool") == "compare_performance")
        self.assertEqual((step.get("off"), step["moves"], step["detail"]), (True, False, {}))
        # The same job without that call has the same path, and its steps say nothing of performance.
        without = flow(job("succeeded", ("queued", "completed")), journal[:6] + journal[7:], config=FIXED)
        self.assertEqual([visit["stage"] for visit in built["visits"]], [visit["stage"] for visit in without["visits"]])
        self.assertNotIn("performance", json.dumps(without))

    def test_a_comparison_in_a_job_whose_project_declares_no_performance_had_nothing_to_do(self):
        # Such a job has the switch on and measures what the project declares, which is nothing: the tool
        # answers "not_declared" and measures nothing. That is no step of the run, and neither a pass nor a warning.
        journal = [session(1), self.fixed(2, "create_workspace"), self.fixed(3, "seal_contract"), self.fixed(4, "run_agent", "completed"),
                   self.fixed(5, "save_candidate"), self.fixed(6, "compare_behavior", "checks_passed"),
                   self.fixed(7, "compare_performance", "not_declared", candidate="candidate-1", result={"outcome": "not_declared"}),
                   self.fixed(8, "deliver", "succeeded")]
        built = flow(job("succeeded", ("queued", "completed")), journal, config=FIXED)
        step = next(step for step in built["steps"] if step.get("tool") == "compare_performance")
        self.assertEqual((step.get("off"), step["moves"], step["outcome"], step["tone"], step["detail"]),
                         (True, False, "not_declared", "neutral", {}))
        self.assertEqual(run_flow.tone("not_declared"), "neutral")
        for colored in (run_flow.GOOD, run_flow.BAD, run_flow.WARN):
            self.assertNotIn("not_declared", colored)
        # The run takes the path it takes without that call.
        without = flow(job("succeeded", ("queued", "completed")), journal[:6] + journal[7:], config=FIXED)
        self.assertEqual([visit["stage"] for visit in built["visits"]], [visit["stage"] for visit in without["visits"]])
        self.assertEqual(built["laps"], without["laps"])


class ServedTests(unittest.TestCase):
    def test_tone_reads_an_outcome_whatever_tool_reported_it(self):
        self.assertEqual([run_flow.tone(value) for value in ("checks_passed", "regressed", "not_configured", "measured", None)],
                         ["good", "bad", "warn", "neutral", "neutral"])


if __name__ == "__main__":
    unittest.main()
