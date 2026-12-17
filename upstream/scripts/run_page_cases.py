#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run page with pair and parallel switched on and off: one page that plays five timelines.

    python scripts/run_page_cases.py build [--output docs/run-page-cases.html] [--real VIEW.json,GRAPH.json ...]

What the page shows is the run page itself (run_page_demo.render: its markup, styles and scripts
with a player bar). What it is fed here is NOT a recording of real jobs: the four timelines are
written by hand in this file, one project and one course of a job under each combination of the
two switches, so that the four can be read side by side:

    single      pair off, parallel off    one job; its mainline writes each layer's scopes in a group
    parallel    pair off, parallel on     one job; the controller is asked before the first author call
                                          and tries two repairs at once
    pair        pair on,  parallel off    a main job that freezes, a draft job that writes meanwhile
    pair-par    pair on,  parallel on     the same, and the draft job goes on to compare and repair

and a fifth beside them, the course of ``pair`` on a machine without a scheduler:

    local-pair  pair on, both jobs here   a pair on one machine, started with carry=auto and a path, and with
                                          untested=drop: its events and its delivery's result hold what the
                                          page shows of kept code, of what the edition leaves out, of the size's
                                          parts and of the pair (LOCAL)

Each moment of a timeline is a journal in the shape job_tools writes it (session, decision, start
and op lines) with the records a job keeps beside it (the ledger's groups, layers and candidates,
the design's sessions, a running comparison's count of its checks). The page's model is made of them by the page's own code
(run_dashboard.stage_model, run_flow.build, run_flow.draft_flow): nothing of a step's place, state
or sentence is written here. The times are a job's times as one may run (a design of a quarter of
an hour, an author of ten minutes), not measured ones.

``--real`` adds one more scenario: a moment of a real run, as its run page served it
(run_dashboard.run_view as JSON) with its function graph; given again, a further moment. Whole real runs, rebuilt from
their trajectories, are docs/run-page-demo.html (scripts/run_page_trajectory.py).

    python scripts/run_page_demo.py refresh docs/run-page-cases.html   # after changing an asset of the page
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

T0 = datetime(2026, 11, 23, 2, 0, 0, tzinfo=timezone.utc)  # when the job was submitted
MAINLINE, CONTROLLER = "strategy:fixed", "strategy:controller"


def iso(seconds):
    return (T0 + timedelta(seconds=seconds)).isoformat()


# ------------------------------------------------------------------ the project
# Seven leaves in three groups; four scopes in two dependency layers (scope-3 and scope-4 build on the
# first layer's). Three leaves have no valid test of their own, so the freeze designs tests for them.
NODES = [("confkit", "confkit", None, []), ("core", "Core", "confkit", []),
         ("reader", "Read values", "core", ["confkit/reader.py"]), ("schema", "Schema validation", "core", ["confkit/schema.py"]),
         ("merge", "Layered merge", "core", ["confkit/merge.py"]), ("io", "Input and output", "confkit", []),
         ("loaders", "File loaders", "io", ["confkit/loaders.py"]), ("export", "Export", "io", ["confkit/export.py"]),
         ("cli", "Command line", "confkit", []), ("commands", "Commands", "cli", ["confkit/cli.py"]),
         ("completion", "Shell completion", "cli", ["confkit/completion.py"])]
LEAVES = [name for name, _, _, files in NODES if files]
SCOPES = {"scope-1": ["reader", "schema"], "scope-2": ["merge"], "scope-3": ["loaders", "export"], "scope-4": ["commands", "completion"]}
LAYERS = [["scope-1", "scope-2"], ["scope-3", "scope-4"]]
DESIGNED = ["merge", "export", "completion"]  # the leaves without a valid test when the baseline is captured
TESTS = {"reader": ["reads_a_stored_key", "missing_key_takes_the_default", "keeps_zero"], "schema": ["rejects_a_wrong_type", "accepts_a_nested_table"],
         "merge": ["later_layer_wins", "tables_merge_key_by_key"], "loaders": ["loads_toml", "loads_json", "names_the_file_of_an_error"],
         "export": ["exports_text_unchanged", "exports_numbers_as_text"], "commands": ["get_prints_the_value", "set_writes_the_file"],
         "completion": ["completes_keys"]}
REGRESSED = "export"  # the leaf whose check fails in the first comparison


def graph(job, rounds, sealed):
    """The function graph as run_dashboard._function_graph gives it: the capabilities, a check a leaf, and the
    comparisons made so far (``rounds``: [(number, mode, failing leaf or None)]). Before the seal the three
    leaves the design writes tests for have none that is valid."""
    nodes = [{"id": name, "label": label, "parent": parent, "required": name in ("confkit", "core", "reader"), "in_scope": True,
              "locked": False, "uncovered": False, "leaf_test": "missing" if name in DESIGNED and not sealed else None,
              "leaf_test_problems": ["no_behavioral_knockout_failure"] if name in DESIGNED and not sealed else [],
              "description": "", "depends_on": [], "files": files, "features": []} for name, label, parent, files in NODES]
    checks = [{"name": leaf + "-suite", "group": "retained", "role": "original", "compare": "exit", "capabilities": [leaf], "adapts": None,
               "tests": ["tests/test_%s.py::test_%s" % (leaf, test) for test in TESTS[leaf]], "tests_total": len(TESTS[leaf]), "named": [],
               "usable": True, "mixed": False, "uninspected": False, "baseline": "passed", "baseline_status": "passed",
               "baseline_failed_tests": []} for leaf in LEAVES]
    if sealed:
        checks += [{"name": "contract-%s-1" % leaf, "group": "retained", "role": "contract", "compare": "exit", "capabilities": [leaf],
                    "adapts": None, "tests": ["tests/nanolize_designed/%s/test_contract_1.py" % leaf], "tests_total": 2,
                    "named": ["tests/nanolize_designed/%s/test_contract_1.py::test_%s" % (leaf, test) for test in ("public_behavior", "edge_case")],
                    "usable": True, "mixed": False, "uninspected": False, "baseline": "passed", "baseline_status": "passed",
                    "baseline_failed_tests": []} for leaf in DESIGNED]
    made = [{"n": number, "mode": mode, "complete": True, "status": "regressed" if failing else "checks_passed", "decision": None,
             "rejected": False, "checks": {check["name"]: ({"status": "failed", "failed_tests": check["tests"][:1]}
                                                           if failing and failing in check["capabilities"] and check["role"] == "original"
                                                           else {"status": "passed"}) for check in checks}}
            for number, mode, failing in rounds]
    return {"schema_version": 1, "available": True, "job_id": job["job_id"], "version": "%s-%d-%d" % (job["job_id"][:8], len(rounds), sealed),
            "job": {"status": job["status"], "phase": job["phase"], "attempt": len(rounds)}, "nodes": nodes, "checks": checks,
            "rounds": made, "truncated": False, "provisional": False}


# ------------------------------------------------------------------ a job's course
def op(tool, start, end, outcome="done", *, by=MAINLINE, round=None, index=0, follow=None, params=None, result=None, made=None,
       on=None, sessions=()):
    """One tool call of a job's course. ``sessions``: what works at the same time inside it, each with when
    it starts and ends after the call began (a group's requests: scope, role; a design's designers: leaf, round)."""
    return {"tool": tool, "start": start, "end": end, "outcome": outcome, "by": by, "round": round, "index": index, "follow": follow,
            "params": params or {}, "result": result or {}, "made": made, "on": on, "sessions": list(sessions)}


def designers(first, second):
    """A design's sessions: one a leaf at once in round 1, then, after its trial and its review, the leaves
    that go back to their designer. (leaf, round, start, end)."""
    return [{"leaf": leaf, "round": 1, "start": 2, "end": end} for leaf, end in first] + [
        {"leaf": leaf, "round": 2, "start": start, "end": end} for leaf, start, end in second]


def freeze(at=0):
    """The freeze of a job that designs tests: workspace, baseline, design, the baseline again with the designed
    tests, and the seal. Ends ``at`` + 1415."""
    return [op("create_workspace", at, at + 20, "created", result={"readiness": "ready", "capabilities": len(NODES), "retained_checks": len(LEAVES)}),
            op("capture_baseline", at + 20, at + 260, "ready", result={"usable": True, "missing_leaves": 3, "executed_checks": len(LEAVES)}),
            op("design_leaf_tests", at + 260, at + 1160, sessions=designers(
                [("merge", 440), ("export", 350), ("completion", 560)], [("export", 702, 890)]),
               result={"sessions": {"started": 4, "completed": 4, "failed": {}}, "committed": {"tests": 3}, "recapture_owed": True}),
            op("capture_baseline", at + 1160, at + 1400, "ready", result={"usable": True, "missing_leaves": 0, "executed_checks": len(LEAVES) + 3}),
            op("seal_contract", at + 1400, at + 1415, result={"caps": []})]


def draft_freeze(at):
    """A draft job's own freeze: it records the original for its authors and designs nothing. Ends ``at`` + 275."""
    return [op("create_workspace", at, at + 20, "created", result={"readiness": "ready", "capabilities": len(NODES), "retained_checks": len(LEAVES)}),
            op("capture_baseline", at + 20, at + 260, "ready", result={"usable": True, "missing_leaves": 3, "executed_checks": len(LEAVES)}),
            op("seal_contract", at + 260, at + 275, result={"caps": []})]


def group(start, layer, ends, made, *, by=MAINLINE, round=None, follow=None, kind="split", role="implement", base=None):
    """A parallel group: the scopes of one layer written at once (split), or two repairs of one scope tried at
    once (speculate). ``ends``: when each request's author ends, after the group began. ``made``: the candidates
    its requests saved and, for a split, the merged one."""
    scopes = LAYERS[layer - 1] if kind == "split" else [REPAIR_SCOPE, REPAIR_SCOPE]
    requests = [{"role": role, "scope": scope} for scope in scopes]
    entries = [{"request": number, "scope": scope, "workspace_id": "workspace-%012x" % (start * 16 + number), "status": "completed",
                "outcome": "completed", "exit_code": 0, "mode": "initial" if role == "implement" else "behavior_repair", "role": role,
                "changes": {"added": 2 if role == "implement" else 0, "modified": 0 if role == "implement" else 1, "removed": 0},
                "candidate_id": candidate, "seconds": float(end - 6)} for number, (scope, end, candidate) in enumerate(zip(scopes, ends, made), 1)]
    result = {"outcome": "done", "group": kind, "base": base, "role": role, "mode": entries[0]["mode"], "requests": entries,
              **({"candidate_id": made[-1], "merge": {"outcome": "done", "candidate_id": made[-1], "parts": []}} if kind == "split"
                 else {"candidates": list(made)})}
    return op("run_parallel_agents", start, start + max(ends) + 10, by=by, round=round, follow=follow,
              params={"group": kind, "requests": requests, **({"base": base} if base else {})}, result=result, made=made[-1],
              sessions=[{"scope": scope, "role": role, "start": 6, "end": end, "candidate": candidate}
                        for scope, end, candidate in zip(scopes, ends, made)])


REPAIR_SCOPE = next(scope for scope, leaves in SCOPES.items() if REGRESSED in leaves)


def compare(start, end, failing, on, **options):
    return op("compare_behavior", start, end, "regressed" if failing else "checks_passed", on=on,
              result={"scope": "full", "failures": 1 if failing else 0, "failed_checks_total": 1 if failing else 0,
                      "executed_checks": len(LEAVES) + 3, "unverified_checks": 0}, **options)


# The four courses. Times are seconds after the Submit; a main job's freeze ends at 1415.
def single():
    """One job, parallel off: the mainline writes the first implementation layer by layer, each layer's scopes
    in a group; the controller is first asked after the first comparison and repairs with one author."""
    ops = [*freeze(),
           group(1420, 1, [585, 370], ["candidate-1", "candidate-2", "candidate-3"]),
           group(2030, 2, [590, 350], ["candidate-4", "candidate-5", "candidate-6"]),
           compare(2640, 2880, True, "candidate-6"),
           op("run_agent", 2890, 3250, "completed", by=CONTROLLER, round=1, params={"role": "repair", "scope": REPAIR_SCOPE}, on="candidate-6"),
           op("save_candidate", 3250, 3260, by=CONTROLLER, round=1, index=1, made="candidate-7"),
           compare(3262, 3500, False, "candidate-7", by=CONTROLLER, round=1, index=2),
           op("deliver", 3505, 3530, "succeeded", by=CONTROLLER, round=2, on="candidate-7", params={"require": "succeeded"})]
    rounds = [(2884, 1, ["run_agent", "save_candidate", "compare_behavior"], "behavior_repair"), (3502, 2, ["deliver"], "deliver")]
    return {"ops": ops, "rounds": rounds, "parallel": False}


def parallel():
    """One job, parallel on: the controller is asked before each author call of the first implementation, and
    tries two repairs of the failing scope at once (speculate), then restores and compares the one it keeps."""
    ops = [*freeze(),
           group(1422, 1, [585, 370], ["candidate-1", "candidate-2", "candidate-3"], by=CONTROLLER, round=1),
           group(2034, 2, [590, 350], ["candidate-4", "candidate-5", "candidate-6"], by=CONTROLLER, round=2),
           compare(2644, 2884, True, "candidate-6", by=CONTROLLER, round=2, index=1),
           group(2894, 2, [330, 290], ["candidate-7", "candidate-8"], by=CONTROLLER, round=3, kind="speculate", role="repair", base="candidate-6"),
           op("restore_candidate", 3240, 3246, by=CONTROLLER, round=4, params={"candidate_id": "candidate-8"}, made="candidate-9"),
           compare(3248, 3486, False, "candidate-9", by=CONTROLLER, round=4, index=1),
           op("deliver", 3490, 3515, "succeeded", by=CONTROLLER, round=4, index=2, on="candidate-9", params={"require": "succeeded"})]
    rounds = [(1417, 1, ["run_parallel_agents"], "initial"), (2030, 2, ["run_parallel_agents", "compare_behavior"], "initial"),
              (2888, 3, ["run_parallel_agents"], "behavior_repair"), (3236, 4, ["restore_candidate", "compare_behavior", "deliver"], "behavior_repair")]
    return {"ops": ops, "rounds": rounds, "parallel": True}


def pair():
    """Two jobs, parallel off: while the main job freezes (and designs tests), the draft job writes the first
    implementation, layer by layer. The main job imports it once its contract is sealed and compares it itself."""
    draft = [*draft_freeze(8),
             group(290, 1, [585, 370], ["candidate-1", "candidate-2", "candidate-3"]),
             group(900, 2, [470, 350], ["candidate-4", "candidate-5", "candidate-6"]),
             op("finish_draft", 1392, 1398, "ready")]
    ops = [*freeze(),
           op("import_draft", 1416, 1432, "imported", made="candidate-1", result={"candidate_id": "candidate-1"}),
           compare(1434, 1674, True, "candidate-1"),
           op("run_agent", 1684, 2044, "completed", by=CONTROLLER, round=1, params={"role": "repair", "scope": REPAIR_SCOPE}, on="candidate-1"),
           op("save_candidate", 2044, 2054, by=CONTROLLER, round=1, index=1, made="candidate-2"),
           compare(2056, 2294, False, "candidate-2", by=CONTROLLER, round=1, index=2),
           op("deliver", 2299, 2324, "succeeded", by=CONTROLLER, round=2, on="candidate-2", params={"require": "succeeded"})]
    rounds = [(1678, 1, ["run_agent", "save_candidate", "compare_behavior"], "behavior_repair"), (2296, 2, ["deliver"], "deliver")]
    return {"ops": ops, "rounds": rounds, "parallel": False, "draft": {"ops": draft, "rounds": [], "ends": 1398}}


def pair_parallel():
    """Two jobs, parallel on: the draft job's controller chooses its groups, and the draft job does not end with
    its first implementation: it compares it with its own baseline and repairs what fails until the main job
    seals. The main job has sealed and waits while that repair ends, then imports and compares itself."""
    draft = [*draft_freeze(8),
             group(292, 1, [485, 370], ["candidate-1", "candidate-2", "candidate-3"], by=CONTROLLER, round=1),
             group(800, 2, [440, 350], ["candidate-4", "candidate-5", "candidate-6"], by=CONTROLLER, round=2),
             compare(1254, 1390, True, "candidate-6", by=CONTROLLER, round=2, index=1),
             op("run_agent", 1398, 1590, "completed", by=CONTROLLER, round=3, params={"role": "repair", "scope": REPAIR_SCOPE}, on="candidate-6"),
             op("save_candidate", 1590, 1598, by=CONTROLLER, round=3, index=1, made="candidate-7"),
             op("finish_draft", 1600, 1606, "ready", by=CONTROLLER, round=3, index=2)]
    draft_rounds = [(286, 1, ["run_parallel_agents"], "initial"), (796, 2, ["run_parallel_agents", "compare_behavior"], "initial"),
                    (1393, 3, ["run_agent", "save_candidate", "finish_draft"], "behavior_repair")]
    ops = [*freeze(),
           op("import_draft", 1416, 1622, "imported", made="candidate-1", result={"candidate_id": "candidate-1"}),
           compare(1624, 1862, False, "candidate-1"),
           op("deliver", 1870, 1895, "succeeded", by=CONTROLLER, round=1, on="candidate-1", params={"require": "succeeded"})]
    rounds = [(1866, 1, ["deliver"], "deliver")]
    return {"ops": ops, "rounds": rounds, "parallel": True, "draft": {"ops": draft, "rounds": draft_rounds, "ends": 1606}}


# What the fifth timeline adds to the course of ``pair``: the pair is two jobs on this machine (no scheduler), and
# the run was started with carry=auto,confkit/tables.py and untested=drop. These are the
# records the page reads for it, in the shapes the job writes them: the public pair record, events with their
# codes, and the delivery's result. The capabilities the result names beyond the seven leaves (a table, device
# kernels, a plug-in loader, a shim, a second backend) are example data of these blocks: no step of the timeline
# works on them and the function graph does not draw them.
LOCAL = {
    "pair": {"place": "here", "processes": "by_instruction", "warnings": ["This machine has 4 cores and 24 GB: two jobs share them."]},
    # (seconds after the Submit, phase, codes, message)
    "says": [
        (0, "queued", ["pair_started", "local_pair", "processes_by_instruction"],
         "This run is two jobs on this machine: this one freezes the contract and verifies, and a draft job writes the first "
         "implementation meanwhile on a second copy, at low priority. A session cannot be given a process space of its own here, so "
         "every session of both jobs is told in its prompt to leave other processes alone."),
        (150, "baseline", ["check_rerun_after_signal"], "A check of the baseline ended by a signal and is run again once before it counts."),
        (1165, "baseline", ["beside_draft_job"],
         "Lost beside the draft job: the check merge-suite timed out on the original while the draft job's authors were writing."),
        (1402, "baseline", ["untested_capabilities_carried_in_freeze", "untested_environment_advice"],
         "Kept as the original's: plugins (the test environment could not import it: repair the environment and run again) and "
         "shim (it cannot be verified here, and kept code imports it)."),
        (1404, "baseline", ["untested_capabilities_dropped"],
         "Not in this edition: metal (cannot be verified on this machine). To keep it, write untested=keep or put its path into carry=."),
        (2300, "publishing", ["session_commands_read"],
         "The commands of 14 sessions were read: 2 of 380 list, inspect or signal processes, 1 of them stops processes by name."),
    ],
    "result": {
        "size": {"metric": "tokens", "baseline_tokens": 18400, "total_tokens": 6900, "retained_percent": 37.5},
        "repository_size": {"metric": "tokens", "baseline_tokens": 24400, "total_tokens": 12900, "retained_percent": 100 * 12900 / 24400,
                            "carried_tokens": 6000, "carried_files": 5, "counted_files": 5},
        "size_parts": {"rewritten": {"original_tokens": 15300, "delivered_tokens": 6900},
                       "dropped": {"tokens": 3100, "capabilities": ["metal"]}, "carried": {"tokens": 6000, "files": 5}},
        "carried_files": {"files": 5, "bytes": 41200,
                          "capabilities": [{"capability": "tables", "reason": "owner_choice"}, {"capability": "kernels", "reason": "kept_by_rule"}],
                          "without_valid_test": [], "by_choice": ["tables"], "by_rule": ["kernels"], "files_without_reason": 0},
        "untested_capabilities": {"policy": "drop", "carried": ["plugins", "shim"], "rewritten": [], "dropped": ["metal"],
                                  "by_cause": {"environment": ["plugins"], "hardware": ["metal"], "no_valid_test": ["shim"]},
                                  "carried_in_freeze": ["plugins", "shim"], "dropped_in_freeze": ["metal"], "needed_by_kept": ["shim"],
                                  "advice": "Repair the test environment and run again: plugins could not be imported here."},
        "dropped_capabilities": [{"capability": "metal", "reason": "needs_gpu", "group": "hardware", "when": "freeze", "files": 2, "tokens": 3100}],
        "carry_candidates": [
            {"paths": ["confkit/metal"], "files": 2, "tokens": 3100, "kind": "device_kernel", "by_rule": True, "capabilities": ["metal"],
             "hint": "2 .metal files under the declared inputs"},
            {"paths": ["confkit/_speed.c"], "files": 1, "tokens": 900, "kind": "compiled", "by_rule": False, "capabilities": ["reader"],
             "hint": "a C extension without device source"}],
        "carry_suggestions": [{"capability": "export", "paths": ["confkit/export.py"], "why": "performance_still_failed"}],
        # The check of the names kept files import from rewritten code (job_tools.joins.delivered): one name was
        # missing in an earlier candidate and an author repaired it; the build definitions lost a compile option.
        "carried_joins": {"checked_files": 5, "imports": 23, "missing": [], "missing_total": 0, "repaired": 1, "status": "passed",
                          "guards": ["a name used as an attribute", "an import built at run time", "behavior at the join"],
                          "compile_options": {"status": "differ", "only_in_original": ["-O3"], "only_in_delivery": [],
                                              "build_files": {"original": ["setup.py"], "delivery": ["setup.py"]},
                                              "note": "A comparison of the option marks in the build definitions."}},
        # What the delivery lacks against the original (delivery_lacks.shown): the rows of each list, the counts, the notes.
        "lacks": {"status": "computed",
                  "files_gone": ["confkit/compat.py", "confkit/metal/blur.metal", "confkit/metal/scale.metal"], "files_gone_tokens": 3400,
                  "module_paths_gone": [{"path": "confkit/compat.py", "module": "confkit.compat", "public_names": 2,
                                         "moved_to": {"confkit/loaders.py": ["load_old"]}, "defined_nowhere": ["legacy_load"], "contract_names": 0}],
                  "public_names_gone": [{"path": "confkit/compat.py", "name": "legacy_load", "kind": "function", "used_by": "nothing"}],
                  "contract_names_gone": [],
                  "hardware_decisions_changed": [{"path": "confkit/export.py", "function": "pick_backend", "state": "fewer_decisions",
                                                  "decisions": {"original": 3, "delivered": 2}, "file_decisions": {"original": 4, "delivered": 3},
                                                  "markers": ["device_string"]}],
                  "counts": {"files_gone": 3, "module_paths_gone": 1, "public_names_gone": 1, "contract_names_gone": 0,
                             "hardware_decisions_changed": 1},
                  "limit": 50, "omitted": {"files_gone": 0, "module_paths_gone": 0, "public_names_gone": 0, "contract_names_gone": 0,
                                           "hardware_decisions_changed": 0},
                  "note": "Names that only the original's own helpers use are not listed.",
                  "hardware_note": "A row is a reminder to look, not a finding."},
        # The pair (job_tools.pair.local_result): of its sessions' commands, which session of which job and role ran
        # how many of which kind; no command's text is in a result.
        "pair": {"place": "here", "processes": "by_instruction", "draft_job_id": "d2" * 16,
                 "beside_draft": [{"gate": "baseline", "item": "merge-suite", "reason": "timed_out"}],
                 "session_commands": {"sessions": 14, "commands": 380,
                                      "list": [{"job": "main", "role": "designer", "session": "merge", "rule": "ps", "count": 1}],
                                      "signal_by_name": [{"job": "draft", "role": "author", "session": "scope-3", "rule": "pkill", "count": 1}],
                                      "signal_by_id": []},
                 "warnings": ["This machine has 4 cores and 24 GB: two jobs share them."]},
    },
}


def local_pair():
    """Two jobs on one machine: the course of ``pair`` where no scheduler is installed, with the records of LOCAL
    beside it (the public pair record, the events' codes, the delivery's result)."""
    return {**pair(), "local": LOCAL}


CASES = {
    "single": ("pair off · parallel off", single,
               "One job. Its mainline freezes the contract (the test design runs one session a leaf, with any setting), then writes "
               "the first implementation layer by layer: the two scopes of a layer at once, in a group. The controller is first "
               "asked after the first comparison, and repairs with one author."),
    "parallel": ("pair off · parallel on", parallel,
                 "One job. With parallel mode on the controller is asked before each author call of the first implementation "
                 "(R1, R2 over the groups), and it tries two repairs of the failing scope at once (R3, speculate), then restores "
                 "the one that passes."),
    "pair": ("pair on · parallel off", pair,
             "Two jobs. While the main job freezes the contract and designs tests, the draft job writes the first implementation "
             "in a clone of its own: the two rows of lap 1. The main job imports the draft's code once its contract is sealed "
             "and compares it itself."),
    "pair-par": ("pair on · parallel on", pair_parallel,
                 "Two jobs, both with parallel mode on. The draft job's controller chooses its groups, and the draft job goes on "
                 "after its first implementation: it compares and repairs until the main job seals. Watch the main job wait at "
                 "the import while the draft job's repair ends."),
    "local-pair": ("pair on · no scheduler · carry=auto and a path · untested=drop", local_pair,
                   "Two jobs on one machine: with pair on and no scheduler both run here, and stage 03 says how their sessions' processes "
                   "are kept apart. The run was started with carry=auto and a path, and with untested=drop. Go to the last frame: "
                   "the first thing under the status is what this edition does not include; then both size figures with what the tokens "
                   "are made of, and what is kept as the original's, group by group. Stage 06 lists the candidates to keep with the text "
                   "to type, the pair's session commands and what the delivery lacks. The kept and left-out capabilities are example "
                   "data: the function graph does not draw them."),
}
HAND = " (A timeline written by hand: see scripts/run_page_cases.py.)"
# The same titles and notes for the Chinese page (the player's 中文 button).
CHINESE = {
    "single": ("pair 关 · parallel 关",
               "一个作业。主线冻结契约（测试设计总是一个叶节点一个会话，与开关无关），然后按层写第一版实现：同一层的两个 scope 在一个并行组里同时写。"
               "第一次对比之后才第一次询问 controller，它用一个 author 修复。"),
    "parallel": ("pair 关 · parallel 开",
                 "一个作业。打开并行模式后，第一版实现的每次 author 调用之前都会先问 controller（R1、R2 选了两个并行组）；"
                 "修复时它同时试两个版本（R3，投机），再恢复通过的那个。"),
    "pair": ("pair 开 · parallel 关",
             "两个作业。主作业冻结契约、设计测试的同时，草稿作业在自己的克隆里写第一版实现：第 1 圈的两行。"
             "主作业封存契约后导入草稿的代码，并自己做对比。"),
    "pair-par": ("pair 开 · parallel 开",
                 "两个作业，都打开并行模式。草稿作业的 controller 自己选并行组；写完第一版后草稿作业不结束，继续对比和修复，直到主作业封存。"
                 "可以看到主作业封存后停在“导入”那一步，等草稿作业的修复结束。"),
    "local-pair": ("pair 开 · 没有调度器 · carry=auto 加一个路径 · untested=drop",
                   "一台机器上的两个作业：pair 开而没有调度器时，两个作业都在本机，阶段 03 写明两边会话的进程是怎么隔开的。"
                   "这次运行写了 carry=auto、一个路径和 untested=drop。拖到最后一帧：状态下面第一句是“这一版不包含”；接着是两个比例和体积的三部分，"
                   "以及按原因分组的“原样保留”。阶段 06 列出候选和要写的文字、会话跑过的进程命令、相对原版少了什么。"
                   "保留和不包含的那几项功能是示例数据，功能图里不画。"),
}
HAND_ZH = "（手写的时间线，不是真实运行的录制：见 scripts/run_page_cases.py。）"
# What the page says of itself under "What this page shows", in both languages.
ABOUT = [
    ["This is the run page itself (its own scripts and styles). What feeds it here is written by hand, not recorded: one project's job "
     "under each combination of pair and parallel, as journals from which the page's own code makes its model. Choose a scenario and "
     "press Play, or drag the slider.",
     "这就是 run 页面本身（它自己的脚本和样式）。喂给它的数据是手写的，不是录制的：同一个项目的作业在 pair、parallel 四种组合下各走一遍，"
     "写成日志，页面的模型由页面自己的代码从日志算出。选一个场景后点播放，或拖动滑块。"],
    ["Flow: a step with sessions that work at the same time lists them under it, each by its name with a dot for its state: a "
     "test design's designers (one a leaf), a parallel group's authors (one a scope). In a pair the draft job is a second row of "
     "lap 1, joined to the main job's row by a rail at the left.",
     "流程：带并行会话的步骤会在下面列出每个会话的名字和状态点：测试设计是一个叶节点一个会话，并行组是一个 scope 一个 author。"
     "pair 时草稿作业是第 1 圈的第二行，左侧的竖线把两个作业的行连成一组。"],
    ["Compare with the original: while it runs, a line under the step says how many of its checks have their result, of how many, "
     "and how many may run at once: one at a time with parallel off, up to sixteen with it on.",
     "与原版比较：运行时步骤下面有一行进度，写明已有结果的检查数、总数，以及同时最多跑几项：parallel 关时一次一项，开时最多 16 项。"],
    ["Function graph (under the stage detail): the capabilities somebody works on now are framed (working on it, queued, done in "
     "this step), with what is done to them; in a pair a frame says when it is the draft job's author.",
     "功能图（阶段详情下方）：此刻有人在处理的能力会加框（正在处理、排队、这一步里已完成），并写明在做什么；"
     "pair 时会注明是草稿作业的 author。"],
    ["Compare the four at the same step: the test design is the same in all of them; the groups are the mainline's with parallel off "
     "and the controller's (R1, R2 ...) with it on; with pair on the first implementation is the draft job's, and the main job imports it.",
     "四个场景可以对着同一步看：测试设计在四种情况下都一样；并行组在 parallel 关时是主线的步骤，开时由 controller 选（R1、R2……）；"
     "pair 开时第一版实现由草稿作业写，主作业导入。"],
    ["The fifth timeline is the pair again, on a machine without a scheduler, with records of what a delivery keeps as the original's, "
     "leaves out and counts: the top of its last frame and its stages 03 and 06 show the blocks for them. A job without those records "
     "(the other four) shows none of them.",
     "第五条时间线还是配对，但在一台没有调度器的机器上，并带着“原样保留、这一版不包含、体积怎么算”的记录：最后一帧的顶部，以及阶段 03 和 06，"
     "显示的就是这些栏目。没有这些记录的作业（前四条）一栏也不显示。"],
]

PHASES = {"create_workspace": "preparing", "capture_baseline": "baseline", "design_leaf_tests": "baseline", "seal_contract": "baseline",
          "run_agent": "refactoring", "run_parallel_agents": "workspace_agents", "save_candidate": "refactoring",
          "restore_candidate": "restoring", "import_draft": "refactoring", "finish_draft": "refactoring",
          "compare_behavior": "verifying", "deliver": "publishing"}
SAYS = {"create_workspace": "Creating isolated original and candidate worktrees.",
        "capture_baseline": "Capturing the original baseline in the original's worktree.",
        "design_leaf_tests": "Designing tests for 3 selected leaves without a valid test.",
        "seal_contract": "Sealing the contract.", "run_agent": "An author writes.", "run_parallel_agents": "A group of authors writes, each in a workspace of its own.",
        "save_candidate": "Saving the candidate.", "restore_candidate": "Restoring a candidate.",
        "import_draft": "Waiting for the draft job's code, then importing it.", "finish_draft": "The draft job hands over what it wrote.",
        "compare_behavior": "Comparing the candidate with the original.", "deliver": "Delivering."}


def journal(course, t):
    """The job's journal at ``t``, as job_tools writes it: a start line for a call that began, the op line once
    it ended (which carries the id of its start line), and a decision line for each controller round."""
    lines, entries = [{"kind": "session", "seq": 1, "session": 1, "reason": "start", "time": iso(0)}], []
    for number, item in enumerate(course["ops"]):
        entries.append((item["start"], 0, number, item))
        entries.append((item["end"], 1, number, item))
    for at, number, tools, advice in course["rounds"]:
        entries.append((at, 2, number, (number, tools, advice)))
    seq, started = 1, {}
    for at, kind, number, item in sorted(entries, key=lambda entry: (entry[0], entry[1] != 1, entry[2])):
        if at > t:
            continue
        seq += 1
        if kind == 2:
            number, tools, advice = item
            lines.append({"kind": "decision", "seq": seq, "session": 1, "tool": "controller", "caller": CONTROLLER, "time": iso(at),
                          "outcome": "applied", "result": {"round": number, "outcome": "applied", "calls": [{"tool": tool, "params": {}} for tool in tools],
                                                           "dropped": [], "default": tools[0], "advice": {"action": advice}, "tokens": 4200 + 310 * number,
                                                           "duration_seconds": 21.0 + number}})
            continue
        ref = {"ref": {"round": item["round"], "index": item["index"], **({"follow": item["follow"]} if item["follow"] is not None else {})}} \
            if item["round"] is not None else {}
        base = {"kind": "op", "session": 1, "tool": item["tool"], "caller": item["by"], "params": item["params"],
                "started_at": iso(item["start"]), "candidate": item["on"], **ref}
        if kind == 0:
            started[number] = seq
            lines.append({"kind": "start", "seq": seq, "process": None, "op": base})
        else:
            made = [{"id": item["made"], "kind": "candidate", "sha256": "0" * 64}] if item["made"] else []
            lines.append({**base, "seq": seq, "id": "op-%d" % started[number], "status": "ok", "outcome": item["outcome"],
                          "result": item["result"], "duration_seconds": float(item["end"] - item["start"]), "artifacts": made})
    return lines


def op_ids(course):
    """Each call's operation id, as its start line gives it, whatever the moment."""
    ids = {}
    for line in journal(course, 10 ** 9):
        if line["kind"] == "start":
            ids[len(ids)] = "op-%d" % line["seq"]
    return ids


def session_state(item, entry, t):
    began, ended = item["start"] + entry["start"], item["start"] + entry["end"]
    return "waiting" if t < began else "running" if t < ended else "ended"


def records(course, t, ids):
    """What the job keeps beside its journal at ``t``, as the page's progress reads it (run_dashboard._job_progress):
    the freeze's records with the design's sessions, and the ledger's groups, layers and candidates."""
    done = [item for item in course["ops"] if item["end"] <= t]
    live = [item for item in course["ops"] if item["start"] <= t < item["end"]]
    tools = [item["tool"] for item in done]
    captured, sealed = tools.count("capture_baseline"), "seal_contract" in tools
    design = next((item for item in course["ops"] if item["tool"] == "design_leaf_tests" and item["start"] <= t), None)
    freeze_record = {
        "worktree": "create_workspace" in tools, "prepare": None,
        "readiness": {"status": "ready", "issues": 0, "selected_source_leaves": len(LEAVES), "covered_source_leaves": len(LEAVES),
                      "uncovered_source_leaves": 0, "output_contract_checks": 2, "usable_checks": len(LEAVES), "mixed_checks": 0,
                      "retired_checks": 0} if "create_workspace" in tools else None,
        "baseline": {"status": "ready", "checks": {"passed": len(LEAVES) + (3 if captured > 1 else 0), "not_run": 0, "failed": 0},
                     "total": len(LEAVES) + (3 if captured > 1 else 0)} if captured else None,
        "authoring": None,
        "leaf_tests": {"status": "ready", "valid": len(LEAVES) - (0 if captured > 1 else 3), "missing": 0 if captured > 1 else 3, "exempted": 0,
                       "missing_ids": [] if captured > 1 else DESIGNED} if captured else None,
        "designed_tests": None, "bundle": None, "checkpoint": {"phase": "frozen", "attempt": 0} if sealed else None, "design_calls": [],
        "workspace": {"readiness": "ready", "readiness_issues": [],
                      "freeze_steps": [name for name in dict.fromkeys(item["tool"] for item in course["ops"])
                                       if name in ("create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract")],
                      "leaf_test_policy": {"design": design is not None, "strict": False, "knockout_scope": "declared", "scenarios": "designed"}}
        if "create_workspace" in tools else None,
        "usability": {"usable": True, "problems": [], "problems_total": 0, "leaves_without_valid_test": [] if captured > 1 else DESIGNED,
                      "missing_leaves": 0 if captured > 1 else 3} if captured else None}
    if design is not None:
        position = course["ops"].index(design)
        rows = [{"leaf": entry["leaf"], "round": entry["round"], "batch": 1, "state": session_state(design, entry, t),
                 "status": "completed" if t >= design["start"] + entry["end"] else None}
                for entry in design["sessions"] if t >= design["start"] + entry["start"]]
        if rows:
            freeze_record["design_sessions"] = {"operation": ids[position], "sessions": rows}
    groups, written, calls, candidates = [], {}, {}, []
    for position, item in enumerate(course["ops"]):
        if item["start"] > t:
            continue
        ended = item["end"] <= t
        if item["tool"] == "run_parallel_agents":
            kind, requests = item["params"]["group"], []
            for number, entry in enumerate(item["sessions"], 1):
                state = "ended" if ended else session_state(item, entry, t)
                requests.append({"request": number, "scope": entry["scope"], "capabilities": SCOPES[entry["scope"]], "role": entry["role"],
                                 "workspace_id": "workspace-%012x" % (item["start"] * 16 + number), "state": state,
                                 "status": "completed" if state == "ended" else None, "exit_code": 0 if state == "ended" else None,
                                 "changes": {"added": 2, "modified": 0, "removed": 0} if state == "ended" else None,
                                 "candidate_id": entry["candidate"] if ended else None, "not_saved": False,
                                 # The ledger knows when a session ran once it has ended (its table of the group's requests).
                                 **({"start": float(entry["start"]), "seconds": float(entry["end"] - entry["start"])} if state == "ended" else {})})
                if kind == "split":
                    written[entry["scope"]] = "done" if ended else "active"
                    calls.setdefault(entry["scope"], position)
            layer = next((number for number, scopes in enumerate(LAYERS, 1) if item["sessions"][0]["scope"] in scopes), None)
            groups.append({"id": ids[position], "round": item["round"], "follow": item["follow"] is not None,
                           "by": "controller" if item["by"] == CONTROLLER else "policy", "kind": kind, "role": item["sessions"][0]["role"],
                           "mode": "initial" if kind == "split" else "behavior_repair", "base": item["params"].get("base"),
                           "status": "ok" if ended else "running", "outcome": item["outcome"] if ended else "running", "counted": True,
                           "width": len(requests), "at": iso(item["start"]), "seconds": float(item["end"] - item["start"]) if ended else None,
                           "requests": requests, **({"layer": {"numbers": [layer], "of": len(LAYERS)}} if kind == "split" else {}),
                           **({"merge": {"candidate_id": item["made"], "conflicts": [], "deleted": [], "rerun": [], "redone": []}}
                              if kind == "split" and ended else {})})
        if item["tool"] == "import_draft" and ended:
            written.update(dict.fromkeys(SCOPES, "done"))
        if ended and item["tool"] == "run_parallel_agents":
            split = item["params"]["group"] == "split"
            for number, entry in enumerate(item["sessions"], 1):
                candidates.append({"id": entry["candidate"], "made": {"by": "workspace", "mode": "initial" if split else "behavior_repair",
                                                                         "restored_from": None, "parts": [], "workspaces": [],
                                                                         "group": {"id": ids[position], "kind": item["params"]["group"], "request": number}}})
            if split:
                candidates.append({"id": item["made"], "made": {"by": "merge", "mode": "initial", "restored_from": None, "parts": [], "workspaces": []}})
        elif ended and item["made"]:
            by = {"save_candidate": "author", "restore_candidate": "restore", "import_draft": "draft"}.get(item["tool"], "author")
            candidates.append({"id": item["made"], "made": {"by": by, "mode": "restore" if by == "restore" else "initial",
                                                               "restored_from": item["params"].get("candidate_id"), "parts": [], "workspaces": []}})
    compared = {item["on"]: item["outcome"] for item in done if item["tool"] == "compare_behavior"}
    total = len(LEAVES) + 3
    for row in candidates:
        outcome = compared.get(row["id"])
        row.update(current=row is candidates[-1], selected=False, delivery_checks=None, installation=None,
                   verification={"status": outcome, "scope": "full", "accepted": outcome == "checks_passed",
                                 "checks": {"passed": total - (outcome == "regressed"), "failed": int(outcome == "regressed"),
                                            "unverified": 0, "retired": 0, "total": total}} if outcome else None,
                   accepted=None if outcome is None else outcome == "checks_passed")
    delivered = "deliver" in tools
    if delivered and candidates:
        candidates[-1]["selected"] = True
    layers = [{"number": number, "scopes": scopes,
               "state": "done" if all(written.get(scope) == "done" for scope in scopes) else "active" if any(written.get(scope) == "active" for scope in scopes)
               else "pending" if not any(written.get(scope) for scope in scopes) else "gap",
               "calls": [{"id": ids[position], "tool": course["ops"][position]["tool"], "status": "ok" if course["ops"][position]["end"] <= t else "running",
                          "outcome": course["ops"][position]["outcome"] if course["ops"][position]["end"] <= t else "running"}
                         for position in sorted({calls[scope] for scope in scopes if scope in calls})]}
              for number, scopes in enumerate(LAYERS, 1)]
    asked = [entry for entry in course["rounds"] if entry[0] <= t]
    authors = sum(len(item["sessions"]) if item["tool"] == "run_parallel_agents" else 1 for item in course["ops"]
                  if item["tool"] in ("run_agent", "run_parallel_agents") and item["start"] <= t)
    spent = sum(120_000 + 9_000 * number for number, item in enumerate(done) if item["tool"] in ("run_agent", "run_parallel_agents"))
    return {
        "freeze": freeze_record, "attempts": [],
        "counters": {"author_attempts": authors, "repair_attempts": sum(item["params"].get("role") == "repair" or item["params"].get("group") == "speculate"
                                                                         for item in course["ops"] if item["start"] <= t),
                     "optimization_attempts": 0, "restorations": tools.count("restore_candidate"), "phase": "initial", "accepted_attempt": None,
                     "accepted_tokens": None, "workspace_calls": 0, "author_tokens": spent or None},
        "limits": {"max_attempts": None, "max_optimization_attempts": 2, "runner_timeout": 7200.0, "job_timeout": 43200.0, "max_total_tokens": None,
                   "deadline_epoch": (T0 + timedelta(seconds=43200)).timestamp() if not delivered else None, "installation_configured": False,
                   "prepare_configured": False, "candidate_checks_configured": False, "publish_remote": False, "report_repository": False},
        "unresolved": None, "export": None,
        "strategy": {"name": "controller", "max_rounds": 240, "rounds": len(asked), "applied": len(asked), "calls": sum(len(entry[2]) for entry in asked),
                     "fixed_steps": sum(item["by"] == MAINLINE for item in done), "tokens": sum(4200 + 310 * entry[1] for entry in asked),
                     "cached_input_tokens": 0, "seconds": 22.0 * len(asked),
                     "decisions": [{"round": entry[1], "outcome": "applied", "tools": entry[2]} for entry in asked]},
        "ledger": {"head": {"candidate": candidates[-1]["id"] if candidates else None, "delivered": delivered,
                            "selected": {"id": candidates[-1]["id"], "reason": "It passes every check", "by": "deliver"} if delivered and candidates else None,
                            "contract": "initial", "requirements_contract": "initial", "owner_revision": "initial", "environment_revision": 0,
                            "original_environment_revision": 0},
                   "candidates": candidates,
                   "rounds": [{"round": entry[1], "outcome": "applied", "calls": [{"tool": tool, "status": "ok"} for tool in entry[2]],
                               "tokens": 4200 + 310 * entry[1], "cached_input_tokens": 0, "advice": entry[3], "followed": True} for entry in asked],
                   "operations": [{"id": ids[course["ops"].index(item)], "tool": item["tool"], "status": "running",
                                   "caller": item["by"], "background": False} for item in live],
                   "questions": [], "revisions": [], "flagged_checks": [], "held": [],
                   **({"groups": groups} if groups else {}), "layers": layers,
                   # A job in the mode that does not keep the layers writes its scopes in groups, and its record
                   # says so (run_dashboard._ledger): the page then heads the layers as what they are there.
                   **({"first_in_groups": True} if first_in_groups(course, layers) else {}),
                   # What a single author call works on (run_dashboard._call_writes): the capabilities of the repair's scope.
                   **({"writes": alone} if (alone := {ids[position]: SCOPES[item["params"]["scope"]] for position, item in enumerate(course["ops"])
                                                      if item["tool"] == "run_agent" and item["start"] <= t and item["params"].get("scope")}) else {})}}


def public(course, t, job_id, *, pair=None, ended="succeeded"):
    """The job's public record at ``t``: its status, its phase and its events, one for each call that began and
    one for each controller round, as a job's own events name its phases."""
    said = [(0, "queued", "Selection accepted; waiting for an execution slot.", None)]
    # A pair on this machine says so in events that carry codes, which the page reads beside their words: the
    # first with the submission, before the worker's own, and each later one at its moment among the others.
    local = course.get("local") or {}
    said += [(at, phase, message, codes) for at, phase, codes, message in local.get("says", [])]
    said += [(item["start"], PHASES[item["tool"]], SAYS[item["tool"]], None) for item in course["ops"]]
    said += [(at, "controller", "The controller chooses the calls of round %d." % number, None) for at, number, _, _ in course["rounds"]]
    over = course["ops"][-1]["end"]
    if t >= over:
        said.append((over, "completed", "The draft job's first implementation is ready." if ended == "draft_ready" else "Delivered.", None))
    events = [{"phase": phase, "message": message, "time": iso(at), **({"codes": codes} if codes else {})}
              for at, phase, message, codes in sorted(said, key=lambda entry: entry[0]) if at <= t]
    status = ended if t >= over else "running"
    # A comparison that runs counts its checks in the record (job_tools.verify._counting): those done as the time
    # that has passed of it, and how many run beside each other: the job's check workers, sixteen in parallel mode
    # and one without it.
    comparing = next((item for item in course["ops"] if item["tool"] == "compare_behavior" and item["start"] <= t < item["end"]), None)
    total = len(LEAVES) + 3
    counted = {"step_progress": {"tool": "compare_behavior", "stage": "checks", "checks": {
        "total": total, "done": int(total * (t - comparing["start"]) / (comparing["end"] - comparing["start"])),
        "at_once": 16 if course["parallel"] else 1}}} if comparing else {}
    return {"job_id": job_id, "status": status, "phase": events[-1]["phase"], "attempt": 0, "max_attempts": None, **counted,
            "repair_policy": "until_executed_checks_pass", "mode": "rewrite", "branch": "codex/nanolize-" + job_id, "cleanup_pending": False,
            "executor": {"kind": "local", "state": "running"}, "actions": [] if t >= over else ["cancel"], "events": events[-100:], "reached_earlier": None,
            **({"pair": pair} if pair else {}),
            **({"result": {"summary": "Delivered: every retained and designed check passes on the delivered candidate.",
                           "verification_status": "checks_passed", **local.get("result", {})}} if status == "succeeded" else {})}


def first_in_groups(course, layers):
    """Whether the page's record of ``course``'s job says that its first implementation is written in groups, by
    the reading run_dashboard._ledger has: the mode is on and does not keep the layers."""
    mode = config(course)["strategy"].get("parallel")
    return bool(layers) and mode is not None and not mode.get("layers", True)


def config(course, role=None):
    """The job's configuration as far as the page's model reads it: the controller strategy and the parallel mode
    (as a job that is submitted with the mode on has it: the mode keeps no layers unless its owner says so)."""
    mode = {"parallel": {"enabled": True, "max_agents": 4, "speculation": 2, "widen": True, "layers": False}} if course["parallel"] else {}
    return {"strategy": {"name": "controller", "owner_attends": False, **mode}, **({"pair": {"role": role}} if role else {})}


HOST = [("env", "done"), ("evidence", "done"), ("graph", "done"), ("manifest", "done"), ("knowledge", "done"), ("bind", "done"),
        ("plan", "done"), ("audit", "done"), ("doctor", "done")]
MAIN, DRAFT = "a1" * 16, "d2" * 16


def frame(name, t):
    """The run's view at ``t`` seconds after the Submit (before it: the host agent's stages), as /api/run answers
    it (run_dashboard.run_view), and the function graph that goes with it."""
    from nanolize import run_dashboard as rd, run_flow
    course = CASES[name][1]()
    before = t < 0
    stages = {"discover": {"status": "done" if t >= -40 else "active", "summary": "Mapped 11 capabilities and 7 checks",
                           "steps": [{"id": step, "status": status if t >= -40 or index < 4 else "active" if index == 4 else "pending"}
                                     for index, (step, status) in enumerate(HOST)], "updated_at": iso(min(t, -40))},
              "scope": {"status": "done" if not before else "active" if t >= -40 else "pending", "updated_at": iso(min(t, 0))}}
    view = {"schema_version": 1, "run_id": "c3" * 16, "project": "confkit", "created_at": iso(-300), "language": "en", "stages": stages,
            "events": [{"message": "Mapped 11 capabilities and 7 checks", "stage": "discover", "status": "done", "time": iso(-40)}] if t >= -40 else [],
            "review": {"review_id": "b4" * 16, "status": "ready", "url": "http://127.0.0.1:0", "public": False} if t >= -40 else None,
            "job": None, "updated_at": iso(max(t, -300)),
            "selection": {"total": len(NODES), "excluded": [], "retain_percent": 50.0, "kept": len(NODES), "also_removed": [],
                          "also_removed_total": 0, "beyond_core": [], "beyond_core_total": 0}}
    lines, settings, shown = None, None, None
    if not before:
        other = course.get("draft")
        ids = op_ids(course)
        view["job"] = public(course, t, MAIN, pair={"role": "main", "partner_job_id": DRAFT, **(course.get("local") or {}).get("pair", {})}
                             if other else None)
        view["progress"] = records(course, t, ids)
        lines, settings = journal(course, t), config(course, "main" if other else None)
        if other:
            beside = {**other, "parallel": course["parallel"]}
            record = public(beside, t, DRAFT, ended="draft_ready")
            view["draft"] = {"job_id": DRAFT, "status": record["status"], "phase": record["phase"], "message": record["events"][-1]["message"],
                             # How far its comparison is, as the draft job's own record says while it runs (run_dashboard._draft_view).
                             **({"step_progress": record["step_progress"]} if "step_progress" in record else {}),
                             **run_flow.draft_flow({"job": record, "progress": records(beside, t, op_ids(beside))}, journal(beside, t),
                                                   config(beside, "draft"))}
        compared = [(number, "initial" if number == 1 else "behavior_repair", REGRESSED if item["outcome"] == "regressed" else None)
                    for number, item in enumerate([item for item in course["ops"] if item["tool"] == "compare_behavior" and item["end"] <= t], 1)]
        shown = graph(view["job"], compared, view["progress"]["freeze"]["checkpoint"] is not None)
    view["model"] = rd.stage_model(view)
    view["flow"] = run_flow.build(view, lines, settings)
    return view, shown


def moments(name):
    """The moments a timeline is shown at: the host agent's two stages, then every time something of either
    job begins or ends, and once between two such times that lie far apart (a step at work)."""
    course = CASES[name][1]()
    times = set()
    for part in (course, course.get("draft") or {"ops": [], "rounds": []}):
        for item in part["ops"]:
            times.update((item["start"] + 1, item["end"] + 1))
            times.update(item["start"] + entry[key] + 1 for entry in item["sessions"] for key in ("start", "end"))
        times.update(entry[0] + 1 for entry in part["rounds"])
        # A comparison is shown a few times on its way: its checks are counted as they end.
        times.update(round(item["start"] + (item["end"] - item["start"]) * share) for item in part["ops"]
                     if item["tool"] == "compare_behavior" for share in (0.2, 0.4, 0.6, 0.8))
    ordered = sorted(times)
    between = [round((a + b) / 2) for a, b in zip(ordered, ordered[1:]) if b - a >= 150]
    return [-200, -30, *sorted({*ordered, *between})]


def recording(name):
    """A timeline as the run page's player takes it (run_page_demo.render): its frames and the function
    graphs by the frame they came with. A frame a second and a half apart, whatever the run's own times."""
    frames, graphs, last = [], [], None
    for number, t in enumerate(moments(name), 1):
        view, shown = frame(name, t)
        frames.append({"at": round(1.5 * (number - 1), 1), "view": view})
        if shown is not None and shown != last:
            graphs.append({"frame": number, "graph": shown})
            last = shown
    return {"frames": frames, "graphs": graphs}


def build(output, real=None):
    import run_page_demo as demo
    from nanolize import run_flow
    scenarios = [{"id": name, "title": title, "note": note + HAND, "title_zh": CHINESE[name][0], "note_zh": CHINESE[name][1] + HAND_ZH,
                  "data": demo.pack(recording(name))} for name, (title, _, note) in CASES.items()]
    if real:
        # Moments of a real run, in the order given: each what its run page served, with its function graph.
        taken = [[json.loads(Path(path).read_text(encoding="utf-8")) for path in moment.split(",")] for moment in real]
        project = taken[0][0].get("project", "?")
        scenarios.append({"id": "real", "title": "a real run · pair off · parallel on (%d moments)" % len(taken),
                          "note": "What a real run page served at %d moments of a real job (%s), during its test design." % (len(taken), project),
                          "title_zh": "真实运行 · pair 关 · parallel 开（%d 个时刻）" % len(taken),
                          "note_zh": "真实作业（%s）在测试设计期间的 %d 个时刻，run 页面实际返回的内容。" % (project, len(taken)),
                          "data": demo.pack({"frames": [{"at": 3.0 * number, "view": view} for number, (view, _) in enumerate(taken)],
                                             "graphs": [{"frame": number, "graph": shown} for number, (_, shown) in enumerate(taken, 1)]})})
    html = demo.render(scenarios, run_flow.catalog(), "nanolize run page · pair and parallel, on and off", ABOUT)
    Path(output).write_text(html, encoding="utf-8")
    return {"output": str(output), "bytes": len(html.encode()), "scenarios": [item["id"] for item in scenarios]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build", help="Write the self-contained page")
    builder.add_argument("--output", default=str(ROOT / "docs" / "run-page-cases.html"))
    builder.add_argument("--real", action="append", help="VIEW.json,GRAPH.json: a moment of a real run, shown in one more "
                         "scenario (give it again for each further moment, in order)")
    args = parser.parse_args(argv)
    print(json.dumps(build(args.output, args.real)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
