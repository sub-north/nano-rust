# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fixed strategy: plugin's pipeline order on the job's tools, adopting the repair policy's advice.

Every rule reads only the committed checkpoint, rewrite progress and this session's journal, so
any state, including one left by manual or controller calls, has exactly one next step.
"""
from __future__ import annotations

from ..job_tools import RESTORING, decide
from . import DONE, Step

CALLER = "strategy:fixed"


def next_step(state):
    """Plugin's pipeline on the job's tools. The freeze is the advice's (strategies.advice.step, in the
    shared layout's order); an author call's drafts are saved,
    and the earlier drafts put back when integration refuses the output. A new candidate is verified by each verification
    step once, in plugin's order (run_checks with the owner's delivery checks alone, stopping at
    the first failure; compare_behavior with the scheduled screen, then in full once the screen
    clears; check_installation; in a job with performance acceptance compare_performance),
    and then evaluate_acceptance(adopt=true)
    records plugin's decision for it, or for refused output. The advice then gives the next step:
    an author call counted after it ends (run_agent(charge="after")), the restore of the
    candidate it names, or the delivery on the adopted decision (deliver(adopt=true)).

    What ran is read from this session's journal (decide.round_of), so a resumed job verifies its
    candidate again and decides again on a checkpoint it had not decided on, as plugin's pipeline
    does."""
    from . import advice
    if state.checkpoint is None:
        return advice.step(state)  # the freeze, in the shared layout's order
    last = state.last()
    if last and last["tool"] == "deliver":
        return DONE  # a session that delivered ends (resumed, a delivery that did not finish delivers again)
    call = state.progress.get("author_call")
    if call and call["attempt"] > state.checkpoint["attempt"]:
        return Step("save_candidate", {"reason": "The drafts of the " + call["mode"] + " author call",
                                       "restore_drafts": True}, caller=CALLER)
    kind, _, verified = decide.round_of(state)
    adopt = Step("evaluate_acceptance", {"adopt": True}, caller=CALLER)
    if kind == "refused" or (kind is None and state.phase == "verified"):
        return adopt
    if kind == "candidate" or (kind is None and state.phase == "edited"):
        missing = decide.unverified(verified, state.config)
        return _verify(state, missing[0], verified) if missing else adopt
    advised = advice.advise(state)["next"]
    action, reason = advised["action"], advised["reason"]
    if (kind is None and state.phase == "frozen" and advised.get("stop_reason") == "repair_limit_reached"
            and state.progress.get("phase") in advice.REPAIRING and "final_rejection" not in state.progress):
        # A resumed job whose adopted decision scheduled a repair that did not end (its worker died in the
        # call), under a limit on behavior repairs that the decision was not made under (a job made before
        # the setting): the advice, replayed with the limit, would stop where the job's state allows
        # neither a restore nor a delivery. The adopted call runs, as it would have, and the decision on
        # its candidate, which reads the job's own count, stops repair.
        return Step("run_agent", {"role": "repair", "charge": "after"}, caller=CALLER)
    if action in advice.ROLES:
        return Step("run_agent", {"role": advice.ROLES[action], "charge": "after"}, caller=CALLER)
    if action in RESTORING:
        return Step("restore_candidate", {"candidate_id": advised["restore"], "reason": reason}, caller=CALLER)
    if action == "deliver":
        # The adopted decision delivers its candidate as plugin's pipeline does, whatever the reason (a
        # comparison that saw frozen inputs change is a failed delivery there).
        return Step("deliver", {"reason": reason, "adopt": True}, caller=CALLER)
    return advice.step(state)  # fail or pause: the stop plugin's pipeline makes


def _verify(state, name, verified):
    """The verification step ``name`` on the current candidate, as plugin's pipeline runs it."""
    params = {}
    if name == "run_checks":
        params = {"check_names": ["candidate-check-" + str(index)
                                  for index, _ in enumerate(state.config.get("candidate_checks") or [], 1)],
                  "stop_at_first_failure": True}
    elif name == "compare_behavior" and not any(op["tool"] == name for op in verified):
        screen = state.progress.get("screen_checks")
        if screen:  # the screen the adopted decision scheduled, by the contract's check-N ids
            params = {"check_names": _aliases(state, screen)}
    return Step(name, params, caller=CALLER)


def _aliases(state, names):
    from .. import execution as ex
    checks = ex._read(state.job_dir / "plan.json")["manifest"]["checks"]
    return ["check-" + str(index) for index, check in enumerate(checks, 1) if check["name"] in names]


peek = next_step  # the fixed order never asks anyone
