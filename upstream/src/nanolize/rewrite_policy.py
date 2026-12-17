# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared requirements for initial authoring and every repair.

The policy (the prompt catalog's ``policy``) reads the same for every job: an author writes its
own implementation from the capability graph and the contract, and may read the original's files
it is lent for the call (source_reference). For a graph-contract manifest three requirements have
a wording of their own (GRAPH_WORDING).
"""

import math
from copy import deepcopy

from . import prompts

# The requirements that read differently for a graph-contract manifest (graph_contract), where the
# external contract fixes names, and beside it only code an author cannot rewrite: the names other calls
# write against (source_reference: relied_on) and what a kept original file uses (_graph_wording has
# the catalog entry of each).
GRAPH_WORDING = ("functional_contracts", "type_annotations", "own_implementation")


def _graph_wording(requirement):
    if requirement == "functional_contracts":
        return prompts.text("author.policy.functional_contracts.graph")
    if requirement == "type_annotations":
        return prompts.text("author.policy.type_annotations.graph")
    return prompts.text("author.policy.own_implementation.graph")


def rewrite_policy(graph=False):
    """The policy; ``graph``: in the wording for a job on a graph-contract manifest."""
    policy = prompts.policy()
    for item in policy["requirements"] if graph else ():
        if item["id"] in GRAPH_WORDING:
            item["requirement"] = _graph_wording(item["id"])
    return policy


def policy_instructions(*, advisory=False, graph=False):
    target = [prompts.text("author.policy.advisory")] if advisory else []
    return target + [
        prompts.text("author.policy.objective"),
        *(item["requirement"] for item in rewrite_policy(graph=graph)["requirements"]),
    ]


def size_target_allows_delivery(report):
    """The size target is advisory: a measured miss is not a failure; a missing measurement stays a gap."""
    return report.get("budget_status") in {"met", "unmet"}


def validate_budget(value):
    """Validate the author-facing token budget."""
    required = {"metric", "baseline_tokens", "target_tokens", "target_percent", "tokenizer", "estimate_only"}
    if not isinstance(value, dict) or value.get("metric") != "tokens":
        raise ValueError("Invalid rewrite size budget")
    if set(value) - {"policy"} != required or value["estimate_only"] is not True:
        raise ValueError("Invalid rewrite token budget fields")
    if "policy" in value and value["policy"] != "advisory":
        raise ValueError("Invalid rewrite size target policy")
    from .code_size import TOKENIZER
    if value["tokenizer"] != TOKENIZER:
        raise ValueError("Rewrite token budget uses a different tokenizer")
    for key in ("baseline_tokens", "target_tokens"):
        if type(value[key]) is not int or value[key] < 0:
            raise ValueError("Invalid rewrite token budget count")
    percentage = value["target_percent"]
    if (isinstance(percentage, bool) or not isinstance(percentage, (int, float))
            or not math.isfinite(percentage) or not 0 < percentage <= 100
            or value["target_tokens"] != math.floor(value["baseline_tokens"] * percentage / 100)):
        raise ValueError("Invalid rewrite token budget target")
    return deepcopy(value)


def author_budget(plan):
    raw = plan.get("source_budget", {})
    value = validate_budget({k: raw[k] for k in ("metric", "baseline_tokens", "target_tokens", "target_percent", "tokenizer",
                                                  "estimate_only", "policy") if k in raw})
    if value["baseline_tokens"] != plan["baseline"]["total_tokens"]:
        raise ValueError("Rewrite token budget differs from the frozen baseline")
    return value
