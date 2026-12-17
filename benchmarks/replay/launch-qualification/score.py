"""Score a frozen, single-case launch qualification cell."""

import hashlib
import json
import math
import re
import statistics
import sys
from decimal import Decimal
from pathlib import Path


FAILURES = {
    "failed", "partial", "unsupported", "denied", "timeout", "crash", "unavailable",
}
QUALITY = {
    "semantic_correct": 1,
    "complete": 1,
    "false_positive": -1,
    "partial": -1,
}
TOKEN_FIELDS = ("uncached_input", "cached_input", "output")
WORKFLOWS = {
    "agent-cold-known-entry", "agent-cold-clue-to-code",
    "agent-prepared-cold-worker", "agent-prepared-warm-worker",
    "cold-transient-entry", "cold-saved-entry", "whole-analysis-export",
    "warm-live-lookup", "warm-saved-retrieval",
}
IDENTITY_FIELDS = (
    "zword_lock_sha256", "zword_archive_sha256", "zword_executable_sha256",
    "peer_archive_sha256", "peer_executable_sha256", "oracle_sha256",
)
AGENT_IDENTITY_FIELDS = ("prompt_sha256", "zword_catalog_sha256", "peer_catalog_sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def count(value):
    return type(value) is int and value >= 0


def positive(value):
    return (
        type(value) in (Decimal, int)
        and Decimal(value).is_finite()
        and value > 0
    )


def read_json(path):
    data = Path(path).read_bytes()
    return json.loads(data, parse_float=Decimal), hashlib.sha256(data).hexdigest()


def check_plan(plan):
    for field in (
        "id", "case", "workflow", "host", "cpu", "filesystem", "cache_state",
        "concurrency", "process_state", "timer", "deliverable", "oracle", "zword_route",
        "peer_route", "peer_name", "peer_version", "peer_access_evidence",
        "zword_toolchain_and_features",
    ):
        require(nonempty(plan[field]), f"plan has no {field}")
    for field in IDENTITY_FIELDS:
        require(sha256(plan[field]), f"plan has no valid {field}")
    require(
        isinstance(plan["zword_commit"], str)
        and re.fullmatch(r"[0-9a-f]{40}", plan["zword_commit"]),
        "plan has no full candidate commit",
    )
    inputs = plan["input_sha256"]
    require(isinstance(inputs, list) and inputs and all(map(sha256, inputs)),
            "plan has no valid input digests")
    require(plan["kind"] in ("peer", "baseline"), "invalid comparison kind")
    require(plan["workflow"] in WORKFLOWS, "invalid workflow")
    if plan["kind"] == "baseline":
        require(sha256(plan["no_comparable_route_evidence_sha256"]),
                "baseline requires evidence of the unsupported or absent comparable route")
    for field in ("verify_offline_reopen", "rss_comparable"):
        require(type(plan[field]) is bool, f"plan has no boolean {field}")
    if "graph_comparable" in plan:
        require(type(plan["graph_comparable"]) is bool,
                "plan has no boolean graph_comparable")
        if not plan["graph_comparable"]:
            require(nonempty(plan.get("graph_incomparability_reason")),
                    "unranked graph comparison needs a reason")
    if plan["workflow"] in ("cold-saved-entry", "warm-saved-retrieval"):
        require(plan["verify_offline_reopen"], "saved workflows require verified offline reopen")
    if not plan["rss_comparable"]:
        require(nonempty(plan["rss_scope_reason"]), "missing explanation of RSS scope")
    if plan["verify_offline_reopen"]:
        require(nonempty(plan["offline_reopen_condition"]), "no offline reopen condition")
    if plan["workflow"].startswith("agent-"):
        for field in ("model_and_settings", "permissions", "provider_cache", "token_cost_unit"):
            require(nonempty(plan[field]), f"agent plan has no {field}")
        for field in AGENT_IDENTITY_FIELDS:
            require(sha256(plan[field]), f"agent plan has no valid {field}")
        rates = plan["token_cost_rates"]
        require(
            set(rates) == set(TOKEN_FIELDS) and all(map(positive, rates.values())),
            "agent plan must fix positive common rates for uncached, cached and output tokens",
        )
    order = plan["order"]
    require(
        isinstance(order, list) and len(order) >= 40 and set(order) == {"zword", "peer"}
        and abs(order.count("zword") - order.count("peer")) <= 1,
        "freeze at least 40 pairs with balanced arm order",
    )


def check_arm(arm, plan, index, name):
    label = f"{index}/{name}"
    status = arm["status"]
    require(status == "qualified" or status in FAILURES, f"{label} unknown outcome")
    require(sha256(arm["evidence_sha256"]), f"{label} has no raw evidence digest")
    if status in FAILURES:
        require(nonempty(arm["detail"]), f"{label} has no failure detail")
        return [f"{label}: {status}: {arm['detail']}"]

    require(positive(arm["seconds"]), f"{label} has no valid end-to-end time")
    require(count(arm["output_bytes"]), f"{label} has no valid output size")
    require(arm["deliverable"] == plan["deliverable"], f"{label} deliverable differs")
    require(type(arm["oracle_pass"]) is bool, f"{label} has no independent oracle result")
    for metric in (*QUALITY, "false_behavior", "false_bytes"):
        require(count(arm["quality"][metric]), f"{label} has no valid {metric} grade")
    if plan.get("graph_comparable") is False:
        require(arm["quality"].get("graph_state") in ("complete", "partial", "unknown"),
                f"{label} has no explicit graph state")
    if plan["rss_comparable"]:
        require(positive(arm["peak_rss_bytes"]), f"{label} has no valid peak RSS")
    problems = []
    if not arm["oracle_pass"]:
        problems.append(f"{label}: independent oracle failed")
    if plan["verify_offline_reopen"] and arm["offline_reopen_pass"] is not True:
        problems.append(f"{label}: offline reopen failed")
    if name == "zword" and (
        arm["quality"]["false_behavior"] or arm["quality"]["false_bytes"]
    ):
        problems.append(f"{label}: false behavior or byte claim")
    if plan["workflow"].startswith("agent-"):
        require(count(arm["tool_calls"]), f"{label} has no valid tool call count")
        require(count(arm["denied_calls"]), f"{label} has no valid denied call count")
        for metric in TOKEN_FIELDS:
            require(count(arm["tokens"][metric]), f"{label} has no valid {metric} tokens")
        if arm["denied_calls"]:
            problems.append(f"{label}: denied or out-of-scope calls")
    return problems


def median_interval(ratios):
    """Exact two-sided sign interval with at least 95% coverage under independence."""
    ordered = sorted(ratios)
    n = len(ordered)
    tail = 0
    for rank in range(n // 2):
        tail += math.comb(n, rank)
        if 40 * tail > 2 ** n:
            return ordered[rank - 1], ordered[n - rank]
    raise ValueError("too few observations for the median interval")


def p95(values):
    return sorted(values)[(95 * len(values) + 99) // 100 - 1]


def summaries(arms, plan):
    wall = [Decimal(arm["seconds"]) for arm in arms]
    result = {
        "wall_p95_seconds": p95(wall),
        "wall_median_seconds": statistics.median(wall),
        "output_median_bytes": statistics.median(arm["output_bytes"] for arm in arms),
        "quality_total": {metric: sum(arm["quality"][metric] for arm in arms)
                          for metric in QUALITY},
    }
    if plan["rss_comparable"]:
        result["peak_rss_median_bytes"] = statistics.median(
            Decimal(arm["peak_rss_bytes"]) for arm in arms
        )
    if plan["workflow"].startswith("agent-"):
        rates = plan["token_cost_rates"]
        result["tool_calls_median"] = statistics.median(arm["tool_calls"] for arm in arms)
        result["tokens_median"] = {
            field: statistics.median(arm["tokens"][field] for arm in arms)
            for field in TOKEN_FIELDS
        }
        result["token_cost_median"] = statistics.median(
            sum(Decimal(rates[field]) * arm["tokens"][field] for field in TOKEN_FIELDS)
            for arm in arms
        )
    return result


def score(plan, plan_digest, receipt):
    check_plan(plan)
    require(receipt["plan_sha256"] == plan_digest, "receipt does not match frozen plan")
    require(sha256(receipt["attempt_log_sha256"]), "missing full attempt log digest")
    names = ("zword_commit", "input_sha256", *IDENTITY_FIELDS)
    if plan["workflow"].startswith("agent-"):
        names += AGENT_IDENTITY_FIELDS
    for name in names:
        require(receipt["identities"][name] == plan[name], f"receipt differs on {name}")
    order = plan["order"]
    pairs = receipt["pairs"]
    require(isinstance(pairs, list), "pairs must be an array")
    arms = {"zword": [], "peer": []}
    seen = set()
    problems = []
    missing_arms = []
    attempts = []
    for pair in pairs:
        index = pair["index"]
        require(type(index) is int and 1 <= index <= len(order) and index not in seen,
                f"unexpected or duplicate pair index {index}")
        seen.add(index)
        require(pair["first"] == order[index - 1], f"pair {index} breaches frozen order")
        attempt = {"index": index, "first": pair["first"]}
        for name in arms:
            arm = pair.get(name)
            if arm is None:
                attempt[name] = {"status": "missing"}
                missing_arms.append(f"{index}/{name}")
                continue
            problems.extend(check_arm(arm, plan, index, name))
            attempt[name] = {
                key: arm[key] for key in ("status", "seconds", "detail", "evidence_sha256")
                if key in arm
            }
            arms[name].append(arm)
        attempts.append(attempt)

    missing = sorted(set(range(1, len(order) + 1)) - seen)
    result = {
        "cell": plan["id"], "case": plan["case"], "workflow": plan["workflow"],
        "host": plan["host"], "peer": plan["peer_name"], "kind": plan["kind"],
        "plan_sha256": plan_digest, "attempt_log_sha256": receipt["attempt_log_sha256"],
        "attempts": attempts, "missing_pairs": missing,
        "missing_arms": missing_arms, "problems": problems,
    }
    if problems or missing or missing_arms:
        result["status"] = "failed" if problems else "open"
        return result

    ratios = [
        Decimal(zword["seconds"]) / Decimal(peer["seconds"])
        for zword, peer in zip(arms["zword"], arms["peer"])
    ]
    median = statistics.median(ratios)
    low, high = median_interval(ratios)
    zword, peer = (summaries(arms[name], plan) for name in arms)
    result.update({
        "completed_pairs": len(ratios), "zword_faster_pairs": sum(r < 1 for r in ratios),
        "median_paired_latency_ratio": median, "paired_median_95_interval": [low, high],
        "zword": zword, "peer_summary": peer,
    })
    graph_comparable = plan.get("graph_comparable", True)
    if not graph_comparable:
        counts = {
            name: {state: sum(arm["quality"]["graph_state"] == state for arm in rows)
                   for state in ("complete", "partial", "unknown")}
            for name, rows in arms.items()
        }
        require(counts["zword"]["unknown"] or counts["peer"]["unknown"],
                "unranked graph plan has no unknown arm")
        result["graph_comparability"] = {
            "status": "incomparable",
            "reason": plan["graph_incomparability_reason"],
            "observed_states": counts,
        }
        for summary in (zword, peer):
            summary["quality_total"]["complete"] = None
            summary["quality_total"]["partial"] = None
    for metric, direction in QUALITY.items():
        if not graph_comparable and metric in ("complete", "partial"):
            continue
        if direction * (zword["quality_total"][metric] - peer["quality_total"][metric]) < 0:
            problems.append(f"quality grade regressed: {metric}")
    if zword["wall_p95_seconds"] > peer["wall_p95_seconds"]:
        problems.append("Zword p95 latency exceeds the comparator")
    if plan["kind"] == "peer":
        if median > Decimal("0.90") or high >= 1:
            problems.append("median paired latency ratio > 0.90 or 95% upper bound >= 1.00")
        for metric in ("peak_rss_median_bytes", "token_cost_median"):
            if metric in zword and zword[metric] > Decimal("1.10") * peer[metric]:
                problems.append(f"Zword {metric} exceeds 110% of the peer's")
    elif median > 1:
        problems.append("median paired latency regressed against the prior Zword baseline")
    if not graph_comparable:
        result["status"] = "failed" if problems else "unranked"
    else:
        result["status"] = "failed" if problems else "pass"
    return result


def main():
    if len(sys.argv) != 3:
        print("usage: python score.py FROZEN-PLAN.json RECEIPT.json", file=sys.stderr)
        return 2
    try:
        plan, digest = read_json(sys.argv[1])
        receipt, _ = read_json(sys.argv[2])
        result = score(plan, digest, receipt)
    except (KeyError, TypeError, ValueError, ArithmeticError, OSError) as error:
        print(f"invalid plan or receipt: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
