# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CLI is a thin adapter over the same operations exposed through MCP."""

from __future__ import annotations

from .repair_policy import DEFAULT_MAX_BEHAVIOR_REPAIRS, DEFAULT_MAX_OPTIMIZATION_ATTEMPTS
from .rewrite_policy import size_target_allows_delivery

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

from . import __version__

CHECK_VALIDATION_HELP = ("Leaf test validity runs by default; a JSON file with a policy (repetitions, light_seconds, "
                         "budget_seconds, strict, knockout_scope, provenance_ref, coverage_exemptions, max_workers, "
                         "design, runner_argv, test_template, designer_seconds, runner_workers, scenarios, internal_clock_tests, "
                         "extension_knockout) "
                         "changes it, off turns it off")


def _read_json(path):
    """An optional JSON file argument; None when not given."""
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def _check_validation(value):
    """--check-validation: the default policy when omitted, a policy file, or off."""
    from .leaf_test_validity import requested_policy
    return requested_policy(False if value == "off" else _read_json(value))


def _original_overlap(value):
    """--original-overlap: nothing when omitted (the job then tells its authors and measures, and
    refuses no save), a mode, or a settings file."""
    return value if value in (None, "auto", "on", "off") else _read_json(value)


def _controller_policy(path, parallel=False, strategy="controller"):
    """--controller-policy, a file or nothing; with --parallel, parallel mode switched on in it
    (strategy.parallel enabled), the file's other parallel settings kept. A parallel setting of the file
    that is no object stays as it is, for the controller's policy to refuse."""
    policy = _read_json(path)
    if not parallel:
        return policy
    if strategy != "controller":
        raise ValueError("--parallel applies only to strategy controller")
    if policy is not None and not isinstance(policy, dict):
        raise ValueError("--controller-policy must contain a JSON object")
    mode = (policy or {}).get("parallel", {})
    return {**(policy or {}), "parallel": {**mode, "enabled": True} if isinstance(mode, dict) else mode}


def _original_replay(value):
    """--original-replay: nothing when omitted (the job then replays), on, off, or the seconds one
    test file's run may take."""
    if value in (None, "on", "off"):
        return None if value is None else value == "on"
    try:
        return {"seconds": float(value)}
    except ValueError:
        raise ValueError("--original-replay is on, off or a number of seconds") from None


def _behavior_repairs(value):
    """--max-behavior-repairs: the default when omitted, no cap for off, else the number (the job
    checks its range)."""
    if value is None:
        return DEFAULT_MAX_BEHAVIOR_REPAIRS
    if value == "off":
        return None
    try:
        return int(value)
    except ValueError:
        raise ValueError("--max-behavior-repairs is off or a whole number from 0 to 20") from None


def _performance(value):
    """--performance: nothing when omitted or off (the job then has no performance acceptance), on,
    or a settings file."""
    if value in (None, "off"):
        return None
    return True if value == "on" else _read_json(value)


def _note(text):
    """A notice beside a command's result, on stderr: what the command prints and writes stays as it was."""
    if text:
        print("nanolize: note: " + text, file=sys.stderr)


def _submit_code_printer():
    """What the review command does with a new review's submit code: print it on stderr, on a line
    of its own, when a person sits there (stderr is a terminal), and nothing otherwise. The
    printed receipt never holds it unless the review was started with --unattended, so a script
    or an agent that reads the command's output does not learn it by the way."""
    if not sys.stderr.isatty():
        return None
    return lambda code: print("nanolize: submit code (review-submit --submit-code needs it; the page's Submit "
                              "does not): " + code, file=sys.stderr)


def _parser():
    from .repair_cli import add_repair_arguments
    parser = argparse.ArgumentParser(
        prog="nanolize", description="Simplify code with reviewable behavior-preservation evidence."
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser(
        "inspect", help="Read-only repository inspection; does not execute target code"
    )
    inspect.add_argument("path", nargs="?", default=".")
    inspect.add_argument("--scope", default=".")
    inspect.add_argument("--limit", type=int, default=20)
    inspect.add_argument("--json", action="store_true")
    baseline = sub.add_parser(
        "baseline", help="Run explicitly authorized checks and save a fixed baseline"
    )
    baseline.add_argument("path", nargs="?", default=".")
    baseline.add_argument(
        "--checks", required=True, help="JSON file containing explicit check argv lists"
    )
    baseline.add_argument("--output")
    baseline.add_argument("--scope", default=".")
    baseline.add_argument(
        "--allow-execution",
        action="store_true",
        help="Confirm these explicit commands are authorized; this is not a sandbox",
    )
    baseline.add_argument("--json", action="store_true")
    verify = sub.add_parser("verify", help="Rerun original checks and compare their evidence")
    verify.add_argument("path", nargs="?", default=".")
    verify.add_argument("--baseline", required=True)
    verify.add_argument("--allow-execution", action="store_true")
    verify.add_argument("--json", action="store_true")
    add_repair_arguments(verify)
    discover = sub.add_parser(
        "discover", help="Collect source evidence for a host-agent capability map"
    )
    discover.add_argument("path", nargs="?", default=".")
    discover.add_argument("--entrypoint", action="append", help="Repository-local entrypoint to inspect statically")
    discover.add_argument("--json", action="store_true")
    plan = sub.add_parser(
        "plan", help="Choose graph scope and source/configuration token target in an interactive tree"
    )
    plan.add_argument("path", nargs="?", default=".")
    plan.add_argument("--capabilities", required=True, help="Host-agent authored capability JSON")
    plan.add_argument(
        "--retain",
        type=float,
        default=None,
        help="Initial advisory source/configuration token retention target (default 50)",
    )
    plan.add_argument(
        "--lock", action="append", default=None, help="Keep this capability and its dependencies"
    )
    plan.add_argument(
        "--exclude",
        action="append",
        default=None,
        help="Remove this optional capability and its dependents",
    )
    plan.add_argument("--scope", choices=("core", "all"), default=None, help="Initial scope (default: core); graph choices remain editable")
    plan.add_argument("--selection", help="Decisions exported from the interactive tree")
    plan.add_argument("--mode", choices=("rewrite",), default="rewrite", help=argparse.SUPPRESS)
    plan.add_argument("--output", help="Write a fixed plan to a new JSON file")
    plan.add_argument("--state-root", help="The run's state directory: the scope check reads the structure index "
                                           "that nanolize code-index put there, when one is current, and writes "
                                           "its whole report there (scope-checks/), where job sessions cannot "
                                           "read it; without the option, or with a directory inside the "
                                           "repository, the report is written nowhere, and scope_check says so "
                                           "(not_written)")
    plan.add_argument("--html", help="Write an interactive tree to a new HTML file")
    plan.add_argument("--json", action="store_true")
    scoped = sub.add_parser(
        "scope-baseline", help="Freeze a chosen capability scope before editing source"
    )
    scoped.add_argument("path", nargs="?", default=".")
    scoped.add_argument("--plan", required=True)
    scoped.add_argument("--output")
    scoped.add_argument("--check-validation", help=CHECK_VALIDATION_HELP)
    scoped.add_argument("--allow-execution", action="store_true")
    scoped.add_argument("--json", action="store_true")
    design = sub.add_parser("design-tests", help="Design tests for selected leaves without a valid test, on a new branch")
    design.add_argument("path", nargs="?", default=".")
    design.add_argument("--manifest", required=True)
    design.add_argument("--state-root", required=True, help="Private state outside the repository")
    design.add_argument("--base-ref", default="HEAD")
    design.add_argument("--reviewer-argv", help="JSON argv of an independent reviewer runner")
    design.add_argument("--allow-execution", action="store_true")
    design.add_argument("--json", action="store_true")
    design.add_argument("--check-validation", help=CHECK_VALIDATION_HELP)
    design.add_argument("--test-template", required=True,
                        help="JSON check for one file: argv with {test_file} and {junit_path}, optional env, timeout, inputs, runtime")
    design.add_argument("--designer-argv", help="JSON argv of the designer runner; default fresh codex exec")
    design.add_argument("--rounds", type=int, default=2)
    scoped_verify = sub.add_parser(
        "scope-verify", help="Verify retained behavior and report retired checks separately"
    )
    scoped_verify.add_argument("path", nargs="?", default=".")
    scoped_verify.add_argument("--baseline", required=True)
    scoped_verify.add_argument("--html", help="Write an interactive result tree to a new HTML file")
    scoped_verify.add_argument("--output", help="Save the full version-bound verification JSON to a new file")
    scoped_verify.add_argument("--allow-execution", action="store_true")
    scoped_verify.add_argument("--json", action="store_true")
    add_repair_arguments(scoped_verify)
    audit = sub.add_parser("scope-audit", help="Statically check test-node / capability mappings before freezing")
    audit.add_argument("path", nargs="?", default=".")
    audit.add_argument("--plan", required=True)
    audit.add_argument("--json", action="store_true")
    contract = sub.add_parser(
        "contract-propose",
        help="Write a graph-contract manifest: each capability's external contract proposed from the source, "
             "without a detailed knowledge library")
    contract.add_argument("path", nargs="?", default=".")
    contract.add_argument("--manifest", required=True, help="The capability manifest to start from")
    contract.add_argument("--output", required=True, help="Where the new manifest is written; never over an existing file")
    contract.add_argument("--keep-checks", action="store_true",
                          help="Keep the checks whose test files import project names outside the external contract")
    contract.add_argument("--no-carry", action="store_true",
                          help="Do not add the Python files that are pure data (nothing but literals assigned to "
                               "names, at least 90%% literal data) to the manifest's carry list; the report then "
                               "only lists them as candidates")
    contract.add_argument("--carry", action="append", default=None, metavar="auto|PATH",
                          help="Keep these files as the original's (the entry option carry=): a file or a folder "
                               "of the repository, or the word auto for the rule that finds device kernel code. "
                               "May be given several times, and one value may hold several, separated by commas. "
                               "A path that matches nothing is refused")
    contract.add_argument("--input", action="append", default=None, metavar="PATH[,PATH...]", dest="build_inputs",
                          help="The paths one preparation recipe declares it builds from (its inputs), separated "
                               "by commas: what --carry auto knows a compiled extension by. Give the option once "
                               "for each recipe: the paths of one recipe are one extension")
    contract.add_argument("--accept-proposed-names", action="store_true",
                          help="Write the names that were proposed without evidence into the manifest (the "
                               "report's proposed_without_evidence: the public names of a package of which "
                               "nothing shows what its users rely on). Their capabilities become external and "
                               "are marked interface_proposed; without this option they stay internal and the "
                               "names are only listed in the report")
    contract.add_argument("--no-recover", action="store_true",
                          help="Leave a check out whole, as before: do not take it apart by test function and "
                               "write no test file (by default the tests of a left-out check that use the "
                               "external contract alone are written into a new test file beside the original "
                               "one, where the path is checked out on the run's input branch, to be committed "
                               "on that branch before a job is submitted; on any other branch nothing is written)")
    contract.add_argument("--json", action="store_true")
    opened = sub.add_parser(
        "input-branch",
        help="Open the run's input branch (nanolize/input-<id>, in a worktree under the state directory) and "
             "commit files on it: nanolize commits nothing on the branch the user has checked out. With --close, "
             "remove that worktree again")
    opened.add_argument("path", nargs="?", default=".")
    opened.add_argument("--state-root", help="The run's state directory, outside the repository; not needed when "
                                             "path is the input worktree itself")
    opened.add_argument("--commit", nargs="+", metavar="FILE",
                        help="Files of the input worktree to commit on its branch, as relative paths of the project")
    opened.add_argument("--message", help="The subject line of that commit")
    opened.add_argument("--close", action="store_true",
                        help="Remove the input worktree instead (one that this command made): its branch stays, "
                             "with what was committed on it. Refused while a job or a review still needs it")
    opened.add_argument("--delete-branch", action="store_true", help="With --close: delete the input branch as well")
    opened.add_argument("--give-up", action="store_true",
                        help="With --close: the jobs that have ended and could be resumed from the worktree are "
                             "not resumed, so the worktree goes all the same")
    opened.add_argument("--force", action="store_true",
                        help="With --close: also where the worktree holds changes or files that are in no commit, "
                             "which are deleted with it")
    opened.add_argument("--json", action="store_true")
    installation = sub.add_parser("install-check", help="Run explicit install/smoke argv in a fresh Python environment")
    installation.add_argument("path", nargs="?", default=".")
    installation.add_argument("--checks", required=True, help="JSON check list using {python} (or {node}, {npm}), {repo}, {environment}")
    installation.add_argument("--python", dest="python_executable", help="Interpreter used to create the fresh venv")
    installation.add_argument("--plan", help="The capability plan of the candidate's original (JSON): a file the original "
                              "itself could not read or parse then does not make the candidate's inventory incomplete "
                              "where the plan's selection does not use it and the candidate left it as the plan "
                              "recorded it. Not set aside: a file the candidate changed or added, a link whose text "
                              "is absolute, leads out of the repository or passes another link, anything under a plan "
                              "made before plans recorded fingerprints. The result's inventory_incomplete says which "
                              "files and why")
    installation.add_argument("--output")
    installation.add_argument("--allow-execution", action="store_true")
    installation.add_argument("--json", action="store_true")
    report = sub.add_parser("report", help="Bind verification/install evidence to current code and render the result tree")
    report.add_argument("path", nargs="?", default=".")
    report.add_argument("--verification", required=True)
    report.add_argument("--installation")
    report.add_argument("--output")
    report.add_argument("--html")
    report.add_argument("--site", help="Create a new public-safe static graph report directory")
    report.add_argument("--mapping", help="Candidate capability-to-files JSON mapping; missing mappings remain unknown")
    report.add_argument("--json", action="store_true")
    add_repair_arguments(report)
    review = sub.add_parser("review", help="Start an owner-configured live review; the browser Submit action starts each run")
    review.add_argument("path", nargs="?", default=".")
    review.add_argument("--capabilities", required=True, help="Host-agent authored capability JSON")
    review.add_argument("--state-root", required=True, help="Private execution state directory outside the target repository")
    review.add_argument("--base-ref", default="HEAD")
    review.add_argument("--mode", choices=("rewrite",), default="rewrite", help=argparse.SUPPRESS)
    review.add_argument("--scope", choices=("core", "all"), default="core", help="Default graph selection")
    review.add_argument("--retain", type=float, default=50,
                        help="Final source + configuration tokens as a percentage of the original (default 50); does not select features")
    review.add_argument("--runner", help="JSON file containing one fixed runner argv list (default: Codex exec)")
    review.add_argument("--prepare-checks", help="A JSON file of checks for preparing the isolated original worktree")
    review.add_argument("--candidate-checks", help="A JSON file of checks for the edited candidate in its source environment")
    review.add_argument("--installation-checks", help="A JSON file of explicit build/install/smoke checks for each candidate; each argv starts with {python} (a fresh venv is then made), {node} or {npm}")
    review.add_argument("--installation-python", help="Interpreter used to create the fresh installation venv")
    review.add_argument("--publish-remote", help="Explicitly authorize publishing result branches to this existing Git remote")
    review.add_argument("--report-repository", help="Authorize automatic public graph reports to OWNER/REPO on GitHub Pages")
    review.add_argument("--report-branch", default="gh-pages", help="Report repository Pages branch (default: gh-pages)")
    review.add_argument("--allow-execution", action="store_true")
    review.add_argument("--api-only", action="store_true", help="Serve only the private authenticated execution API")
    review.add_argument("--auth-token-stdin", action="store_true", help="Read the API-only bearer token from stdin; never put it in argv")
    review.add_argument("--port", type=int, default=0)
    where = review.add_mutually_exclusive_group()
    where.add_argument("--public", action="store_true",
                       help="Publish the live Submit page at a public HTTPS address (cloudflared, or --public-origin) "
                            "instead of serving it on loopback only")
    where.add_argument("--local-only", action="store_true",
                       help="Serve the live Submit page on loopback only; this is the default, kept so that "
                            "earlier commands still run")
    review.add_argument("--unattended", action="store_true",
                        help="Start the review for a run nobody attends: the printed receipt then carries the "
                             "review's submit code (submit_code), which review-submit needs, and the review's "
                             "record says unattended. Without it the code is printed only on a terminal")
    review.add_argument("--public-origin", help="With --public: a configured HTTPS origin forwarding to the public gateway; otherwise use cloudflared")
    review.add_argument("--public-port", type=int, default=0, help="Loopback gateway port for a configured public origin")
    review.add_argument("--cloudflared", help="Installed cloudflared executable for a --public review")
    review.add_argument("--public-max-jobs", type=int, default=1, help="Maximum distinct jobs allowed by this public review")
    review.add_argument("--max-attempts", type=int, default=None,
                        help="Optional total attempt cap (1-20); default repairs executed behavior failures until they pass or the "
                             "limit on behavior repairs is reached (--max-behavior-repairs), within the job timeout")
    review.add_argument("--max-behavior-repairs", metavar="N|off",
                        help=f"Cap on behavior repairs (0-20, default {DEFAULT_MAX_BEHAVIOR_REPAIRS}; off: no cap): the "
                             "repair calls for failed behavior checks and for the owner's delivery checks, counted "
                             "apart from performance repairs and optimizations (a parallel group of authors is "
                             "one). At the cap repair stops and the candidate with the fewest failures is "
                             "delivered with the checks it still fails listed (delivered_with_failures)")
    review.add_argument("--max-optimization-attempts", type=int, default=DEFAULT_MAX_OPTIMIZATION_ATTEMPTS,
                        help=f"Separate optimization cap (0-20, default {DEFAULT_MAX_OPTIMIZATION_ATTEMPTS}); "
                             "does not consume the functional repair allowance. The repair policy schedules no "
                             "optimization: the cap bounds the optimize calls a controller's agent asks for, "
                             "and a fixed job makes none")
    review.add_argument("--job-timeout", type=float, default=None,
                        help="Overall job budget in seconds (default by the original's size: 4 h below 50,000 source "
                             "and configuration tokens, 12 h below 200,000, 24 h below 500,000, 48 h above)")
    review.add_argument("--runner-timeout", type=float, default=None,
                        help="Per-attempt runner budget in seconds (default by the original's size: 1, 2, 3 or 4 h)")
    review.add_argument("--backend", help="A JSON file with the owner's local or Slurm backend")
    review.add_argument("--check-validation", help=CHECK_VALIDATION_HELP)
    review.add_argument("--strategy", choices=("controller", "fixed"), default="controller",
                        help="controller (default): a read-only controller agent chooses each round's job tool "
                             "calls; fixed: the fixed pipeline order")
    review.add_argument("--controller-policy", help="A JSON file with the controller's policy: max_rounds, max_failures, run_timeout, "
                                                    "total_seconds, total_tokens, max_parallel_agents, owner_attends "
                                                    "(default false: the job never pauses to wait for its owner; "
                                                    "true lets a question asked with wait pause it), evidence_reuse "
                                                    "(default true: evidence of the same files counts for a restored "
                                                    "candidate; false: only its own), parallel (parallel mode, off unless enabled is true; "
                                                    "max_agents 8, speculation 2, widen true, layers false), runner_argv")
    review.add_argument("--parallel", action="store_true",
                        help="Switch parallel mode on (controller_policy parallel enabled; off by default): the "
                             "controller's parallel author calls run up to max_agents (8) at once, and with widen "
                             "(the default) the concurrency settings left unset are configured wider: "
                             "check_validation max_workers 16, "
                             "check executor workers this machine's CPU quota up to 16 (unless it names cpus), and "
                             "every batch of the job asks for 4096 MB of memory for each check the job runs at once, "
                             "65536 MB for sixteen (unless the check executor names memory_mb). Its "
                             "other settings (max_agents, speculation, widen, layers) come from --controller-policy")
    review.add_argument("--carry", action="append", default=None, metavar="PATH",
                        help="An original file the verifier carries into every candidate unchanged and uncounted "
                             "(repeatable): a file that is not text, a large data file, a native kernel")
    review.add_argument("--pair", choices=("on", "off"), default=None,
                        help="Whether a submission is two jobs: a main job that freezes the contract and verifies, "
                             "and a draft job that writes the first implementation meanwhile on a second clone, "
                             "which the main job imports after its seal. Default and off: one job. on: two, "
                             "for a controller job")
    review.add_argument("--max-total-tokens", type=int, default=None,
                        help="Tokens the job's authors and controller may report having used; then no further author "
                             "is called and what is verified is delivered (default: unbounded)")
    review.add_argument("--known-unstable-check", action="append", default=None, metavar="NAME",
                        help="A check whose verdict is known to change on unchanged code (repeatable): when it both "
                             "fails and passes on the same candidate it is listed instead of blocking acceptance")
    review.add_argument("--original-overlap", metavar="on|auto|off|JSON",
                        help="What authors write is compared with the original, function by function. on "
                             "(default): every author call is told the limits and its numbers, every save is "
                             "measured and none is refused; auto: nothing is said until the drafts as a whole repeat "
                             "the original beyond max_percent, and from then on as under on; off: nothing is "
                             "compared for the agents. A JSON file names what differs from the defaults and means on "
                             "unless it names a mode: mode, max_percent (the files as a whole, 40), "
                             "max_function_percent (one function, 60), function_lines (the compared lines from which "
                             "a function is judged, 8), max_rewrites (how often a file over a limit is sent back "
                             "before it is taken as it is, 0: never), exempt (patterns of generated files that are "
                             "not compared)")
    review.add_argument("--original-replay", metavar="on|off|SECONDS",
                        help="After a delivery the original tests that the conversion left out of acceptance are run "
                             "on a copy of the original and of the delivered code, one process for each test file, "
                             "and the delivery report says how many of them pass no more. A measure: it changes no "
                             "status and no agent of the job sees it. on (default), off, or the seconds one test "
                             "file's run may take (600)")
    review.add_argument("--performance", metavar="on|off|JSON",
                        help="Performance acceptance. off (default): nothing of it is done or reported. on: the "
                             "job holds the rewrite to what the project itself declares about its performance (its "
                             "claims): the test designers write benchmarks for the claims alone, each "
                             "candidate whose behavior is accepted is timed against the original in one batch on "
                             "one machine, a slower one gets performance repairs, and what stays slower is "
                             "delivered as the gap performance_not_preserved, never as a failure (a claim that "
                             "should have been measured and was not, where nothing else was decided, is the gap "
                             "performance_not_measured). A JSON file "
                             "names what differs from the defaults and means on unless its enabled is false: "
                             "tolerance_percent (how much slower a candidate may be, 20; 1 to 500), repetitions "
                             "(rounds of one measurement, 5; 3 to 15), max_repairs (performance repairs, 2; 0 to "
                             "10), scope (declared, the default, or leaves: benchmarks for every selected leaf "
                             "with source of its own that a benchmark is designed for, as before), max_benchmarks "
                             "(timed benchmarks a job "
                             "accepts under scope declared, 20; 1 to 200), max_claims (claims the list may hold, "
                             "10; 1 to max_benchmarks) and claims, the list of what the project states or "
                             "measures, one claim for each workload (for each capability, where its benchmark "
                             "code has more than five tasks) and no more of them than "
                             "max_claims, each {id, source: {file, line, quote}, kind: statement or "
                             "benchmark, measures, run (optional), capability, device: cpu or gpu, claimed_gpus "
                             "(optional), command (optional: the id of one of the manifest's "
                             "performance_commands, which then measures the claim, and no benchmark is designed "
                             "for it)}; discover-performance-claims lists the candidates for it. Without a "
                             "claim (plain on) no benchmark is written; the command claims of the manifest "
                             "(performance_commands) are measured all the same, and where it declares none "
                             "either nothing is measured and the result says that the project declares "
                             "no performance. A claim whose file does not hold its quote, whose capability the "
                             "plan has not, or whose command the manifest does not declare, is refused when the "
                             "review starts, every such claim in one "
                             "refusal. It needs the leaf test design "
                             "(--check-validation with design on)")
    review.add_argument("--check-executor", help="A JSON file saying where checks run: kind auto (default: a Slurm compute "
                        "node when one can be used, else here), local or slurm; workers, partition, account, qos, "
                        "constraint (node features), exclude (nodes no batch goes to), nodelist (the one node every "
                        "batch runs on), gpu_partition and gpu_qos (where the batches that need a GPU go instead of "
                        "partition and qos: a batch of checks one of which declares gpus, and a performance measurement "
                        "of benchmark files of device gpu), cpus, memory_mb (megabytes a batch asks for, "
                        "default 32768, and 4096 for each check where the job runs more than eight at once, at most "
                        "65536), client_environment (names of environment variables the scheduler's "
                        "commands are given beside SLURM_CONF and SLURM_CONF_SERVER, such as LD_LIBRARY_PATH), "
                        "gpus, gpu_request (the form of a batch's request for GPUs: gpus for --gpus=N, the default, "
                        "gpus-per-node for --gpus-per-node=N, gres for --gres=gpu:N), gpu_minimum (the fewest GPUs a "
                        "batch that needs any asks for, where a site gives a job whole nodes only), time_minutes, "
                        "queue_timeout (seconds the first batch, the probe, may wait in the queue, default 120; a later "
                        "batch may wait ten times as long), keep_alive, python")
    # The setting of earlier versions: a value is refused with the reason (source_reference.refuse_setting).
    review.add_argument("--source-reference", default=None, help=argparse.SUPPRESS)
    review.add_argument("--no-runner-trial", action="store_true",
                        help="Skip the trial each job makes as its first step: one small real call of every runner "
                             "that is not the built-in Codex command (a runner that fails it pauses the job, and a "
                             "resume tries again)")
    review.add_argument("--json", action="store_true")
    trial = sub.add_parser("runner-trial", help="Try every runner a review's jobs would use, except the built-in "
                                                "Codex command, with one small real call each")
    trial.add_argument("--runner", help="JSON file containing one fixed runner argv list (default: Codex exec, not tried)")
    trial.add_argument("--strategy", choices=("controller", "fixed"), default="controller")
    trial.add_argument("--controller-policy", help="The controller's JSON file as for review; its runner_argv is tried")
    trial.add_argument("--check-validation", help="The leaf test validity JSON file as for review, or off; its runner_argv "
                                                  "(the test designers') is tried")
    trial.add_argument("--timeout", type=float, default=None, help="Seconds one trial call may take (default 300)")
    trial.add_argument("--allow-execution", action="store_true")
    trial.add_argument("--json", action="store_true")
    for name, help_text in [
        ("review-status", "Read the status of a detached local execution review"),
        ("review-stop", "Stop accepting new submissions; running jobs continue"),
    ]:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("review_id")
        command.add_argument("--state-root", required=True)
        command.add_argument("--json", action="store_true")
    share = sub.add_parser(
        "share-preview", help="Create an expiring PUBLIC URL for a generated capability HTML page"
    )
    share.add_argument("html_path")
    share.add_argument(
        "--ttl", type=int, default=3600, help="Lifetime in seconds (default 3600; maximum 86400)"
    )
    share.add_argument("--cloudflared", help="Path to an installed cloudflared executable")
    share.add_argument("--json", action="store_true")
    for name, help_text in [
        ("preview-status", "Inspect a temporary public preview"),
        ("preview-stop", "Close a temporary public preview"),
    ]:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("preview_id")
        command.add_argument("--json", action="store_true")
    count = sub.add_parser(
        "count-tokens",
        help="Count the source and configuration tokens of a directory or one file as a job's size measurement "
             "counts what a candidate adds or changes; reads only, runs nothing, needs no job and no network")
    count.add_argument("path", nargs="?", default=".")
    count.add_argument("--json", action="store_true")
    sub.add_parser("serve", help="Run the local MCP server on stdio")
    plugin = sub.add_parser(
        "plugin-serve", help="Start MCP only with the plugin-matched installed package"
    )
    plugin.add_argument("--expected-version", required=True)
    from .cli_workflow import add_parsers
    add_parsers(sub)
    from .prompt_cli import add_parser
    add_parser(sub)
    from .effort_cli import add_parsers as add_task_effort
    add_task_effort(sub)
    from .trajectory_cli import add_parser as add_trajectory
    add_trajectory(sub)
    return parser


def _render(result):
    operation = result.get("operation", "verification")
    if operation in {"reset_plan", "reset"}:
        def mib(value):
            return f"{value / 1048576:.1f} MiB"
        status, errors = result.get("status"), result.get("errors", [])
        header = {"dry_run": "Reset plan (dry run; add --yes to act) for {}", "reset": "Reset complete for {}"}
        lines = [header.get(status, "Reset incomplete for {}: %d error(s)" % len(errors)).format(result["repository"])]
        if status != "dry_run":
            nothing = not result["working_roots"] and not result["branches"] and not result["worktrees"]
            lines += ["- nothing to reset"] if nothing else ["- done: " + label for label in result.get("done", [])]
            # What was left alone and why, also after a reset that acted: a root that is skipped is not reset.
            lines += [f"- skipped {item['path']}: {item['reason']}" for item in result["skipped"]]
            lines += ["Error: " + error for error in errors]
            lines += ["Limit: " + text for text in result["limitations"]]
            return "\n".join(lines)
        for root in result["working_roots"]:
            lines.append(f"- delete {root['path']} ({mib(root['bytes'])}): {', '.join(root['remove']) or 'nothing known'}"
                         + (f"; keeps unknown {', '.join(root['keep_unknown'])}" if root["keep_unknown"] else ""))
        for root, value in result["services"].items():
            active = [job["job_id"][:8] for job in value["jobs"] if job["active"]]
            if value["run_pages"] or value["reviews"] or active:
                lines.append(f"- stop in {Path(root).name}: {len(value['run_pages'])} run page(s), "
                             f"{len(value['reviews'])} review(s), {len(active)} active job(s)")
        lines += [f"- stop process {item['pid']}: {item['command']}" for item in result["processes"]]
        records = set(result.get("worktree_records", ()))  # folders that are gone: only what Git keeps of them
        lines += [f"- remove worktree {path}" + (" (what Git keeps of it: its folder is gone)" if path in records else "")
                  for path in result["worktrees"]]
        made = {item["branch"]: item for item in result.get("input_branches", ())}
        for name in result["branches"]:
            # An input branch goes with what was committed on it before a job: its commit is named, and
            # whether a branch that stays holds it.
            item = made.get(name)
            lines.append(f"- delete branch {name}" + ("" if item is None else
                         f" (the run's input branch, at {item['commit']}, with the test files committed on it"
                         + ("" if item["held_elsewhere"] else f"; no branch that stays holds that commit: git branch "
                            f"{name} {item['commit']} brings it back") + ")"))
        if result["codex_trust"]:
            lines.append(f"- forget Codex trust for {len(result['codex_trust'])} job folder(s)")
        lines += [f"- skip {item['path']}: {item['reason']}" for item in result["skipped"]]
        if not result["working_roots"] and not result["branches"] and not result["worktrees"]:
            lines.append("- nothing to reset")
        if result["repository_changes_left_untouched"]:
            lines.append(f"Repository changes left untouched: {len(result['repository_changes_left_untouched'])}")
        lines += ["Limit: " + text for text in result["limitations"]]
        return "\n".join(lines)
    if operation == "stop":
        lines = [f"- {item['action'].replace('_', ' ')} {item['kind'].replace('_', ' ')} {item['pid']} "
                 f"(started {item['started']}, {item['code']} code)" for item in result["processes"]]
        return "\n".join(lines + [("Dry run: " if result["dry_run"] else "") + result["summary"]])
    if operation == "run_watch":
        return "Watch ended: " + ("the job is terminal." if result.get("terminal") else
                                  "the job is paused and waits for its owner (job-status says why)."
                                  if result.get("paused") else "snapshot printed.")
    if operation == "runner_trial":
        from .runner_trial import LABELS, said
        lines = [said(record) + "".join("\n    " + line for line in record["errors"]) for record in result["runners"]]
        if result["not_tried"]:
            lines.append("Not tried (the built-in Codex command): the "
                         + ", the ".join(LABELS[name] for name in result["not_tried"]) + ".")
        return "\n".join(lines)
    if operation == "count_tokens":
        from .token_count import render
        return render(result)
    if operation == "inspect":
        lines = [
            f"nanolize inspection: {result['root']} (scope: {result['scope']})",
            f"{result['metrics']['source_files']} source files; {result['metrics']['source_lines']} source lines; {result['candidate_count']} review candidates",
        ]
        for item in result["candidates"]:
            location = item["locations"][0]
            at = location["path"] + (f":{location['line']}" if "line" in location else "")
            lines.append(f"- {item['kind']} at {at}: {'; '.join(item['reasons'])}")
        for message in result["warnings"]:
            lines.append("Warning: " + message)
        for message in result["limitations"]:
            lines.append("Limit: " + message)
        return "\n".join(lines)
    # Preserve all verification details in human output too; no hidden green summary.
    return json.dumps(result, indent=2, ensure_ascii=False)


def main(argv=None):
    if argv is None:  # the entry of a process an owner started, not a caller's own argv (owner_process)
        from .owner_process import begin
        begin()
    args = _parser().parse_args(argv)
    design_exit = None
    try:
        if args.command in {"serve", "plugin-serve"}:
            if args.command == "plugin-serve":
                from .runtime import pin
                pin(sys.argv[1:] if argv is None else list(argv))  # this session keeps one code version
                try:
                    installed = importlib.metadata.version("nanolize")
                except importlib.metadata.PackageNotFoundError:
                    raise ValueError(
                        "Install nanolize in this Python environment before loading the plugin"
                    ) from None
                if args.expected_version != __version__ or installed != __version__:
                    raise ValueError(
                        f"Plugin requires nanolize {args.expected_version}; runtime={__version__}, installed={installed}. Reinstall the matching checkout."
                    )
            from .mcp_server import main as serve

            serve()
            return 0
        if args.command == "prompts":
            from .prompt_cli import run
            return run(args)
        if args.command in {"task-effort-measure", "task-effort-report"}:
            from .effort_cli import run as task_effort
            return task_effort(args)[1]
        if args.command == "trajectory":
            from .trajectory_cli import run as trajectory
            return trajectory(args)
        from .cli_workflow import COMMANDS, dispatch
        if args.command in COMMANDS:
            result, design_exit = dispatch(args)
        elif args.command == "review":
            from .verification import _require_execution
            _require_execution(args.allow_execution)  # before any recipe or the private stdin token is read
            if args.api_only and not args.auth_token_stdin:
                raise ValueError("API-only review requires --auth-token-stdin")
            if args.auth_token_stdin and not args.api_only:
                raise ValueError("--auth-token-stdin is only used with --api-only")

            from .execution_server import start_execution_review
            from .repair_cli import read_argv
            read_recipe = _read_json
            runner = read_argv(args.runner, "--runner")
            prepare, candidate = read_recipe(args.prepare_checks), read_recipe(args.candidate_checks)
            installation = read_recipe(args.installation_checks)
            if args.prepare_checks and not isinstance(prepare, list):
                raise ValueError("--prepare-checks must contain a JSON check list")
            if args.candidate_checks and not isinstance(candidate, list):
                raise ValueError("--candidate-checks must contain a JSON check list")
            if args.installation_checks and (not isinstance(installation, list) or not installation):
                raise ValueError("--installation-checks must contain a nonempty JSON check list")
            if args.installation_python and not args.installation_checks:
                raise ValueError("--installation-python requires --installation-checks")
            from .source_reference import refuse_setting
            refuse_setting(args.source_reference)
            token = sys.stdin.read().strip() if args.auth_token_stdin else None
            result = start_execution_review(args.path, args.capabilities, args.state_root,
                base_ref=args.base_ref, runner_argv=runner, prepare_checks=prepare,
                candidate_checks=candidate, publish_remote=args.publish_remote,
                report_repository=args.report_repository, report_branch=args.report_branch,
                installation_checks=installation, installation_python=args.installation_python,
                mode=args.mode, retain_percent=args.retain, scope_preset=args.scope,
                allow_execution=args.allow_execution, api_only=args.api_only,
                auth_token=token, port=args.port, max_attempts=args.max_attempts,
                max_optimization_attempts=args.max_optimization_attempts,
                job_timeout=args.job_timeout, runner_timeout=args.runner_timeout,
                execution_backend=read_recipe(args.backend), public=args.public,
                # With --local-only the public options were always left unused; without it they ask
                # for a public review, which start_execution_review refuses to guess (--public).
                public_origin=None if args.local_only else args.public_origin,
                public_port=0 if args.local_only else args.public_port,
                cloudflared=None if args.local_only else args.cloudflared, public_max_jobs=args.public_max_jobs,
                check_validation=_check_validation(args.check_validation),
                strategy=args.strategy,
                controller_policy=_controller_policy(args.controller_policy, args.parallel, args.strategy),
                check_executor=read_recipe(args.check_executor),
                known_unstable_checks=args.known_unstable_check, max_total_tokens=args.max_total_tokens,
                carry=args.carry, original_overlap=_original_overlap(args.original_overlap),
                original_replay=_original_replay(args.original_replay),
                performance=_performance(args.performance),
                runner_trial=not args.no_runner_trial, unattended=args.unattended,
                on_submit_code=_submit_code_printer(),
                pair=args.pair, max_behavior_repairs=_behavior_repairs(args.max_behavior_repairs))
            # What the review says about the manifest's contract (graph_contract.notice) is no part of the receipt printed.
            _note(result.get("notice"))
            for text in result.get("check_notes", ()):  # nor what the readiness audit tells and does not block on
                _note(text)
            for text in result.get("inventory_notes", ()):  # nor what the snapshot of the original only noted
                _note(text)
            result = {key: value for key, value in result.items()
                      if key not in {"notice", "check_notes", "inventory_notes"}}
        elif args.command == "runner-trial":
            from .repair_cli import read_argv
            from .runner_trial import try_runners
            from .verification import _require_execution
            _require_execution(args.allow_execution)  # before any settings file is read
            result = try_runners(read_argv(args.runner, "--runner"), strategy=args.strategy,
                                 controller_policy=_read_json(args.controller_policy),
                                 check_validation=_check_validation(args.check_validation),
                                 timeout=args.timeout, allow_execution=args.allow_execution)
        elif args.command in {"review-status", "review-stop"}:
            from .execution_server import execution_review_status, stop_execution_review
            operation = execution_review_status if args.command == "review-status" else stop_execution_review
            result = operation(args.state_root, args.review_id)
        elif args.command == "share-preview":
            from .public_preview import share_capability_preview

            result = share_capability_preview(args.html_path, args.ttl, args.cloudflared)
        elif args.command in {"preview-status", "preview-stop"}:
            from .public_preview import capability_preview_status, stop_capability_preview

            operation = (
                capability_preview_status
                if args.command == "preview-status"
                else stop_capability_preview
            )
            result = operation(args.preview_id)
        elif args.command == "discover":
            from .capabilities import discover_capabilities

            result = discover_capabilities(args.path, entrypoints=args.entrypoint)
        elif args.command == "plan":
            from .capabilities import plan_capabilities
            from .verification import _write_json

            manifest = json.loads(Path(args.capabilities).read_text(encoding="utf-8"))
            from .modes import validate_selection
            retain, locked, excluded, decisions = args.retain, args.lock, args.exclude, None
            if args.selection:
                if args.scope is not None:
                    raise ValueError("Use either --selection or --scope, not both")
                decisions = json.loads(Path(args.selection).read_text(encoding="utf-8"))
                validate_selection(decisions, current=True)
                retain = decisions["retain_percent"] if retain is None else retain
                locked = decisions["locked"] + (locked or [])
                excluded = decisions["excluded"] + (excluded or [])
            result = plan_capabilities(
                args.path,
                manifest,
                50 if retain is None else retain,
                locked=locked,
                excluded=excluded, scope_preset=args.scope,
            )
            if decisions and decisions["manifest_sha256"] != result["manifest_sha256"]:
                raise ValueError("Selection belongs to a different capability manifest")
            from .graph_contract import notice
            _note(notice(result))  # what there is to say of the manifest's contract: said, and planned as before
            if args.output:
                destination = Path(args.output).absolute()
                if destination.suffix.lower() != ".json":
                    raise ValueError("Plan output must be a new .json file")
                _write_json(destination, result)
                result = {**result, "plan_path": str(destination)}
            # The scope check of the selection, beside the plan (and whole in a file of --state-root): what
            # the kept part still asks of what is left out. The plan that is written is the plan it always was.
            # It is made before the page is written, so that the page of a plan holds the check of that plan:
            # as the page shows it, in classes and counts (scope_check.public), and nothing else of the report.
            from . import scope_check
            plan = {key: value for key, value in result.items() if key != "plan_path"}
            checked = scope_check.attach(args.path, plan, args.state_root)
            if args.html:
                from .viewer import write_capability_view

                # A check that could not be made is said in what is printed; the page is then as it was.
                shown = {**result, "scope_check": scope_check.public(checked)} if "counts" in checked else result
                result = {**result, "html_path": write_capability_view(shown, args.html)}
            result = {**result, "scope_check": checked}
        elif args.command == "scope-audit":
            from .check_scope import inspect_check_scope
            plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
            result = inspect_check_scope(args.path, plan)
        elif args.command == "contract-propose":
            from .graph_contract import convert_to
            # The output path is looked at first: nothing is converted or written when it is taken.
            result = convert_to(args.path, _read_json(args.manifest), args.output, keep_checks=args.keep_checks,
                                carry=not args.no_carry, recover=not args.no_recover,
                                accept_proposed=args.accept_proposed_names,
                                # An option that was written and names nothing is refused by the conversion.
                                **({"keep": [item.strip() for value in args.carry for item in value.split(",") if item.strip()]}
                                   if args.carry is not None else {}),
                                **({"inputs": [[item.strip() for item in value.split(",") if item.strip()]
                                               for value in args.build_inputs]} if args.build_inputs else {}))
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        elif args.command == "input-branch":
            from .input_branch import input_branch
            result = input_branch(args.path, args.state_root, commit=args.commit, message=args.message,
                                  close=args.close, delete_branch=args.delete_branch, force=args.force,
                                  give_up=args.give_up)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        elif args.command == "install-check":
            from .workflow import capability_plan, check_installation
            checks = json.loads(Path(args.checks).read_text(encoding="utf-8"))
            result = check_installation(args.path, checks, output=args.output,
                python_executable=args.python_executable, allow_execution=args.allow_execution,
                plan=capability_plan(json.loads(Path(args.plan).read_text(encoding="utf-8"))) if args.plan else None)
        elif args.command == "report":
            from .workflow import create_run_report
            from .repair_cli import repair_options
            result = create_run_report(args.path, args.verification,
                installation_path=args.installation, output=args.output, html_output=args.html,
                site_output=args.site, mapping=args.mapping, **repair_options(args))
        elif args.command == "design-tests":
            from .leaf_test_design import design_leaf_tests
            from .repair_cli import read_argv
            result = design_leaf_tests(args.path, _read_json(args.manifest),
                                       check_validation=_check_validation(args.check_validation),
                                       test_template=_read_json(args.test_template),
                                       designer_argv=read_argv(args.designer_argv, "--designer-argv"),
                                       rounds=args.rounds, state_root=args.state_root, base_ref=args.base_ref,
                                       reviewer_argv=read_argv(args.reviewer_argv, "--reviewer-argv"),
                                       allow_execution=args.allow_execution)
        elif args.command == "scope-baseline":
            from .capability_verification import capture_capability_baseline

            plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
            result = capture_capability_baseline(
                args.path, plan, output=args.output, allow_execution=args.allow_execution,
                check_validation=_check_validation(args.check_validation),
            )
        elif args.command == "scope-verify":
            from .standalone_repair import verify_and_repair
            from .repair_cli import repair_options
            if args.output:
                destination = Path(args.output).absolute()
                if destination.suffix.lower() != ".json" or destination.exists() or destination.is_symlink():
                    raise ValueError("Verification output must be a new .json file")

            result = verify_and_repair(
                "scope", args.path, args.baseline, allow_execution=args.allow_execution,
                **repair_options(args)
            )
            if args.html:
                from .viewer import write_capability_view

                result = {
                    **result,
                    "html_path": write_capability_view(result["plan"], args.html, result),
                }
            if args.output:
                from .verification import _write_json
                _write_json(Path(args.output).absolute(), result)
        elif args.command == "inspect":
            from .analysis import inspect_repository

            result = inspect_repository(args.path, args.scope, args.limit)
        elif args.command == "count-tokens":
            from .token_count import count

            result = count(args.path)
        elif args.command == "baseline":
            from .verification import capture_baseline

            checks = json.loads(Path(args.checks).read_text(encoding="utf-8"))
            result = capture_baseline(
                args.path,
                checks,
                output=args.output,
                scope=args.scope,
                allow_execution=args.allow_execution,
            )
        else:
            from .standalone_repair import verify_and_repair
            from .repair_cli import repair_options

            result = verify_and_repair(
                "repository", args.path, args.baseline, allow_execution=args.allow_execution,
                **repair_options(args)
            )
        print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else _render(result))
        if design_exit is not None:
            return design_exit
        if args.command == "share-preview":
            return 0 if result.get("status") == "ready" else 1
        if args.command in {"review", "review-status"}:
            return 0 if result.get("status") == "ready" else 1
        if args.command == "runner-trial":
            return 0 if result.get("status") == "passed" else 1  # every tried runner passed
        if args.command == "review-stop":
            return 0 if result.get("status") == "stopped" else 1
        if args.command in {"preview-status", "preview-stop"}:
            return 0 if result.get("status") not in {"unavailable", "failed", "stopping"} else 1
        if args.command in {"inspect", "discover"}:
            return 0 if result["complete"] else 2
        if args.command == "count-tokens":
            return 0 if result["complete"] else 1  # 1: a subtotal, something could not be measured
        if args.command == "plan":
            return 0 if result["complete"] and result["status"] in {"planned", "rewrite_planned"} else 1
        if args.command == "scope-audit":
            return 0 if not result.get("issues") else 1
        if args.command == "install-check":
            return 0 if result.get("status") == "passed" else 1
        if args.command == "report":
            return 0 if result.get("status") == "checks_passed" and size_target_allows_delivery(result) else 1
        if args.command in {"baseline", "scope-baseline"}:
            return 0 if result.get("verification_status") == "ready" else 1
        if args.command == "design-tests":
            return 0 if result.get("status") in {"prepared", "no_targets"} else 1
        if args.command == "scope-verify":
            return (
                0
                if result.get("status") == "checks_passed" and size_target_allows_delivery(result)
                else 1
            )
        return 0 if result.get("status") == "checks_passed" else 1
    except Exception as exc:
        # A refusal is reported, not a traceback. So is a job's stop that an owner's command meets
        # (execution.JobStopped: a resume refused for the budget it lacks, whose words say what to
        # add), which is no ValueError or RuntimeError; its module is loaded only for an error.
        from .execution import JobStopped
        from .scopes import UnknownRule  # a job whose plan another version's rule cut: a refusal with its words
        if not isinstance(exc, (ValueError, OSError, PermissionError, RuntimeError, JobStopped, UnknownRule)):
            raise
        if getattr(args, "json", False):
            print(
                json.dumps(
                    {"schema_version": 1, "error": type(exc).__name__, "message": str(exc),
                     **({"code": exc.code} if hasattr(exc, "code") else {})},
                    ensure_ascii=False,
                )
            )
        else:
            print("nanolize: " + str(exc), file=sys.stderr)
        return 2
