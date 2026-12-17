# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI adapters for evidence, installed contracts and owned job controls."""

from __future__ import annotations

from .rewrite_policy import size_target_allows_delivery
from .records import loads_strict

import json
import os
from pathlib import Path
import stat

# Commands on one job directory (job_debug); control* are the controller branches' names for them.
JOB_COMMANDS = {"job-tools", "job-state", "job-call", "job-step", "job-fork", "job-answer", "job-diagnose",
                "control", "control-answer", "control-diagnose", "job-authorize", "control-authorize"}
REQUEST_ID_HELP = ("Name this call: the same call made again under the name returns the recorded result and runs "
                   "nothing; another call under it is refused")
BACKGROUND_HELP = ("On a running controller job: return once the call has started; get_operation_status and "
                   "cancel_operation take its operation id")
COMMANDS = {"identity", "workflow", "discover-evidence", "discover-performance-claims", "evidence", "export-bundle",
            "verify-bundle", "doctor", "job-status", "job-cancel", "job-resume", "job-cleanup",
            "bind-understanding", "report-publish", "report-status",
            "knowledge-build", "knowledge-export", "knowledge-query",
            "run-dashboard", "run-progress", "run-dashboard-status", "run-dashboard-stop",
            "env-propose", "env-prepare", "codegraph-prepare", "code-index", "run-watch", "run-dashboard-restart", "reset", "stop",
            "job-hold", "job-unstable", "review-submit", *JOB_COMMANDS}


def add_parsers(sub):
    knowledge = sub.add_parser("knowledge-build", help="Build agent knowledge and an updated capability manifest without executing source")
    knowledge.add_argument("path")
    knowledge.add_argument("--capabilities", required=True)
    knowledge.add_argument("--enrichment", help="Declarative contract, relation and evidence enrichment JSON")
    knowledge.add_argument("--output", help="Write the updated manifest to a new JSON file")
    knowledge.add_argument("--json", action="store_true")
    export = sub.add_parser("knowledge-export", help="Export a fixed capability scope as an agent knowledge package")
    export.add_argument("--plan", required=True)
    export.add_argument("--output", required=True, help="New package directory")
    export.add_argument("--json", action="store_true")
    query = sub.add_parser("knowledge-query", help="Query a validated local agent knowledge package without executing its content")
    query.add_argument("package_dir")
    query.add_argument("--capability", dest="capability_id")
    query.add_argument("--query")
    query.add_argument("--limit", type=int, default=20)
    query.add_argument("--json", action="store_true")
    publish = sub.add_parser("report-publish", help="Publish a generated graph report to public GitHub Pages")
    publish.add_argument("site_dir")
    publish.add_argument("--repository", required=True, help="Explicit public report destination OWNER/REPO")
    publish.add_argument("--branch", default="gh-pages")
    publish.add_argument("--prefix")
    publish.add_argument("--output", help="Save the deployment receipt to a new JSON file")
    publish.add_argument("--allow-publication", action="store_true")
    publish.add_argument("--json", action="store_true")
    status = sub.add_parser("report-status", help="Check report deployment and anonymous HTTPS access")
    status.add_argument("receipt", help="Saved report publication receipt JSON")
    status.add_argument("--output", help="Save the refreshed receipt to a new JSON file")
    status.add_argument("--json", action="store_true")
    understanding = sub.add_parser("bind-understanding", help="Bind a capability manifest to the structure index of its repository")
    understanding.add_argument("path", nargs="?", default=".")
    understanding.add_argument("--manifest", required=True, help="The capability manifest to bind (a JSON file)")
    understanding.add_argument("--output", required=True, help="Write the bound manifest to this new .json file")
    understanding.add_argument("--state-root", required=True,
                               help="The state directory in whose store the structure index was built")
    understanding.add_argument("--json", action="store_true")
    identity = sub.add_parser("identity", help="Inspect the running operation contract")
    identity.add_argument("--expected-digest")
    identity.add_argument("--catalog", action="store_true")
    identity.add_argument("--json", action="store_true")
    workflow = sub.add_parser("workflow", help="Read the versioned workflow stages")
    workflow.add_argument("--json", action="store_true")
    discover = sub.add_parser("discover-evidence", help="Retain static evidence and return a small summary")
    discover.add_argument("path", nargs="?", default=".")
    discover.add_argument("--store-dir")
    discover.add_argument("--scope", default=".")
    discover.add_argument("--entrypoint", action="append")
    discover.add_argument("--capabilities")
    discover.add_argument("--references", help="JSON structured source, symbol, test-node or document references")
    discover.add_argument("--json", action="store_true")
    claims = sub.add_parser("discover-performance-claims",
                            help="List where the project speaks of its own performance and where it measures it: "
                                 "candidates for the claims of --performance. Reads the files Git tracks; imports "
                                 "and runs nothing")
    claims.add_argument("path", nargs="?", default=".")
    claims.add_argument("--output", help="Write the whole result to this new .json file (outside the repository or "
                                         "under its .nanolize directory) and print it without the candidates, with "
                                         "the file's path")
    claims.add_argument("--json", action="store_true")
    evidence = sub.add_parser("evidence", help="Read a bounded page of retained static evidence")
    evidence.add_argument("path", nargs="?", default=".")
    evidence.add_argument("--id", required=True, dest="evidence_id")
    evidence.add_argument("--store-dir")
    evidence.add_argument("--offset", type=int, default=0)
    evidence.add_argument("--limit", type=int, default=50)
    for field in ("query", "capability", "entrypoint", "check-id", "section", "expected-identity"):
        evidence.add_argument("--" + field)
    evidence.add_argument("--json", action="store_true")
    bundle = sub.add_parser("export-bundle", help="Export the frozen verification contract and pinned CI digest")
    bundle.add_argument("path", nargs="?", default=".")
    bundle.add_argument("--baseline", required=True)
    bundle.add_argument("--output", required=True)
    bundle.add_argument("--json", action="store_true")
    verify = sub.add_parser("verify-bundle", help="Run the same frozen comparisons in a fresh checkout")
    verify.add_argument("path", nargs="?", default=".")
    verify.add_argument("--bundle", required=True)
    verify.add_argument("--expected-sha256", required=True)
    verify.add_argument("--python", dest="python_executable")
    verify.add_argument("--output")
    verify.add_argument("--environment", help="JSON values for the bundle's hashed environment commitments")
    verify.add_argument("--allow-execution", action="store_true")
    verify.add_argument("--json", action="store_true")
    from .repair_cli import add_repair_arguments
    add_repair_arguments(verify)
    doctor = sub.add_parser("doctor", help="Diagnose task prerequisites without running target code or submitting jobs")
    doctor.add_argument("path", nargs="?", default=".")
    for field in ("capabilities", "requirements", "backend", "runner", "check-executor"):
        doctor.add_argument("--" + field, help="Owner-supplied JSON configuration")
    doctor.add_argument("--json", action="store_true")
    for name in ("job-status", "job-cancel", "job-resume", "job-cleanup", "job-hold"):
        command = sub.add_parser(name, help="Inspect or control one owned execution job"
                                 + ("; hold stops it after its current step, resumable, a controller job also "
                                    "between two steps of its freeze (a fixed job without a checkpoint yet: once "
                                    "its contract is sealed)" if name == "job-hold" else ""))
        command.add_argument("review_id")
        command.add_argument("job_id")
        command.add_argument("--state-root", required=True)
        if name not in {"job-status", "job-hold"}:
            command.add_argument("--allow-execution", action="store_true")
        if name == "job-resume":
            command.add_argument("--add-seconds", type=float, default=None,
                                 help="Add this much active run time to the job's budget first: a job that "
                                      "ran out of time continues from its checkpoint")
            command.add_argument("--add-tokens", type=int, default=None,
                                 help="Add this many tokens to the job's token limit first: a job that spent "
                                      "its limit continues from its checkpoint")
            command.add_argument("--checks-local", action="store_true",
                                 help="Run the job's checks on this machine from now on (for a job whose "
                                      "compute node cannot be used): its baseline is captured again here")
            command.add_argument("--exclude-unrunnable", action="store_true",
                                 help="Run the job without the checks its freeze found it cannot execute here "
                                      "(they need a GPU): none of them runs; behavior checks are listed as no "
                                      "criteria, the owner's delivery and installation checks as not run (a gap), "
                                      "and preparation recipes are left out")
            command.add_argument("--deliver", action="store_true",
                                 help="Deliver the best candidate there is, with what it still fails listed, "
                                      "instead of waiting for more budget")
            command.add_argument("--adopt-runtime", action="store_true",
                                 help="Take a job that other nanolize code created onto this code and continue "
                                      "it here: allowed where both run by the same operation contract; the "
                                      "job's configuration then names this code and keeps the earlier one, and "
                                      "its record says so (runtime_adopted)")
        command.add_argument("--json", action="store_true")
    submit = sub.add_parser("review-submit", help="Submit a prepared review without its page (a run nobody attends): "
                            "its running service starts the job; the same selection again returns that job")
    submit.add_argument("review_id")
    submit.add_argument("--state-root", required=True)
    submit.add_argument("--scope", choices=("core", "all"), default=None,
                        help="Start from core features or all, as the page's preset buttons (default: start from "
                             "the review's own selection)")
    submit.add_argument("--lock", action="append", default=None,
                        help="Also keep this capability and its dependencies, on top of the selection it starts from")
    submit.add_argument("--exclude", action="append", default=None,
                        help="Also remove this optional capability and its dependents; what the selection it starts "
                             "from leaves out stays out")
    submit.add_argument("--retain", type=float, default=None,
                        help="Final source + configuration tokens as a percentage of the original (default: the review's)")
    submit.add_argument("--submit-code", default=None, metavar="CODE",
                        help="The review's submit code (required): nanolize review prints it on its terminal "
                             "when the review starts, and the receipt of a review started with --unattended "
                             "carries it as submit_code")
    submit.add_argument("--scope-reason", default=None, metavar="TEXT",
                        help="For a review whose scope check blocks: why the job should start although the check "
                             "holds something against the selection (the refusal names it). A review that makes "
                             "the check keeps it with the job; a review started with nanolize review makes no "
                             "check and keeps no reason")
    submit.add_argument("--allow-execution", action="store_true")
    submit.add_argument("--json", action="store_true")
    unstable = sub.add_parser("job-unstable", help="Declare checks of an owned job unstable (owner only; runs nothing): "
                              "one that both failed and passed on the same candidate then no longer blocks acceptance")
    unstable.add_argument("review_id")
    unstable.add_argument("job_id")
    unstable.add_argument("--state-root", required=True)
    unstable.add_argument("--check", action="append", required=True, metavar="NAME")
    unstable.add_argument("--json", action="store_true")
    tools = sub.add_parser("job-tools", help="List the job tools (each stage of a job as one callable step)")
    tools.add_argument("--job-dir", help="Also say which tools this job's state allows now")
    tools.add_argument("--json", action="store_true")
    state = sub.add_parser("job-state", help="Show a job's checkpoint, progress, operations and next step")
    state.add_argument("job_dir")
    state.add_argument("--all", action="store_true", help="List every operation, not only this session's")
    state.add_argument("--artifact", help="Show one ledger artifact (for example verification-3) instead")
    state.add_argument("--json", action="store_true")
    call = sub.add_parser("job-call", help="Run one job tool on a held job or a fork, or have a running "
                          "controller job's worker run it between two steps (atomic stage debugging)")
    call.add_argument("job_dir")
    call.add_argument("tool")
    call.add_argument("--params", help="Tool parameters as a JSON object, inline or in a file")
    call.add_argument("--request-id", help=REQUEST_ID_HELP)
    call.add_argument("--background", action="store_true", help=BACKGROUND_HELP)
    call.add_argument("--allow-execution", action="store_true")
    call.add_argument("--json", action="store_true")
    step = sub.add_parser("job-step", help="Run the next steps of a held job's or a fork's own strategy")
    step.add_argument("job_dir")
    step.add_argument("--count", type=int, default=1)
    step.add_argument("--allow-execution", action="store_true")
    step.add_argument("--json", action="store_true")
    answer = sub.add_parser("job-answer", help="Answer the controller's clarification request (owner only; then resume)")
    answer.add_argument("job_dir")
    answer.add_argument("request_id")
    given = answer.add_mutually_exclusive_group(required=True)
    given.add_argument("--answer", help="Source-free behavior description (1 to 4000 characters); the controller and "
                                        "the authors read it, so never repeat in it what a report says of the issue "
                                        "check_report_not_trusted (how a rewritten report is found)")
    given.add_argument("--answer-file", type=Path, help="A UTF-8 text file holding the answer")
    answer.add_argument("--expected-revision", help="Refuse unless this is the job's owner revision (initial)")
    answer.add_argument("--json", action="store_true")
    diagnose = sub.add_parser("job-diagnose", help="Explain issues that failed in one piece of saved evidence "
                              "(owner only; source-free guidance, never a pass)")
    diagnose.add_argument("job_dir")
    diagnose.add_argument("--evidence-id", required=True, help="A checks, verification or installation artifact")
    diagnose.add_argument("--diagnostics", required=True,
                          help='A JSON file {"diagnostics": [{"issue_id", "summary", ...}]}; the controller and the '
                               "authors read it, so never repeat in it what a report says of the issue "
                               "check_report_not_trusted (how a rewritten report is found)")
    diagnose.add_argument("--expected-revision", help="Refuse unless this is the job's owner revision (initial)")
    diagnose.add_argument("--json", action="store_true")
    for name in ("job-authorize", "control-authorize"):  # the second: the controller branches' name
        authorize = sub.add_parser(name, help="Authorize a revision of a controller job's checks or knowledge "
                                   "(owner only; runs nothing, and the checks it adds may run once resumed)")
        authorize.add_argument("job_dir")
        authorize.add_argument("--revision", required=True, help='A JSON file: {"reason", and checks, prepare_checks, '
                               'candidate_checks or installation_checks to append and/or a whole "knowledge" library}')
        authorize.add_argument("--request-id", help="The controller's revision request this approves, as proposed")
        authorize.add_argument("--expected-revision", required=name == "control-authorize",
                               help="Refuse unless this is the job's owner revision")
        authorize.add_argument("--allow-execution", action="store_true")
        authorize.add_argument("--json", action="store_true")
    # The controller branches' names for the same commands.
    control = sub.add_parser("control", help="job-state; with a tool, job-call (parameters in a JSON file)")
    control.add_argument("job_dir")
    control.add_argument("tool", nargs="?")
    control.add_argument("--arguments", help="A JSON file holding the tool's parameters object")
    control.add_argument("--request-id", help=REQUEST_ID_HELP)
    control.add_argument("--background", action="store_true", help=BACKGROUND_HELP)
    control.add_argument("--allow-execution", action="store_true")
    control.add_argument("--json", action="store_true")
    for name, key, field, about in (("control-answer", "--request-id", "--answer", 'job-answer ({"answer"} file)'),
                                    ("control-diagnose", "--evidence-id", "--diagnostics", "job-diagnose")):
        command = sub.add_parser(name, help=about + " with a required owner revision")
        command.add_argument("job_dir")
        command.add_argument(key, required=True)
        command.add_argument(field, required=True, help="A JSON file")
        command.add_argument("--expected-revision", required=True)
        command.add_argument("--allow-execution", action="store_true", help="Accepted; nothing runs")
        command.add_argument("--json", action="store_true")
    fork = sub.add_parser("job-fork", help="Copy a job at its sealed checkpoint, with its own worktree and branch")
    fork.add_argument("job_dir")
    fork.add_argument("--output", help="New fork directory (default: <state-root>/forks/<job>-<id>). Give it a "
                                       "directory of its own to lie in: the fork's sessions and checks are kept "
                                       "from the directory that holds it")
    fork.add_argument("--json", action="store_true")
    dashboard = sub.add_parser("run-dashboard", help="Open a local six-stage run page before discovery; starts no job")
    dashboard.add_argument("path")
    dashboard.add_argument("--state-root", required=True)
    dashboard.add_argument("--port", type=int, default=0)
    dashboard.add_argument("--title")
    dashboard.add_argument("--cn", action="store_true", help="Serve the page in Chinese (zh-CN)")
    dashboard.add_argument("--json", action="store_true")
    progress = sub.add_parser("run-progress", help="Record host-agent progress for the discover or scope stage")
    progress.add_argument("run_id")
    progress.add_argument("--state-root", required=True)
    progress.add_argument("--stage", required=True, choices=["discover", "scope"])
    progress.add_argument("--status", required=True, choices=["pending", "active", "done", "failed"])
    progress.add_argument("--summary")
    progress.add_argument("--metrics", help="JSON file with up to 12 {label, value} rows")
    progress.add_argument("--steps", help="Up to 12 {label, status, optional id} rows, as inline JSON starting with [ or a JSON file; "
                          "status is pending, active, done, failed or skipped; a batch whose rows all carry an id updates only those steps")
    progress.add_argument("--review-id", help="Link stages 03-06 to this started review's job")
    progress.add_argument("--json", action="store_true")
    reset = sub.add_parser("reset", help="Remove nanolize's own runs, jobs, worktrees, branches and test environment for a repository (dry run unless --yes)")
    reset.add_argument("path", help="The repository nanolize was run on")
    reset.add_argument("--working-root", action="append", default=[], help="Another nanolize working root outside the repository")
    reset.add_argument("--yes", action="store_true", help="Act; without it only the plan is printed")
    reset.add_argument("--json", action="store_true")
    stop = sub.add_parser("stop", help="Cancel running jobs and stop run pages, review services and MCP servers "
                          "on older code left by earlier sessions")
    stop.add_argument("--dry-run", action="store_true", help="List what would be stopped; signal nothing")
    stop.add_argument("--all", action="store_true", help="Also stop other sessions' MCP servers on this code version")
    stop.add_argument("--json", action="store_true")
    restart = sub.add_parser("run-dashboard-restart", help="Serve an existing run page again, on its previous port when free")
    restart.add_argument("run_id")
    restart.add_argument("--state-root", required=True)
    restart.add_argument("--port", type=int)
    language = restart.add_mutually_exclusive_group()
    language.add_argument("--cn", action="store_const", const="zh-CN", dest="language",
                          help="Switch the page to Chinese (zh-CN); default keeps its language")
    language.add_argument("--en", action="store_const", const="en", dest="language", help="Switch the page to English")
    restart.add_argument("--json", action="store_true")
    for name in ("run-dashboard-status", "run-dashboard-stop"):
        command = sub.add_parser(name, help="Inspect or stop one local run page")
        command.add_argument("run_id")
        command.add_argument("--state-root", required=True)
        command.add_argument("--json", action="store_true")
    watch = sub.add_parser("run-watch", help="Terminal live view: stage bar plus main agent, subagent and runner output")
    watch.add_argument("--state-root", required=True)
    watch.add_argument("--run-id", help="Defaults to the most recently updated run")
    watch.add_argument("--interval", type=float, default=1.0, help="Seconds between refreshes (default 1)")
    watch.add_argument("--once", action="store_true", help="Print the current state and recorded activity, then exit")
    watch.add_argument("--no-color", action="store_true")
    watch.add_argument("--codex-home", help="Codex home with sessions/ (default: $CODEX_HOME or ~/.codex)")
    watch.add_argument("--json", action="store_true")
    propose = sub.add_parser("env-propose", help="Statically read runtime and test requirements; runs nothing")
    propose.add_argument("path")
    propose.add_argument("--json", action="store_true")
    prepare = sub.add_parser("env-prepare", help="Create a venv outside the repository and install reviewed requirements")
    prepare.add_argument("path")
    prepare.add_argument("--output", required=True, help="New directory for the environment")
    prepare.add_argument("--requirement", action="append", default=[], help="Repeat for each requirement")
    prepare.add_argument("--requirements-file", help="JSON list of requirement strings")
    prepare.add_argument("--python", help="Base interpreter; defaults to the one running nanolize")
    prepare.add_argument("--timeout", type=float, default=3600,
                         help="Seconds the environment's installation may take in all (default 3600, at most 7200)")
    prepare.add_argument("--mode", choices=("create", "add", "status"), default="create",
                         help="add: install further requirements into an environment this command created; "
                              "status: say how far its installation is")
    prepare.add_argument("--index-url", help="Package index for this install step (https, no credentials)")
    prepare.add_argument("--extra-index-url", action="append", default=[], help="Repeat for each additional index")
    prepare.add_argument("--wait", type=float, help="Seconds to wait for the background installation before "
                                                    "returning its progress (default: until it has ended)")
    prepare.add_argument("--ecosystem", choices=("python", "node"), default="python",
                         help="node: a Node that satisfies the project and its lock file installed once, "
                              "instead of a venv")
    prepare.add_argument("--node", help="With --ecosystem node: the absolute path of the Node to use; "
                                        "defaults to the one on PATH, else the official build is fetched")
    prepare.add_argument("--git-dependencies", action="store_true",
                         help="With --ecosystem node: install a project that fetches dependencies from Git, whose "
                              "own prepare scripts the package manager then runs")
    prepare.add_argument("--allow-execution", action="store_true")
    prepare.add_argument("--json", action="store_true")
    codegraph = sub.add_parser("codegraph-prepare", help="Install the pinned codegraph bundle into nanolize's own "
                               "tools directory, or reuse it")
    codegraph.add_argument("--archive", help="The platform package's archive as a local file, for a machine without "
                           "the registry; it is checked against the pinned sha512 like a download")
    codegraph.add_argument("--timeout", type=float, default=600)
    codegraph.add_argument("--allow-execution", action="store_true")
    codegraph.add_argument("--json", action="store_true")
    index = sub.add_parser("code-index", help="Build the structure index of a checkout at its commit with the "
                           "pinned codegraph, or find it in the state directory")
    index.add_argument("path")
    index.add_argument("--state-root", required=True, help="The run's state directory, outside the repository")
    index.add_argument("--timeout", type=float, default=600)
    index.add_argument("--allow-execution", action="store_true")
    index.add_argument("--json", action="store_true")


def read_json(path):
    return loads_strict(Path(path).read_bytes()) if path else None


def _owner_message(path, field):
    """The one field of an owner's JSON file: {"answer": ...} or {"diagnostics": [...]}."""
    value = read_json(path)
    if not isinstance(value, dict) or set(value) != {field}:
        raise ValueError(str(path) + " must hold a JSON object with exactly one field, " + field)
    return value[field]


def _understanding_json(path):
    """Read bounded regular JSON data, never a project script or pipe."""
    source = Path(path).expanduser()
    if not stat.S_ISREG(source.lstat().st_mode):
        raise ValueError("Understanding input must be a regular, non-symlink JSON file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(source, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Understanding input changed into a non-regular file")
        raw = stream.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024:
        raise ValueError("Understanding JSON input exceeds the 32 MiB limit")
    return loads_strict(raw)


BOUND_LISTED = 20  # the entries of each list of a binding report that the answer repeats; its counts are whole


def bind_understanding_artifacts(path, manifest_path, output_path, state_root):
    """The bind_understanding tool and ``nanolize bind-understanding``: the manifest at
    ``manifest_path`` bound to the structure index that was built for the repository at ``path``
    in the store of ``state_root`` (understanding.bind_understanding).

    The bound manifest is written to ``output_path``, a new .json file outside the repository or
    under its .nanolize directory (anywhere else in the repository it would be an uncommitted file
    of the tree it is bound to); the manifest at ``manifest_path`` is not changed. The binding
    report is written beside the index, in the store that job sessions cannot read, as
    ``binding-<first 16 hex of the manifest digest>.json``. The answer names both files and
    repeats the report's counts and the first entries of its lists.

    A repository or an index that cannot be bound is an answer, not a failure: ``status``
    "unbound" with ``reason`` and ``next_step``, nothing written, and ``manifest_path`` the
    manifest to go on with. The output path is looked at before anything is read. The manifest is
    put in place whole or not at all, never over a file that appeared meanwhile, and a manifest
    whose report could not be written is taken back, so a failure leaves no half of the pair."""
    import uuid

    from .records import write_json
    from .understanding import bind_understanding

    root = Path(path).expanduser().resolve(strict=True)
    destination = Path(output_path).expanduser().absolute()
    if destination.suffix.lower() != ".json":
        raise ValueError("The bound manifest is written to a new .json file")
    if os.path.lexists(destination):
        raise ValueError("The output path exists already, and a manifest is never written over: " + str(destination)
                         + "; nothing was bound or written")
    if not destination.parent.is_dir():
        raise ValueError("The directory of the output path does not exist: " + str(destination.parent)
                         + "; nothing was bound or written")
    resolved = destination.resolve()
    if resolved.is_relative_to(root) and not resolved.is_relative_to(root / ".nanolize"):
        raise ValueError("Write the bound manifest outside the repository or inside its .nanolize directory: a "
                         "file elsewhere in the repository is an uncommitted file of the tree the manifest is bound to")
    result = bind_understanding(root, _understanding_json(manifest_path), state_root=state_root)
    answer = {"schema_version": 1, "operation": "understanding_binding", "status": result["status"]}
    if result["status"] != "bound":
        return {**answer, "reason": result["reason"], "next_step": result["next_step"], "detail": result["detail"],
                "manifest_path": str(manifest_path)}
    report = {key: value for key, value in result["report"].items() if key != "index_path"}
    report_path = Path(result["report"]["index_path"]).parent / ("binding-" + report["manifest_sha256"][:16] + ".json")
    temporary = destination.with_name(".nanolize-" + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(result["manifest"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.link(temporary, destination)  # whole, and never over a file that appeared since the path was looked at
    except FileExistsError:
        raise ValueError("The output path exists already, and a manifest is never written over: " + str(destination)
                         + "; nothing was written") from None
    finally:
        temporary.unlink(missing_ok=True)
    try:
        write_json(report_path, report)
    except BaseException:
        destination.unlink(missing_ok=True)  # no manifest without the report that belongs to it
        raise
    hints_only = sorted(set(report["hints"]) - set(report["sites"]))
    lists = {"undeclared_pairs": report["undeclared_pairs"], "declared_without_edge": report["declared_without_edge"],
             "hint_only_pairs": hints_only, "not_indexed": report["not_indexed"]}
    return {**answer, "manifest_path": str(destination), "manifest_sha256": report["manifest_sha256"],
            "report_path": str(report_path), "graph_sha256": report["graph_sha256"], "coverage": report["coverage"],
            "counts": {**report["counts"], **{name: len(entries) for name, entries in lists.items()}},
            **{name: entries[:BOUND_LISTED] for name, entries in lists.items()},
            "next_step": "Plan the manifest at manifest_path (plan_capabilities). The report at report_path has every "
                         "place of every reference. Read undeclared_pairs first: the first capability's code refers "
                         "to the second's, and keeping the first does not keep the second, so either a dependency "
                         "is missing from the manifest or the reference has to go when the second is left out. "
                         "A changed manifest is bound again before it is planned."}


def propose_contract_manifest(path, manifest_path, output_path, **options):
    """The propose_contract tool: what nanolize contract-propose does with the same arguments.

    The manifest at ``manifest_path`` is converted (graph_contract.convert, which takes ``options``)
    and written to ``output_path``, which must not exist: the owner's manifest and any earlier
    proposal stay as they are, and nothing is converted or written into the repository when the
    path is taken (graph_contract.convert_to). Returns convert's report with where the manifest
    was written.

    ``carry`` of the tool is one parameter for two things: false switches the carrying of pure
    data tables off, and a list is the owner's keep list (convert's ``keep``: "auto" and paths).
    One word is a list of one, or several separated by commas. The words of a switch are neither
    and are refused by name: read by the tool's types, "off" meant "carry no data table" and
    "auto" was refused in words that named no remedy."""
    from .graph_contract import convert_to
    carry = options.get("carry")
    if isinstance(carry, str):
        if carry.strip().lower() in ("on", "off", "true", "false", "yes", "no", "none", ""):
            raise ValueError("carry is true or false (whether pure data tables are carried) or a list of \"auto\" and "
                             "paths of the repository; " + repr(carry) + " is neither")
        carry = [item.strip() for item in carry.split(",") if item.strip()]
    if isinstance(carry, list):
        options = {**options, "carry": True, "keep": carry}
    return convert_to(path, json.loads(Path(manifest_path).read_text(encoding="utf-8")), output_path, **options)


def dispatch(args):
    if args.command == "knowledge-build":
        from .knowledge_operations import build_agent_knowledge
        return build_agent_knowledge(args.path, _understanding_json(args.capabilities),
            enrichment=_understanding_json(args.enrichment) if args.enrichment else None,
            output_path=args.output), 0
    if args.command == "knowledge-export":
        from .knowledge_operations import export_agent_knowledge
        return export_agent_knowledge(_understanding_json(args.plan), args.output), 0
    if args.command == "knowledge-query":
        from .knowledge_operations import query_agent_knowledge
        return query_agent_knowledge(args.package_dir, capability_id=args.capability_id,
            query=args.query, limit=args.limit), 0
    if args.command in {"report-publish", "report-status"}:
        from .report_publication import publish_report_site, report_publication_status
        from .workflow import _output_path
        from .verification import _write_json
        output = _output_path(args.output)
        if args.command == "report-publish":
            result = publish_report_site(args.site_dir, args.repository, branch=args.branch,
                prefix=args.prefix, allow_publication=args.allow_publication)
        else:
            result = report_publication_status(_understanding_json(args.receipt))
        if output:
            _write_json(output, result)
        return result, 1 if result.get("status") == "failed" else 0
    if args.command == "bind-understanding":
        # An unbound answer is a result the run goes on from (its reason and next step say how), not a failure.
        return bind_understanding_artifacts(args.path, args.manifest, args.output, args.state_root), 0
    if args.command == "identity":
        from .operations import operation_identity
        result = operation_identity(args.expected_digest, args.catalog)
        return result, 1 if result["compatibility"] == "mismatch" else 0
    if args.command == "workflow":
        from importlib.resources import files
        return json.loads(files("nanolize").joinpath("assets/workflow.json").read_text()), 0
    if args.command == "discover-evidence":
        from .evidence_store import discover_evidence
        result = discover_evidence(args.path, store_dir=args.store_dir, scope=args.scope,
            entrypoints=args.entrypoint, manifest=read_json(args.capabilities),
            references=read_json(args.references))
        return result, 0 if result["summary"]["complete"] else 2
    if args.command == "discover-performance-claims":
        from .performance_discovery import discover_performance_claims
        result = discover_performance_claims(args.path, output=args.output)
        return result, 0  # what was cut or not read is said in the result: a list that reached a bound is no failure
    if args.command == "evidence":
        from .evidence_store import inspect_evidence
        result = inspect_evidence(args.path, args.evidence_id, store_dir=args.store_dir,
            offset=args.offset, limit=args.limit, query=args.query, capability=args.capability,
            entrypoint=args.entrypoint, check_id=args.check_id, section=args.section,
            expected_identity=read_json(args.expected_identity))
        return result, 0
    if args.command == "export-bundle":
        from .verification_bundle import export_verification_bundle
        return export_verification_bundle(args.path, args.baseline, args.output), 0
    if args.command == "verify-bundle":
        from .standalone_repair import verify_and_repair
        from .repair_cli import repair_options
        result = verify_and_repair("bundle", args.path, args.bundle, expected_sha256=args.expected_sha256,
            allow_execution=args.allow_execution, python_executable=args.python_executable,
            output=args.output, environment=read_json(args.environment), **repair_options(args))
        complete = result.get("obligation_ledger", {}).get("summary", {}).get("complete", False)
        return result, 0 if result.get("status") == "checks_passed" and size_target_allows_delivery(result) and complete else 1
    if args.command == "doctor":
        from .doctor import task_doctor
        result = task_doctor(args.path, manifest=read_json(args.capabilities),
            requirements=read_json(args.requirements), execution_backend=read_json(args.backend),
            runner_argv=read_json(args.runner), check_executor=read_json(args.check_executor))
        return result, 0 if result.get("status") == "ready_for_authorized_execution" else 1
    if args.command == "reset":
        from .run_reset import reset
        result = reset(args.path, args.working_root, yes=args.yes)
        return result, 0 if result["status"] in {"dry_run", "reset"} else 1
    if args.command == "stop":
        from .stop import stop_processes
        result = stop_processes(dry_run=args.dry_run, include_current=args.all)
        return result, 1 if any(item["action"] == "still_running" for item in result["processes"]) else 0
    if args.command == "run-watch":
        from .run_watch import watch
        try:
            result = watch(args.state_root, run_id=args.run_id, interval=args.interval, once=args.once,
                           codex_home=args.codex_home, color=False if args.no_color else None)
        except KeyboardInterrupt:
            result = {"terminal": False}
        return {"operation": "run_watch", **result}, 0
    if args.command.startswith("env-"):
        from . import test_environment
        if args.command == "env-propose":
            return test_environment.propose_test_environment(args.path), 0
        requirements = list(args.requirement) + (read_json(args.requirements_file) or [])
        result = test_environment.prepare_test_environment(args.path, args.output, requirements,
            python=args.python, allow_execution=args.allow_execution, timeout=args.timeout, mode=args.mode,
            index_url=args.index_url, extra_index_urls=args.extra_index_url, wait=args.wait,
            ecosystem=args.ecosystem, node=args.node, git_dependencies=args.git_dependencies)
        return result, 0 if result["status"] in {"ready", "running"} else 1  # running: asked not to wait for the end
    if args.command in ("codegraph-prepare", "code-index"):
        from . import codegraph_tool
        if args.command == "codegraph-prepare":
            result = codegraph_tool.prepare_codegraph(allow_execution=args.allow_execution, timeout=args.timeout,
                                                      archive=args.archive)
        else:
            result = codegraph_tool.build_code_index(args.path, args.state_root,
                                                     allow_execution=args.allow_execution, timeout=args.timeout)
        return result, 0 if result["status"] == "ready" else 1  # 1: unavailable, with the reason
    if args.command.startswith("run-"):
        from . import run_dashboard
        if args.command == "run-dashboard":
            return run_dashboard.start_run_dashboard(args.path, args.state_root, port=args.port, title=args.title,
                                                     language="zh-CN" if args.cn else "en"), 0
        if args.command == "run-progress":
            return run_dashboard.record_run_progress(args.state_root, args.run_id, args.stage, args.status,
                summary=args.summary, metrics=read_json(args.metrics),
                steps=json.loads(args.steps) if (args.steps or "").startswith("[") else read_json(args.steps),
                review_id=args.review_id), 0
        if args.command == "run-dashboard-restart":
            return run_dashboard.restart_run_dashboard(args.state_root, args.run_id, port=args.port,
                                                       language=args.language), 0
        operation = run_dashboard.run_dashboard_status if args.command == "run-dashboard-status" else run_dashboard.stop_run_dashboard
        return operation(args.state_root, args.run_id), 0
    if args.command in JOB_COMMANDS:
        from . import job_debug
        if args.command == "job-answer":
            text = args.answer if args.answer_file is None else args.answer_file.read_text(encoding="utf-8")
            return job_debug.answer(args.job_dir, args.request_id, text, expected_revision=args.expected_revision), 0
        if args.command == "control-answer":
            return job_debug.answer(args.job_dir, args.request_id, _owner_message(args.answer, "answer"),
                                    expected_revision=args.expected_revision), 0
        if args.command in {"job-authorize", "control-authorize"}:
            return job_debug.authorize(args.job_dir, read_json(args.revision), request_id=args.request_id,
                                       expected_revision=args.expected_revision,
                                       allow_execution=args.allow_execution), 0
        if args.command in {"job-diagnose", "control-diagnose"}:
            return job_debug.diagnose(args.job_dir, args.evidence_id, _owner_message(args.diagnostics, "diagnostics"),
                                      expected_revision=args.expected_revision), 0
        if args.command == "job-tools":
            from .job_tools import catalog, read_state
            state = read_state(job_debug._config(args.job_dir)) if args.job_dir else None
            return {"operation": "job_tools", "tools": catalog(state)}, 0
        if args.command == "job-state" and args.artifact:
            return job_debug.artifact(args.job_dir, args.artifact), 0
        if args.command == "job-state":
            return job_debug.describe(args.job_dir, all_operations=args.all), 0
        if args.command == "control" and args.tool is None:
            return job_debug.describe(args.job_dir), 0
        if args.command in {"job-call", "control"}:
            params = (read_json(args.arguments) if args.command == "control"
                      else json.loads(args.params) if (args.params or "").lstrip().startswith("{")
                      else read_json(args.params) if args.params else None)
            result = job_debug.call(args.job_dir, args.tool, params, allow_execution=args.allow_execution,
                                    **({"request_id": args.request_id} if args.request_id is not None else {}),
                                    **({"background": True} if args.background else {}))
            return result, 1 if result.get("outcome") == "blocked" else 0
        if args.command == "job-step":
            return {"steps": job_debug.step(args.job_dir, args.count, allow_execution=args.allow_execution)}, 0
        return job_debug.fork(args.job_dir, args.output), 0
    from . import execution_server
    if args.command == "review-submit":
        result = execution_server.submit_execution_review(
            args.state_root, args.review_id, scope_preset=args.scope, locked=args.lock, excluded=args.exclude,
            retain_percent=args.retain, allow_execution=args.allow_execution, submit_code=args.submit_code,
            **({} if args.scope_reason is None else {"scope_reason": args.scope_reason}))
        return result, 1 if result.get("status") == "failed" else 0  # a job whose worker did not start
    if args.command == "job-unstable":
        return execution_server.mark_unstable_checks(args.state_root, args.review_id, args.job_id, args.check), 0
    operation = getattr(execution_server, {
        "job-status": "execution_job_status", "job-cancel": "cancel_execution_job",
        "job-resume": "resume_execution_job", "job-cleanup": "cleanup_execution_job",
        "job-hold": "hold_execution_job",
    }[args.command])
    kwargs = {} if args.command in {"job-status", "job-hold"} else {"allow_execution": args.allow_execution}
    if args.command == "job-resume":
        kwargs.update({key: value for key, value in (("extra_seconds", args.add_seconds),
                                                     ("extra_tokens", args.add_tokens),
                                                     ("deliver", args.deliver or None),
                                                     ("checks_local", args.checks_local or None),
                                                     ("exclude_unrunnable", args.exclude_unrunnable or None),
                                                     ("adopt_runtime", args.adopt_runtime or None))
                       if value is not None})
    result = operation(args.state_root, args.review_id, args.job_id, **kwargs)
    return result, 0
