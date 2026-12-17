# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only readiness for an explicitly described task, without setup or jobs."""
from __future__ import annotations

import importlib.metadata
from pathlib import Path
import shutil
import sys

from .capabilities import held_findings, plan_capabilities, unused_lines
from .execution_backends import execution_backend as make_backend
from .repository import blocking, collect_snapshot, stops_every_reader, without_fingerprint
from .verification import is_argv


def task_doctor(path, manifest=None, requirements=None, execution_backend=None, runner_argv=None,
                check_executor=None):
    """Inspect declared requirements; never import target code, install or submit work.

    requirements supports cpus, gpus, nodes, files and executables. File/executable
    requirements are explicit owner data; no commands are inferred from a README.
    The result establishes static readiness only, not queue access or model login.

    One thing is asked of the machine: whether a job this process starts would reach the
    scheduler its checks go to (item ``check_scheduler``, check_executor.reach: the client's
    commands found or not, its configuration variables present or not, one question that only
    lists partitions). ``check_executor`` is the setting the review will be started with, where the
    host has one: the question is asked with exactly the environment that setting gives a
    worker's scheduler commands (its ``client_environment`` names what the client needs beside
    its configuration variables), and the item's ``detail.missing`` names those of them that this
    server's environment has not. The process is the server a host started, with the environment that host
    gave it, which need not be the session shell's: where the shell reaches the scheduler and
    this does not, the job's checks run on this machine and ``pair="on"`` is refused, and the
    host learns it here, before it starts a review. (A machine on which no scheduler is installed
    is another matter: there ``pair="on"`` makes its two jobs on that machine.) The question is
    listed in ``executed_commands``.

    An item's ``status`` is ``ready``, ``blocked`` or ``incomplete``, and the result's is
    ``blocked`` when an item is, else ``incomplete`` when an item is, else
    ``ready_for_authorized_execution``. ``check_scheduler`` has one more, ``unavailable``, for a
    scheduler that is installed and not reached, and that one counts for nothing in the result's
    status (nor in the exit status of ``nanolize doctor``): a job on such a machine runs all the
    same, as it does where no scheduler is installed. What the item found, why, and what to do
    about it are in its ``detail`` and ``action``.
    """
    root = Path(path).expanduser().resolve(strict=True)
    req = {} if requirements is None else requirements
    if not isinstance(req, dict) or set(req) - {"cpus", "gpus", "nodes", "files", "executables"}:
        raise ValueError("Unsupported task requirements")
    for field in ("cpus", "gpus", "nodes"):
        if field in req and (type(req[field]) is not int or req[field] < (0 if field == "gpus" else 1)):
            raise ValueError("Invalid task resource: " + field)
    for field in ("files", "executables"):
        if field in req and req[field] != [] and not is_argv(req[field]):
            raise ValueError(field + " must be a list of nonempty strings")
    snapshot = collect_snapshot(root)
    backend = make_backend(execution_backend)
    probe = backend.probe(req)
    from . import rewrite, verification
    declared = verification.declared_ecosystems(snapshot["files"])

    def kept(finding):
        """Whether the verifier keeps a file of the finding's name in every candidate, asked as integration asks
        it (rewrite.integrate: verification.verifier_file, and what rewrite.verifier_part calls whole): a
        dedicated pytest file, an ignore file, the runner and lock files of an ecosystem the tree declares. A
        job's candidate holds such a path as the original has it, a link that leads nowhere included."""
        try:
            return (verification.verifier_file(finding["path"], declared)
                    or rewrite.verifier_part(root, finding["path"])[0] == "whole")
        except OSError:  # a shared runner file is read for its settings, and this one leads nowhere
            return False

    def stuck(findings):
        """What a blocked item says of links that lead nowhere, have no fingerprint (repository.without_fingerprint)
        and lie at a name the verifier keeps (kept): every candidate of a job holds such a link, no candidate's
        finding is taken for it, and so none of them can be compared."""
        names = [finding["path"] for finding in findings]
        return ["A job's candidates hold " + ", ".join(names[:5])
                + ("" if len(names) <= 5 else " and %d more" % (len(names) - 5))
                + " as the original does (the verifier keeps a file of that name in every candidate), and no "
                  "fingerprint is taken of a link whose text is absolute, leads out of the repository or passes "
                  "another link: such a candidate cannot be compared. Remove the link from the original, or give it "
                  "a relative text that stays inside the repository and passes no other link"] if names else []

    def by_hand(findings):
        """What a ready item adds of links that lead nowhere and have no fingerprint (repository.without_fingerprint):
        no candidate's finding is taken for such a one, so a tree that still holds the link is incomplete for it.
        That is a candidate made or kept by hand: a job's candidates hold the selection's and the verifier's files
        alone (rewrite.integrate), so a link their selection does not use is in none of them, and a review of
        that selection is right to start. The exception is a link at a name the verifier keeps, which every
        candidate holds: the item is blocked for it (stuck)."""
        names = [finding["path"] for finding in findings]
        return (" A candidate that still holds " + ", ".join(names[:5])
                + ("" if len(names) <= 5 else " and %d more" % (len(names) - 5))
                + (" as it is" if len(names) == 1 else " as they are")
                + " cannot be compared by hand (no fingerprint is taken of a link whose text is absolute, "
                  "leads out of the repository or passes another link); a job's candidates hold no link their "
                  "selection does not use, except one at a name the verifier keeps in every candidate, for which "
                  "this item is blocked.") if names else ""

    # Without a manifest no selection is known: the inventory is blocked for what stops every reader, as a
    # review is refused for it when it starts (execution: stops_every_reader), and for a link without a
    # fingerprint that every candidate of a job holds (stuck). Any other file that stops only a selection
    # whose run uses it is named and blocks nothing here: Submit is allowed where no selection uses it.
    loose = [finding for finding in without_fingerprint(snapshot) if not kept(finding)]
    stopped = [*(item["message"] for item in stops_every_reader(snapshot)[:5]),
               *stuck(finding for finding in without_fingerprint(snapshot) if kept(finding))]
    left = [finding["path"] for finding in blocking(snapshot) if isinstance(finding.get("path"), str)]
    items = [{"id": "source_inventory", "status": "blocked" if stopped else "ready",
              "detail": "Static source inventory is complete." if snapshot["complete"] else (
                  "Review inventory warnings before freezing: " + "; ".join(stopped))
              if stopped else "Static source inventory is complete but for what stops only a selection whose run "
                              "uses the file (a Python file that does not parse, a link that leads nowhere): "
                              + ", ".join(left[:5]) + ("" if len(left) <= 5 else " and %d more" % (len(left) - 5))
                              + ". With a manifest it is judged for the selection a review opens with."
                              + by_hand(loose)}]
    items.append({"id": "executor", "status": "ready" if probe["available"] and probe["supported"] else "blocked",
                  "detail": probe, "action": "Configure the backend and task resources explicitly; no job was submitted."})
    if runner_argv is not None and not is_argv(runner_argv):
        raise ValueError("runner_argv must be a fixed nonempty argv list")
    if runner_argv is not None:
        from .runners import require_safe_start
        require_safe_start(runner_argv)
    from . import check_executor as executors, execution
    settings = executors.normalize(check_executor)
    names = executors.client_names(settings)
    reach = executors.reach(execution._worker_environment(settings=settings), names=names)  # as a job's worker would ask
    # "unavailable" is this item's alone, and no reason against the readiness of the machine (see the docstring).
    items.append({"id": "check_scheduler", "status": "unavailable" if reach["reachable"] is False else "ready",
                  "detail": reach,
                  "action": "A job's checks go to a compute node only where the job reaches the scheduler; where it "
                            "does not, they run on this machine, and pair on is refused where a scheduler is installed "
                            "(without one, the two jobs of pair on run on this machine). When a shell reaches the "
                            "scheduler and this process does not, this server was started without what the "
                            "scheduler's client finds its controller by (" + ", ".join(executors.CLIENT_ENVIRONMENT)
                            + "): give them to the environment the agent and its nanolize server are started in. "
                            + ("The setting's client_environment names " + ", ".join(reach["missing"]) + " for the "
                               "scheduler's commands and this server's environment has no such variable: no "
                               "command of a job would be given it. Start the server where it is set. "
                               if reach["missing"] else "")
                            + "A client that needs more of the shell's environment to run at all (a library "
                              "path) is given it by check_executor client_environment, a list of variable names. "
                              "Nothing was submitted."})
    executable = (runner_argv if runner_argv is not None else ["codex"])[0]
    located = shutil.which(executable)
    items.append({"id": "agent_runner", "status": "ready" if located else "blocked",
                  "detail": {"executable": executable, "found": bool(located)},
                  "action": "Install/configure the selected runner and authorize its use; login was not probed."})
    for filename in req.get("files", []):
        candidate = Path(filename)
        if not candidate.is_absolute():
            candidate = root / candidate
        items.append({"id": "file:" + filename, "status": "ready" if candidate.is_file() else "blocked",
                      "action": "Provide this explicitly required input or narrow the task scope."})
    for name in req.get("executables", []):
        items.append({"id": "executable:" + name, "status": "ready" if shutil.which(name) else "blocked",
                      "action": "Provide the required executable in the task environment."})
    capabilities = []
    if manifest is not None:
        plan = plan_capabilities(root, manifest, retain_percent=100)
        if not snapshot["complete"]:
            # With a manifest the inventory is judged for the selection a review of it opens with: by what
            # stops every reader, and by the files that selection's run uses (capabilities.held_findings).
            # A link of which no fingerprint is taken and which the selection does not use is no reason against
            # the selection. Where the verifier keeps a file of its name, every candidate of a job holds it and
            # cannot be compared: the item is blocked for it (stuck). Any other such link is in no candidate of a
            # job: the item is ready, and says what the link means for a candidate by hand (by_hand).
            held, unused = held_findings(plan), unused_lines(plan)
            bare = [finding for finding in without_fingerprint(
                {"findings": plan.get("findings") or [], "complete": not plan.get("findings")}) if finding not in held]
            stopped = [*(item["message"] for item in held[:5]), *stuck(finding for finding in bare if kept(finding))]
            items[0] = {"id": "source_inventory", "status": "blocked" if stopped else "ready",
                        "detail": ("Review inventory warnings before freezing: " + "; ".join(stopped)) if stopped else
                                  "Static source inventory is complete for the default selection. " + " ".join(unused)
                                  + by_hand(finding for finding in bare if not kept(finding))}
        capabilities = [{"id": cap["id"], "required": cap["required"],
                         "depends_on": cap["depends_on"]} for cap in plan["capabilities"]]
        # The behavior checks: a count check (capabilities.count_checks) is no check of a capability.
        declared = [check for check in plan["manifest"]["checks"] if check.get("count") is not True]
        checked = {cap for check in declared for cap in check["capabilities"]}
        items.append({"id": "declared_checks", "status": "ready" if checked else "incomplete",
                      "detail": {"checks": len(declared),
                                 "capabilities_without_direct_check": [c["id"] for c in capabilities
                                                                        if c["id"] not in checked]},
                      "action": "Audit check scope and freeze the original before editing; coverage is not established here."})
    try:
        version = importlib.metadata.version("nanolize")
    except importlib.metadata.PackageNotFoundError:
        version = "not_installed"
    blocked = any(item["status"] == "blocked" for item in items)
    incomplete = any(item["status"] == "incomplete" for item in items)
    return {"schema_version": 1, "operation": "task_doctor", "status": "blocked" if blocked else "incomplete" if incomplete else "ready_for_authorized_execution",
            "root": str(root), "git_head": snapshot["git_head"], "requirements": req,
            "items": items, "capabilities": capabilities,
            "runtime": {"nanolize_distribution": version, "nanolize_python": sys.executable},
            "executed_commands": [["sinfo", "--noheader", "--format=%P %a %l"]] if reach["query"] else [], "limitations": [
                "No target code was imported or executed; no package was installed and no compute job was submitted.",
                "Static readiness does not verify agent login, scheduler permissions, GPU availability on a future node or behavior.",
                "Missing shared or core requirements can block the dependency closure or the whole baseline; independent checks may still be usable.",
                "The nanolize interpreter is not a claim about the target check interpreter or its installed packages."]}
