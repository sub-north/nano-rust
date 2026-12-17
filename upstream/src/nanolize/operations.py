# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public operation effects and the identity of the actual advertised contracts.

Effects describe behavior; they grant no permission and provide no sandbox.
Schemas come from the registered MCP tools so a stale process cannot claim the
identity of a newer client merely because their package versions match.
"""

from __future__ import annotations

from . import __version__
from . import records

CONTRACT_REVISION = 13


def _policy(effects, *, read=False, destructive=False, idempotent=False, world=False,
            target_content=True):
    return {
        "revision": 1,
        "effects": effects.split(),
        "target_content": "untrusted" if target_content else "none",
        "annotations": {"readOnlyHint": read, "destructiveHint": destructive,
                        "idempotentHint": idempotent, "openWorldHint": world},
    }


_READ = dict(read=True, idempotent=True)
_EXEC = dict(destructive=True, world=True)
OPERATIONS = {
    "inspect_repository": _policy("read_target", **_READ),
    # With output it writes the whole discovery to one new file, outside the repository or under its .nanolize.
    "discover_capabilities": _policy("read_target write_evidence"),
    # It reads the index in the state directory's store and writes the binding report beside it.
    "bind_understanding": _policy("read_target read_evidence read_state write_evidence write_state"),
    "build_agent_knowledge": _policy("read_target read_evidence write_evidence"),
    "export_agent_knowledge": _policy("read_evidence write_evidence"),
    "query_agent_knowledge": _policy("read_evidence", **_READ),
    # write_target_tests: it writes the recovered test files beside the original ones (recovered_tests).
    "propose_contract": _policy("read_target read_evidence write_evidence write_target_tests"),
    # It makes a branch and a worktree of the target repository in the state directory, and commits the
    # named files on that branch alone; the checkout it is given is read and never written.
    "open_input_branch": _policy("read_target write_state create_worktree create_branch commit_input_branch"),
    # It removes a worktree that open_input_branch made, with what is uncommitted in it only when told
    # (force), and deletes that worktree's own branch only when told (delete_branch): hence destructive.
    "close_input_branch": _policy("read_target read_state write_state remove_input_worktree "
                                  "optional_delete_input_branch", destructive=True),
    "plan_capabilities": _policy("read_target read_evidence write_evidence"),
    "capture_baseline": _policy("read_target write_evidence execute_checks", **_EXEC),
    "verify_repository": _policy("read_target write_evidence execute_checks default_repair create_worktree invoke_runner", **_EXEC),
    # Its trial mode (check_trial): a record in the review's state, a batch on a compute node where the job's
    # checks will run there, and the owner's installation checks in an environment of their own.
    # spawn_process: the trial runs in a detached worker that outlives the call (check_trial._launch).
    "capture_capability_baseline": _policy("read_target read_evidence write_evidence execute_checks write_state "
                                           "probe_backend optional_create_environment spawn_process", **_EXEC),
    "design_leaf_tests": _policy("read_target read_evidence write_state execute_checks invoke_runner create_branch", **_EXEC),
    "verify_capability_scope": _policy("read_target write_evidence execute_checks default_repair create_worktree invoke_runner", **_EXEC),
    "audit_check_scope": _policy("read_target read_evidence", **_READ),
    "check_installation": _policy("read_target write_evidence execute_checks create_environment", **_EXEC),
    "create_run_report": _policy("read_target read_evidence write_evidence default_repair create_worktree invoke_runner execute_checks optional_create_environment", **_EXEC),
    "publish_report_site": _policy("read_evidence create_public_repository publish_report", world=True),
    "report_publication_status": _policy("read_remote", read=True, idempotent=True, world=True),
    "share_capability_preview": _policy("read_evidence publish_preview spawn_process", world=True),
    "capability_preview_status": _policy("read_state", **_READ),
    "stop_capability_preview": _policy("stop_owned_process write_state", idempotent=True, world=True),
    "start_execution_review": _policy("read_target write_state create_worktree spawn_process execute_checks default_public_submit release_owned_resources optional_create_environment invoke_runner optional_push optional_publish_report", **_EXEC),
    "submit_execution_review": _policy("read_target read_state write_state create_worktree spawn_process execute_checks release_owned_resources optional_create_environment invoke_runner optional_push optional_publish_report", **_EXEC),
    "execution_review_status": _policy("read_state", **_READ),
    "stop_execution_review": _policy("stop_owned_process write_state", idempotent=True),
    "propose_test_environment": _policy("read_target", **_READ),
    # spawn_process: the installation runs in a detached worker that outlives the call (test_environment._launch).
    # stop_owned_process: any call, mode "status" too, stops the installer of a preparation whose worker is gone
    # before it records the failure (test_environment._current).
    "prepare_test_environment": _policy("read_target write_state create_environment install_packages spawn_process "
                                        "stop_owned_process", world=True),
    # No target is read: the bundle is nanolize's own, under the account's cache directory.
    "prepare_codegraph": _policy("write_state install_packages",
                                 idempotent=True, world=True, target_content=False),
    # Reads the target at its commit and runs the pinned indexer on a copy of it; installs the bundle
    # first where it is not there, which may use the network.
    "build_code_index": _policy("read_target write_evidence run_indexer optional_install_packages",
                                idempotent=True, world=True),
    "start_run_dashboard": _policy("read_target write_state spawn_process"),
    "record_run_progress": _policy("read_state write_state"),
    "run_dashboard_status": _policy("read_state write_state probe_backend request_cancel_owned_job", idempotent=True, world=True),
    "stop_run_dashboard": _policy("stop_owned_process write_state", idempotent=True),
    "stop_nanolize_processes": _policy("read_processes stop_owned_process cancel_owned_job write_codex_config",
                                       destructive=True, idempotent=True, target_content=False),
    "discover_evidence": _policy("read_target read_evidence write_evidence"),
    "inspect_evidence": _policy("read_target read_evidence", **_READ),
    # Candidates for a project's performance claims: the tracked files are read as data. With an output file the
    # whole list is written there, as a plan is; without one nothing is written.
    "discover_performance_claims": _policy("read_target write_evidence"),
    "export_verification_bundle": _policy("read_target read_evidence write_evidence"),
    "verify_verification_bundle": _policy("read_target read_evidence write_evidence execute_checks default_repair create_worktree invoke_runner", **_EXEC),
    "operation_identity": _policy("read_contract", **_READ, target_content=False),
    "task_doctor": _policy("read_target read_evidence read_environment probe_backend", read=True, idempotent=True, world=True),
    "try_runners": _policy("invoke_runner", **_EXEC, target_content=False),
    "execution_job_status": _policy("read_state write_state probe_backend request_cancel_owned_job", idempotent=True, world=True),
    "cancel_execution_job": _policy("read_state write_state stop_owned_process cancel_owned_job", **_EXEC, idempotent=True),
    "resume_execution_job": _policy("read_target read_evidence write_state spawn_process execute_checks release_owned_resources optional_create_environment invoke_runner optional_push optional_publish_report", **_EXEC),
    "cleanup_execution_job": _policy("read_state write_state release_owned_resources", **_EXEC, idempotent=True),
    "hold_execution_job": _policy("read_state write_state", idempotent=True),
    "job_state": _policy("read_state", **_READ),
    "job_operation": _policy("read_target read_evidence write_state create_worktree create_branch execute_checks "
                             "invoke_runner optional_create_environment", **_EXEC),
}


def tool_annotations(name):
    from mcp.types import ToolAnnotations

    return ToolAnnotations(**OPERATIONS[name]["annotations"])


def operation_catalog():
    # Lazy import: registry annotations are needed while this server is built.
    from .mcp_server import server

    tools = server._tool_manager.list_tools()
    actual = {tool.name for tool in tools}
    if actual != set(OPERATIONS):
        raise RuntimeError("Operation catalog differs from the independent effects registry: "
                           f"missing={sorted(set(OPERATIONS) - actual)}, unknown={sorted(actual - set(OPERATIONS))}")
    return [
        {"name": tool.name, "input_schema": tool.parameters,
         "output_schema": tool.fn_metadata.output_schema,
         "description": tool.description,
         "policy": OPERATIONS[tool.name],
         "annotations": tool.annotations.model_dump(by_alias=True, exclude_none=True)}
        for tool in sorted(tools, key=lambda item: item.name)
    ]


def _catalog_digest(catalog):
    return records.digest({"schema_version": 1, "contract_revision": CONTRACT_REVISION,
                           "package_version": __version__, "operations": catalog})


def operation_contract_digest():
    return _catalog_digest(operation_catalog())


def operation_identity(expected_digest=None, include_catalog=False):
    catalog = operation_catalog()
    digest = _catalog_digest(catalog)
    if expected_digest is not None and (
        not isinstance(expected_digest, str) or len(expected_digest) != 64
        or any(char not in "0123456789abcdef" for char in expected_digest)
    ):
        raise ValueError("Expected operation digest must be a lowercase SHA-256")
    result = {
        "schema_version": 1, "operation": "identity", "version": __version__,
        "operation_contract_digest": digest, "operation_count": len(catalog),
        "compatibility": "unknown" if expected_digest is None else
                         "aligned" if expected_digest == digest else "mismatch",
        "limits": ["Effect annotations do not authorize commands or isolate execution."],
    }
    if include_catalog:
        result["catalog"] = catalog
    return result


class OperationContractMismatch(ValueError):
    code = "operation_contract_mismatch"


def require_operation_contract(received, expected=None):
    expected = expected or operation_contract_digest()
    if not isinstance(received, str) or received != expected:
        raise OperationContractMismatch(
            "This page or client uses a different operation contract. Reload the review "
            "from the running service before submitting; the selection was not executed."
        )
