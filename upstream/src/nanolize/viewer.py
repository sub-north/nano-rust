# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render a local capability planner without executing or embedding project source."""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
from importlib.resources import files
from pathlib import Path
from urllib.parse import unquote, urlsplit


def _execution_config(value):
    """Accept public routing and contract identity, never credentials or argv."""
    if value is None:
        return None
    if (not isinstance(value, dict) or not isinstance(value.get("mode"), str)
            or value["mode"] not in {"api", "portal"}):
        raise ValueError("Execution mode must be api or portal")
    key = "submit_url" if value["mode"] == "api" else "portal_url"
    if not {"mode", key} <= set(value) or set(value) - {"mode", key, "operation_contract_digest", "review_id"}:
        raise ValueError("Execution configuration accepts only routing and contract identity")
    if "review_id" in value and not (isinstance(value["review_id"], str) and re.fullmatch(r"[a-f0-9]{32}", value["review_id"])):
        raise ValueError("Invalid execution review id")
    if "operation_contract_digest" in value and (
        not isinstance(value["operation_contract_digest"], str)
        or not re.fullmatch(r"[a-f0-9]{64}", value["operation_contract_digest"])
    ):
        raise ValueError("Invalid execution operation contract digest")
    address = value[key]
    if (not isinstance(address, str) or not address or len(address) > 2048
            or any(ord(char) <= 32 or ord(char) == 127 for char in address) or "\\" in address):
        raise ValueError("Execution routing URL is invalid")
    try:
        parsed = urlsplit(address)
        parsed.port  # Reject malformed port specifications.
    except ValueError as error:
        raise ValueError("Execution routing URL is invalid") from error
    decoded = unquote(parsed.path)
    if (parsed.query or parsed.fragment or parsed.username or parsed.password
            or "\\" in decoded or any(ord(char) < 32 or ord(char) == 127 for char in decoded)
            or any(part in {".", ".."} for part in decoded.split("/"))):
        raise ValueError("Execution routing URLs cannot contain credentials, query, or fragment")
    if value["mode"] == "api":
        if (not address.startswith("/") or address.startswith("//") or decoded.startswith("//")
                or parsed.scheme or parsed.netloc):
            raise ValueError("Execution API must use a same-origin root-relative URL")
    elif parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Execution portals must use an HTTPS URL")
    return dict(value)


def _script_json(value: object) -> str:
    """Keep repository-controlled text inside an inert JSON script element."""
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _human_payload(value):
    """Exclude private agent knowledge even from offline and nested report views.

    Preserve the original manifest digest: browser decisions bind to the full
    backend manifest, not to this intentionally incomplete presentation copy.
    """
    if isinstance(value, dict):
        # task_effort: what a job of an older version left in its verification, private task prompts included; not read, not shown.
        return {key: _human_payload(item) for key, item in value.items() if key not in {"knowledge", "task_effort"}}
    if isinstance(value, list):
        return [_human_payload(item) for item in value]
    return value


def render_page(title, payload, *, report=False, style="", template=lambda document: document) -> str:
    """viewer.html with the packaged styles and scripts and ``payload`` as inert JSON.

    ``template`` adjusts the page markup before the placeholders are filled; ``style`` is appended.
    """
    assets = files("nanolize").joinpath("assets")

    def read(*names):
        return "\n".join(assets.joinpath(name).read_text(encoding="utf-8") for name in names)
    report_style, report_script = (["report.css"], ["report.js"]) if report else ([], [])
    replacements = {
        "__NANOLIZE_TITLE__": html.escape(str(title)),
        "__NANOLIZE_STYLE__": read("theme-assets.css", "theme.css", "viewer.css", *report_style, "planner-theme.css") + style,
        "__NANOLIZE_DATA__": _script_json(payload),
        "__NANOLIZE_PLANNER__": read("planner.js"),
        "__NANOLIZE_TREE__": read("tree-layout.js", "function-tree.js", "progressive-graph.js", "semantic-zoom.js",
                                  "understanding-graph.js"),
        "__NANOLIZE_APP__": read("wordmark.js", "execution.js", "viewer.js", *report_script),
    }
    # Substitute placeholders in one pass: a hostile label cannot create a new
    # placeholder that is subsequently interpreted as markup or script.
    return re.sub("|".join(map(re.escape, replacements)), lambda match: replacements[match.group()],
                  template(read("viewer.html")))


def write_capability_view(
    plan: dict, output_path: str | Path, verification: dict | None = None,
    execution: dict | None = None, report: dict | None = None,
) -> str:
    """Write a self-contained HTML preview, refusing to replace any existing path.

    Without execution routing, the viewer only exports decisions. A configured
    service must independently authorize and recompute submitted decisions.
    """
    if not isinstance(plan, dict) or plan.get("operation") != "capability_plan":
        raise ValueError("Expected a capability_plan result")
    if plan.get("schema_version") != 1:
        raise ValueError("Unsupported capability plan schema_version")
    execution = _execution_config(execution)
    payload = {"plan": plan, "verification": verification}
    if report is not None:
        if (not isinstance(report, dict) or report.get("schema_version") != 1
                or report.get("operation") != "nanolize_report"):
            raise ValueError("Expected a schema-1 nanolize_report")
        if execution is not None:
            raise ValueError("A completed report cannot expose execution controls")
        payload["report"] = report
    if execution is not None:
        payload["execution"] = execution
    destination = Path(output_path).expanduser().absolute()
    if destination.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Capability views must use a .html or .htm output path")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing path: {destination}")

    document = render_page(plan.get("name", "Capability plan"), _human_payload(payload), report=report is not None)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, prefix=".nanolize-view-", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(document)
            handle.flush()
            os.fsync(handle.fileno())
        # Hard-linking publishes the complete file atomically and fails if any
        # file or symlink appeared at the destination since the initial check.
        os.link(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return str(destination)
