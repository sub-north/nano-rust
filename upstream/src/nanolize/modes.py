# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared, command-free selection contract for CLI and browser submissions."""

MODES = ("rewrite",)
CURRENT_SELECTION_VERSION = 3
SELECTION_FIELDS = {"schema_version", "manifest_sha256", "retain_percent", "locked", "excluded"}
# What a selection may say beside them. ``carried``: the capabilities their owner keeps as the original's code
# (capabilities.owner_keeps), ticked on the review's page; a selection without the field keeps none.
OPTIONAL_FIELDS = {"carried"}
MAX_CARRIED_NAMES = 500  # capabilities a selection names so (a manifest holds no more: capabilities.MAX_CAPABILITIES)
MAX_NAMED, MAX_NAME = 10, 80  # the fields a refusal names of each kind, and the characters of each name


def normalize_mode(value):
    if value not in MODES:
        raise ValueError("Mode must be rewrite; review the graph again without prune mode")
    return value


def validate_selection(value, *, current=True):
    """Validate command-free choices; a schema-3 selection always selects graph rewriting.

    Source identity and numeric budget are independently checked by the planner.
    Unknown fields never become execution configuration. Every caller requires
    the current schema; ``current`` is kept for their keyword.
    """
    if not isinstance(value, dict):
        raise ValueError("Selection must be an object")
    version = value.get("schema_version")
    if type(version) is not int or version != CURRENT_SELECTION_VERSION:
        raise ValueError("Legacy selections require a fresh review; refresh the graph and export a schema-3 selection before starting graph rewriting.")
    unknown = sorted(str(name) for name in set(value) - SELECTION_FIELDS - OPTIONAL_FIELDS)
    missing = sorted(SELECTION_FIELDS - set(value))
    if unknown or missing:
        # Which fields: a file a person hands to the command line is then corrected in one try.
        raise ValueError("Invalid selection fields for schema_version: " + "; ".join(
            kind + " " + ", ".join(name[:MAX_NAME] for name in names[:MAX_NAMED])
            for kind, names in (("unknown", unknown), ("missing", missing)) if names))
    if not isinstance(value["locked"], list) or not isinstance(value["excluded"], list):
        raise ValueError("Selection locked/excluded must be lists")
    carried_names(value)
    return "rewrite"


def carried_names(selection):
    """The capabilities ``selection`` keeps as the original's code (its ``carried``), sorted; none for a
    selection without the field. A list of distinct capability ids, MAX_CARRIED_NAMES at most."""
    named = selection.get("carried", [])
    if (not isinstance(named, list) or len(named) > MAX_CARRIED_NAMES or len(set(map(str, named))) != len(named)
            or not all(isinstance(name, str) and name for name in named)):
        raise ValueError("Selection carried must be a list of distinct capability ids")
    return sorted(named)
