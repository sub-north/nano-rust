# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared planning fixture: a frozen token measurement for an in-memory inventory."""
from nanolize.code_size import TOKENIZER


def token_measurement(inventory, configuration_tokens=0):
    """A complete measurement in which every source file costs one token per line."""
    files = {name: {"category": "source", "tokens": entry["lines"], "lines": entry["lines"],
                    "bytes": entry["lines"], "sha256": entry.get("sha256", "0" * 64)}
             for name, entry in inventory.items()}
    if configuration_tokens:
        files["settings.json"] = {"category": "configuration", "tokens": configuration_tokens,
                                  "lines": 1, "bytes": 1, "sha256": "0" * 64}
    source = sum(item["tokens"] for item in files.values() if item["category"] == "source")
    return {"schema_version": 1, "metric": "tokens", "tokenizer": dict(TOKENIZER), "inventory": files,
            "excluded_files": {}, "source_tokens": source, "configuration_tokens": configuration_tokens,
            "total_tokens": source + configuration_tokens, "complete": True, "warnings": [],
            "incomplete_counts_are_observed_subtotals": True}
