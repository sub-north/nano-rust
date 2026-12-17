"""Recreate the pinned evidence privacy pattern from the Python runtime's character classes.

Original matching rule: NVIDIA Nanolize, upstream/src/nanolize/knowledge.py.
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-License-Identifier: Apache-2.0
"""
import json
import sys
import unicodedata


def regex_ranges(predicate):
    ranges = []
    for raw in range(0x110000):
        if predicate(chr(raw)):
            if ranges and ranges[-1][1] + 1 == raw:
                ranges[-1][1] = raw
            else:
                ranges.append([raw, raw])

    def escape(raw):
        return rf"\x{{{raw:X}}}"

    return "".join(escape(a) if a == b else escape(a) + "-" + escape(b) for a, b in ranges)


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 12) or unicodedata.unidata_version != "15.0.0":
        sys.exit("Reference rules require Python 3.12 and Unicode 15.0.0")
    # The adjacent path character is ASCII but can also start with a dot or dash.
    # Python re's Unicode word class is alphanumeric plus underscore.
    word = regex_ranges(lambda c: c == "_" or c.isalnum())
    space = regex_ranges(str.isspace)
    path_start = rf"(?:(?<![{word}])(?=[A-Za-z0-9_])|(?<=[{word}])(?=[.-]))"
    pattern = (
        rf"(?:{path_start}[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+"
        rf"\.(?:py|cpp|cu|h|c|js|ts|rs|go)(?![{word}])|"
        rf"(?<![{word}])(?:file|symbol|function|class):[^{space}]+"
    )
    print(json.dumps({
        "upstream_commit": "749b983b059d8ccc957b9e717709bb68a011b1b7",
        "generator": "Python 3.12 Unicode 15.0.0",
        "evidence_description": pattern,
    }, ensure_ascii=False, separators=(",", ":"), sort_keys=True))
