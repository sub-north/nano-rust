# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate shared workflow instructions; --check fails on stale copies."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- NANOLIZE_WORKFLOW:start -->", "<!-- NANOLIZE_WORKFLOW:end -->"


def block(stages, language):
    header = "| Stage | Tools | Completion condition |" if language == "en" else "| 阶段 | 工具 | 完成条件 |"
    rows = [START, header, "| --- | --- | --- |"]
    for item in stages:
        condition = item["condition" if language == "en" else "condition_zh"]
        rows.append(f"| {item[language]} | " + ", ".join(f"`{name}`" for name in item["tools"]) + f" | {condition} |")
    return "\n".join([*rows, END])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stages = json.loads((ROOT / "src/nanolize/assets/workflow.json").read_text())["stages"]
    stale = []
    for name, language in [("docs/manual.md", "en"), ("docs/manual.zh-CN.md", "zh"),
                           ("skills/simplify-code/SKILL.md", "en")]:
        path = ROOT / name
        text = path.read_text()
        if text.count(START) != 1 or text.count(END) != 1:
            raise ValueError(f"Expected exactly one workflow block in {name}")
        before, rest = text.split(START)
        _, after = rest.split(END)
        updated = before + block(stages, language) + after
        if updated != text:
            stale.append(name)
            if not args.check:
                path.write_text(updated)
    if args.check and stale:
        raise SystemExit("Stale workflow documentation: " + ", ".join(stale))


if __name__ == "__main__":
    main()
