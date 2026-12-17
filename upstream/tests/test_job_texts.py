# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A job assesses no task effort, and no text that describes a job says it does.

The assessment left the job flow: what a task costs an agent is measured by a standalone
command-line tool (docs/task-effort.md, and the README section on it). So the skills, the plugin
manifest, the READMEs, the documents of a job and every catalog entry that a job's roles or the
host agent read name nothing that went with it: its option and flags, its settings and fields, its
seven job tools, its two stages. The run page has six stages, which the texts number 01 to 06.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from nanolize import execution, job_tools, leaf_test_design, prompts
from nanolize import run_dashboard
from nanolize.strategies import controller

ROOT = Path(__file__).resolve().parents[1]
# What a job had for the assessment, by the names a reader would meet: the skill's option, the flags of review, the
# setting with its selection field, gap and publication status, the controller policy's switch, the seven tools.
GONE = ("tasks=on", "tasks=off", "--task-effort", "--no-task-effort", "--task-check-python", "task_effort",
        "task_trials", "prepare_tasks", "compare_task_effort", "design_tasks", "save_task_suite", "run_task_trial",
        "grade_task_trial", "compare_task_trials")
# The run page's two stages that went, and what named the count of eight.
STAGES_GONE = ("Freeze tasks", "Measure effort", "eight-stage", "eight stages", "03–08", "八个阶段")
DOCUMENTS = ("docs/manual.md", "docs/manual.zh-CN.md", ".codex-plugin/plugin.json", "docs/job-tools.md", "docs/graph-rewrite.md",
             "docs/reliable-workflows.md", "docs/structure-index.md", "docs/post-nanolize-reports.md")
# The entries of the measurement's own roles, which the standalone tool calls: they are about tasks.
MEASUREMENT = ("examiner.", "solver.", "judge.", "shared.")


def texts():
    skills = sorted(path for path in (ROOT / "skills").rglob("*") if path.suffix in {".md", ".yaml"})
    return {str(path.relative_to(ROOT)): path.read_text(encoding="utf-8")
            for path in [*(ROOT / name for name in DOCUMENTS), *skills]}


class JobTextTests(unittest.TestCase):
    def test_no_document_of_a_job_names_what_the_assessment_had(self):
        found = [(name, word) for name, text in texts().items() for word in (*GONE, *STAGES_GONE) if word in text]
        self.assertEqual(found, [])

    def test_no_catalog_entry_of_a_job_names_the_assessment(self):
        entries = {name: entry for name, entry in prompts.catalog()["prompts"].items() if not name.startswith(MEASUREMENT)}
        self.assertIn("controller.guide", entries)
        said = ("task assessment", "task effort", "task benchmark", "task trial", "task measurement", "task-cost",
                "task agent", "hidden task", "eight stages")
        found = [(name, word) for name, entry in entries.items() for word in (*GONE, *said)
                 if word in "\n".join([entry["title"], *entry["text"]]).lower()]
        self.assertEqual(found, [])
        # The two entries that were an author's feedback on a task result are gone; the one of an optimization call
        # stays, and speaks of no task.
        self.assertFalse([name for name in entries if name.startswith("author.feedback.task_effort")])
        optimization = entries["author.feedback.task_optimization"]
        self.assertNotIn("task", (optimization["title"] + " " + " ".join(optimization["text"])).lower())

    def test_the_guide_names_the_stages_a_job_has(self):
        # The tools' stage tags, which the context's stage and a delegation's until take: the guide lists them twice.
        self.assertEqual(controller.STAGES, ("freeze", "rewrite", "verify", "deliver"))
        self.assertEqual({spec.stage for spec in job_tools.tools()}, set(controller.STAGES))
        guide = prompts.text("controller.guide")
        self.assertIn("A job runs nanolize's six stages: discover and select scope, both done before this job, then "
                      "freeze (", guide)
        self.assertIn("its tool's stage, freeze, rewrite, verify or deliver;", guide)
        self.assertIn("in the order freeze, rewrite, verify, deliver;", guide)

    def test_the_readmes_and_the_skills_number_the_six_stages_of_the_run_page(self):
        titles = [stage["title"] for stage in run_dashboard.STAGES]
        self.assertEqual(titles, ["Discover", "Select scope", "Freeze contract", "Rewrite", "Verify & repair", "Deliver"])
        found = texts()
        self.assertIn("the six stages — " + ", ".join(titles[:-2]) + ", " + titles[-2] + " and " + titles[-1] + " —",
                      found["docs/manual.md"])
        self.assertIn("六个阶段（" + "、".join(titles) + "）", found["docs/manual.zh-CN.md"])
        # No text numbers a stage past the sixth, and the job's stages are 03 to 06.
        numbered = re.compile(r"(?:[Ss]tages?|阶段) (0[0-9])(?:[–-](0[0-9]))?")
        past = [(name, match.group(0)) for name, text in found.items() for match in numbered.finditer(text)
                if max(int(number) for number in match.groups() if number) > len(titles)]
        self.assertEqual(past, [])
        for name in ("skills/nanolize/SKILL.md", "skills/nanolize-run/SKILL.md"):
            self.assertIn("stages 03–06", found[name])
        self.assertIn("## Stages 03–06 — observe", found["skills/nanolize-run/SKILL.md"])

    def test_the_introduction_links_to_the_section_on_the_tool_that_measures(self):
        # A job measures no task cost; the first paragraph of each README says which tool does, by a link to that
        # README's own section on it. A heading's anchor is its text in lower case, without punctuation, with a
        # hyphen for each space.
        for name, said in (("docs/manual.md", "an optional standalone tool does that"), ("docs/manual.zh-CN.md", "可选的独立工具")):
            text = texts()[name]
            introduction = next(line for line in text.splitlines() if said in line)
            [(label, anchor)] = re.findall(r"\[([^\]]+)\]\(#([^)]+)\)", introduction)
            headings = {re.sub(r"[^\w\- ]", "", line[3:].lower()).replace(" ", "-"): line[3:]
                        for line in text.splitlines() if line.startswith("## ")}
            self.assertEqual(headings.get(anchor), label, name)

    def test_parallel_mode_is_said_to_widen_what_it_widens(self):
        # What the mode sets wider where the owner set nothing: the knockouts checked at once, and the check
        # executor's workers. The sessions of a test design are not among them: one for each target, in every job.
        self.assertEqual(execution.WIDENED, {"max_workers": 16})
        self.assertEqual([leaf_test_design._workers({}, targets) for targets in (1, 3)], [1, 3])
        found = {name: " ".join(text.split()) for name, text in texts().items()}
        said = [(name, word) for name, text in found.items() for word in ("freeze's sessions", "冻结阶段的会话")
                if word in text]
        self.assertEqual(said, [])
        self.assertIn("the job checks more of its knockouts and runs more of its checks at a time. A test design runs "
                      "one session for each of its leaves with the mode or without.", found["skills/nanolize/SKILL.md"])
        self.assertIn("configured wider: the knockouts checked at once and the checks run at once (a test design runs "
                      "one session for each of its targets with the mode or without).", found["docs/manual.md"])
        self.assertIn("同时检查的敲除数和同时运行的检查数（测试设计的会话数不受影响，开不开并行模式都是每个目标一个会话）",
                      found["docs/manual.zh-CN.md"])

    def test_an_optimization_is_told_what_it_is_for(self):
        # The stage feedback's instruction is the one text of its own that an optimize call reads. It names the two
        # things such a call is for, and the warning that every call read in the author's prompt before the
        # paragraph on the assessment left it.
        instruction = prompts.text("author.feedback.task_optimization")
        # (the benchmarks are the ones the feedback lists; before, the sentence spoke of benchmarks "that still
        # run slower" and the feedback of an optimize call held none: tests/test_performance_job.py)
        # The condition is the findings, not the status: a call for capabilities of which no benchmark failed
        # reads the status failed and no finding, and is for size.
        self.assertIn("Where this feedback's performance lists findings, the call is for those failed benchmarks: make "
                      "the code they exercise as fast as the original's.", instruction)
        self.assertIn("Otherwise it is for size:", instruction)
        self.assertIn("Do not special-case a benchmark or a check:", instruction)
        # (the prompt's own entry and the passages that are slots of it, for either ecosystem)
        for key in ("author.prompt", "author.prompt.selfcheck", "author.prompt.selfcheck.node",
                    "author.prompt.failed_obligations", "author.prompt.failed_obligations.node", "author.prompt.conduct"):
            self.assertNotIn("special-case", prompts.text(key), key)
        # In a controller's job the author's prompt names the role by the same two things.
        self.assertIn("optimize (make the implementation faster where its benchmarks still fail, or else smaller, "
                      "without changing any selected behavior)", prompts.text("author.prompt.controller_job"))


if __name__ == "__main__":
    unittest.main()
