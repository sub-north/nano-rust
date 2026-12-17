# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Accepted candidates are ranked without their comments and docstrings: deleting documentation wins nothing."""
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import test_execution as fixture
from nanolize import execution, rewrite, rewrite_stages

DOCUMENTED = ('def read(config, key, default):\n    """Return config[key], or default when the key is absent (falsey values are kept)."""\n'
              "    # dict.get keeps 0, False and '' as they are\n    return config.get(key, default)\n")


class RankedSizeTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def test_the_rank_ignores_documentation_and_falls_back_to_the_total(self):
        self.assertEqual(rewrite_stages.ranked_size({"total_tokens": 120, "comparison_tokens": 80}), 80)
        self.assertEqual(rewrite_stages.ranked_size({"total_tokens": 120}), 120)   # a report without the count
        self.assertEqual(rewrite_stages.ranked_size({"tokens": 100}), 100)          # an accepted record without it
        self.assertEqual(rewrite_stages.ranked_size({"tokens": 100, "comparison_tokens": 70}), 70)

    def test_a_candidate_that_only_deleted_documentation_does_not_replace_the_accepted_one(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "authoring").mkdir()
            state = {"phase": "initial"}

            def offer(attempt, total, comparison):
                report = {"candidate_git_head": "0" * 40, "actual_size": {
                    "complete": True, "total_tokens": total, "comparison_tokens": comparison}}
                with unittest.mock.patch.object(rewrite_stages, "snapshot", return_value={"attempt": attempt}):
                    rewrite_stages.remember(directory, state, report, attempt)
                return state["accepted"]["attempt"]

            self.assertEqual(offer(1, 100, 80), 1)
            # Before: 90 < 100 made this the candidate a stop restores, though its code grew and only its docstrings went.
            self.assertEqual(offer(2, 90, 85), 1)
            self.assertEqual(offer(3, 130, 80), 1)   # the same code with more documentation: no reason to switch
            self.assertEqual(offer(4, 110, 70), 4)   # less code, documentation kept: this one is smaller
            self.assertEqual(state["accepted"]["tokens"], 110)
            self.assertEqual(state["accepted"]["comparison_tokens"], 70)

    def test_a_job_measures_the_rank_of_its_candidate(self):
        self.runner.write_text(
            "from pathlib import Path\nimport sys\nroot = Path(sys.argv[1]); sys.stdin.read()\n"
            f"(root / 'core.py').write_text({DOCUMENTED!r})\n(root / 'extra.py').unlink(missing_ok=True)\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps", self.explain(job))
        report = json.loads(self.private(job, "verification.json").read_text())
        size = report["actual_size"]
        self.assertLess(size["comparison_tokens"], size["total_tokens"])
        accepted = json.loads(self.private(job, "rewrite-progress.json").read_text())["accepted"]
        self.assertEqual((accepted["tokens"], accepted["comparison_tokens"]), (size["total_tokens"], size["comparison_tokens"]))
        # The author's own measure stays the total: the rank is the verifier's.
        feedback = rewrite.safe_feedback(json.loads(self.private(job, "plan.json").read_text()), report, 0, True, {})
        self.assertEqual(feedback["actual_size"]["total_tokens"], size["total_tokens"])
        self.assertNotIn("comparison_tokens", json.dumps(feedback))
        # The delivery leaves the owner what the total hides: the same change without comments and docstrings.
        quality = json.loads(self.private(job, "code-quality.json").read_text())
        self.assertEqual(quality["status"], "measured")
        self.assertEqual(quality["delivered"]["total_tokens"], size["total_tokens"])
        self.assertGreater(quality["delivered"]["composition"]["python_docstring_tokens"], 0)
        self.assertGreater(quality["delivered"]["composition"]["python_comment_tokens"], 0)
        self.assertEqual(quality["summary"]["documented_percent"]["delivered"], 100.0)
        self.assertLess(quality["summary"]["undocumented_retained_percent"], quality["summary"]["total_retained_percent"])
        self.assertNotIn("code-quality", self.private(job, "public.json").read_text())  # the owner's alone


if __name__ == "__main__":
    unittest.main()
