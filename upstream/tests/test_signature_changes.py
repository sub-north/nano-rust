# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The comparison's static signature differences reach the author and the delivery, by capability and count."""
import json
import unittest

import test_execution as fixture
from nanolize import execution, rewrite
from nanolize.capability_verification import _changes_by_capability

DEFAULTED = "def read(config, key, default=None):\n    return config.get(key, default)\n"  # passes the check, changes the signature


class SignatureChangeTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def test_changes_are_counted_for_the_selected_capability_that_owned_the_file(self):
        plan = {"selection": {"kept": ["core", "io"]},
                "capabilities": [{"id": "core", "files": ["pkg/core.py", "pkg/shared.py"]}, {"id": "io", "files": ["pkg/shared.py"]},
                                 {"id": "gone", "files": ["pkg/gone.py"]}]}
        changes = ["pkg/core.py:read", "pkg/core.py:Reader.load", "pkg/shared.py:helper", "pkg/gone.py:old", "other.py:x"]
        self.assertEqual(_changes_by_capability(changes, plan),
                         [{"capability": "core", "public_names": 3}, {"capability": "io", "public_names": 1}])
        self.assertEqual(_changes_by_capability([], plan), [])

    def test_a_job_tells_the_author_and_the_owner_how_many_names_changed_and_where_by_capability(self):
        # Before: the comparison computed these differences and nobody was told.
        self.runner.write_text(
            "from pathlib import Path\nimport sys\nroot = Path(sys.argv[1]); sys.stdin.read()\n"
            f"(root / 'core.py').write_text({DEFAULTED!r})\n(root / 'extra.py').unlink(missing_ok=True)\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        report = json.loads(self.private(job, "verification.json").read_text())
        self.assertEqual(report["contract_validation"]["signature_changes_by_capability"], [{"capability": "core", "public_names": 1}])
        self.assertEqual(result["result"]["signature_changes"], {"capabilities": 1, "public_names": 1})
        feedback = rewrite.safe_feedback(json.loads(self.private(job, "plan.json").read_text()), report, 0, True, {})
        self.assertEqual(feedback["signature_changes"], [{"capability": "core", "public_names": 1}])
        self.assertNotIn("core.py", json.dumps(feedback["signature_changes"]))  # no path and no name: a count
        # An unchanged signature says nothing.
        unchanged = {**report, "contract_validation": {**report["contract_validation"], "signature_changes_by_capability": []}}
        self.assertNotIn("signature_changes", rewrite.safe_feedback(json.loads(self.private(job, "plan.json").read_text()),
                                                                    unchanged, 0, True, {}))


if __name__ == "__main__":
    unittest.main()
