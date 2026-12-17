# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an author is told about a failed check in a whole fixed job: the error, and the import it lacks."""
import json
import unittest

import test_execution as fixture
from nanolize import execution


class FailureFeedbackTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def run_job(self, first):
        """A fixed job whose first author call writes ``first`` as core.py and whose later calls are correct."""
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n)); feedback = control / 'feedback.json'\n"
            "if feedback.exists(): (control / ('seen-' + str(n) + '.json')).write_bytes(feedback.read_bytes())\n"
            f"(root / 'core.py').write_text({first!r} if n == 1 else {fixture.GOOD!r})\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        return json.loads(self.control(job, "seen-2.json").read_text())

    def test_a_fixed_job_tells_the_author_what_kind_of_error_a_failed_check_raised(self):
        # Before: a fixed job's author got the check alias and the exit code.
        seen = self.run_job(fixture.BAD)
        failed = seen["failed_obligations"]
        self.assertEqual([item["id"] for item in failed], ["check-1"])
        self.assertEqual(failed[0]["errors"], [{"type": "AssertionError", "origin": "verifier", "cases": 1}])
        self.assertNotIn("missing_imports", seen)  # the module and its name are there: nothing is missing
        text = json.dumps(seen)
        self.assertNotIn("assert read", text)  # no line of the test
        self.assertNotIn("test_core", text)    # nor its file

    def test_a_fixed_job_tells_the_author_what_the_check_did_to_a_value_of_the_wrong_kind(self):
        # tqdm, run 5: a test took len() of a None the candidate returned; the error was raised in the test's
        # own code, and its author was told TypeError and nothing else. It is now told the operation and the
        # built-in type, read from the interpreter's own message, and what an error's origin means.
        from nanolize import rewrite
        (self.root / "tests/test_core.py").write_text(
            "from core import read\nassert len(read({'x': 'ab'}, 'x', 'c')) == 2\nassert read({}, 'x', 9) == 9\n")
        self.git("commit", "--quiet", "-am", "A test that takes a length")
        self.original_head = self.git("rev-parse", "HEAD")
        seen = self.run_job("def read(config, key, default):\n    return config.get(key + '?')\n")
        self.assertEqual(seen["failed_obligations"][0]["errors"],
                         [{"type": "TypeError", "origin": "verifier", "operation": "len", "value": "NoneType", "cases": 1}])
        self.assertIn(rewrite.ORIGIN, seen["limitations"])
        self.assertIn(rewrite.SHAPE, seen["limitations"])
        text = json.dumps(seen)
        self.assertNotIn("assert len", text)  # no line of the test
        self.assertNotIn("test_core", text)   # nor its file
        self.assertNotIn("has no len", text)  # nor the message

    def test_a_fixed_job_names_the_import_a_candidate_cannot_satisfy(self):
        # The check's file is declared, so its imports are frozen evidence: it imports ``read`` from ``core``.
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_core.py"]
        seen = self.run_job("VALUE = 1\n")
        self.assertEqual(seen["missing_imports"], [
            {"module": "core", "names": ["read"], "obligations": ["check-1"], "capabilities": ["core"]}])
        errors = seen["failed_obligations"][0]["errors"]
        self.assertEqual([(item["type"], item.get("missing")) for item in errors], [("ImportError", "core.read")])
        self.assertNotIn("test_core", json.dumps(seen))


if __name__ == "__main__":
    unittest.main()
