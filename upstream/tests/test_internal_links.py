# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
import tempfile
import unittest
from pathlib import Path

from nanolize.repository import collect_snapshot
from nanolize.verification import capture_baseline, verify_repository


class InternalFileLinksTests(unittest.TestCase):
    def test_internal_document_links_are_snapshotted_without_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "INSTALL.md").write_text("Installation instructions\n")
            (root / "docs").mkdir()
            (root / "docs/install.md").symlink_to("../INSTALL.md")
            snapshot = collect_snapshot(root)
            self.assertTrue(snapshot["complete"], snapshot["warnings"])
            self.assertEqual(
                snapshot["files"]["docs/install.md"]["symlink_target"], "../INSTALL.md"
            )
            self.assertNotEqual(
                snapshot["files"]["INSTALL.md"]["sha256"],
                snapshot["files"]["docs/install.md"]["sha256"],
            )
            baseline = capture_baseline(
                root,
                [
                    {
                        "name": "check",
                        "argv": [sys.executable, "-c", 'print("ok")'],
                        "compare": "output",
                    }
                ],
                allow_execution=True,
            )
            report = verify_repository(root, baseline["baseline_path"], allow_execution=True)
            self.assertEqual(report["status"], "checks_passed", report["issues"])

    def test_changing_link_target_is_visible_even_when_contents_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["first.md", "second.md"]:
                (root / name).write_text("same\n")
            link = root / "alias.md"
            link.symlink_to("first.md")
            before = collect_snapshot(root)
            link.unlink()
            link.symlink_to("second.md")
            after = collect_snapshot(root)
            self.assertNotEqual(
                before["files"]["alias.md"]["sha256"], after["files"]["alias.md"]["sha256"]
            )

    def test_links_to_external_or_excluded_data_remain_incomplete(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as external:
            root = Path(directory)
            (root / ".nanolize").mkdir()
            (root / ".nanolize/state.md").write_text("local state")
            (root / "hidden.md").symlink_to(".nanolize/state.md")
            Path(external, "other.md").write_text("outside")
            (root / "outside.md").symlink_to(Path(external, "other.md"))
            snapshot = collect_snapshot(root)
            self.assertFalse(snapshot["complete"])
            self.assertNotIn("hidden.md", snapshot["files"])
            self.assertNotIn("outside.md", snapshot["files"])


if __name__ == "__main__":
    unittest.main()
