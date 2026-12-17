# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Concrete boundary failures found during independent review."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize.analysis import inspect_repository
from nanolize.python_analysis import analyze_python
from nanolize.repository import collect_snapshot


class ReviewRegressions(unittest.TestCase):
    def test_git_fsmonitor_hook_is_never_executed_by_inspection(self):
        if os.name != "posix":
            self.skipTest("POSIX hook fixture")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "app.py").write_text("def run():\n    return 1\n")
            marker = root / "executed"
            hook = root / "hook.sh"
            hook.write_text('#!/bin/sh\ntouch "' + str(marker) + '"\nprintf "token\\n"\n')
            hook.chmod(0o700)
            subprocess.run(
                ["git", "-C", str(root), "config", "core.fsmonitor", str(hook)], check=True
            )
            inspect_repository(root)
            self.assertFalse(
                marker.exists(), "Git must not execute repository hooks during static analysis"
            )

    def test_external_directory_link_cannot_look_like_complete_test_coverage(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as external:
            root = Path(directory)
            Path(external, "test_old.py").write_text("def test_old():\n    assert True\n")
            (root / "tests").symlink_to(external, target_is_directory=True)
            result = collect_snapshot(root)
            self.assertFalse(result["complete"])
            self.assertTrue(any("symbolic link directory" in w for w in result["warnings"]))
            self.assertEqual(result["files"], {})

    def test_exception_and_match_definitions_are_not_omitted(self):
        text = "try:\n    pass\nexcept Exception:\n    def fallback():\n        return 1\nmatch 1:\n    case 1:\n        def matched():\n            return 2\n"
        result = analyze_python(text, "app.py")
        self.assertEqual(set(result["contracts"]), {"fallback", "matched"})
        self.assertEqual({f["name"] for f in result["functions"]}, {"fallback", "matched"})

    def test_nested_generator_does_not_change_parent_contract(self):
        old = "def outer():\n    def inner():\n        yield 1\n    return list(inner())\n"
        new = "def outer():\n    return [1]\n"
        self.assertEqual(
            analyze_python(old, "a.py")["contracts"]["outer"],
            analyze_python(new, "a.py")["contracts"]["outer"],
        )
        generator = "def outer():\n    yield 1\n"
        self.assertNotEqual(
            analyze_python(old, "a.py")["contracts"]["outer"],
            analyze_python(generator, "a.py")["contracts"]["outer"],
        )

    def test_relative_named_import_cycles_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pkg").mkdir()
            (root / "pkg/__init__.py").write_text("")
            (root / "pkg/a.py").write_text("from . import b\n")
            (root / "pkg/b.py").write_text("from . import a\n")
            report = inspect_repository(root)
            group = next(c for c in report["candidates"] if c["kind"] == "import_cycle")
            self.assertEqual({x["path"] for x in group["locations"]}, {"pkg/a.py", "pkg/b.py"})

    def test_unreadable_directories_make_git_and_plain_snapshots_incomplete(self):
        if os.name != "posix" or os.geteuid() == 0:
            self.skipTest("Requires POSIX permission enforcement")
        for use_git in [False, True]:
            with self.subTest(git=use_git), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                if use_git:
                    subprocess.run(["git", "init", "-q", str(root)], check=True)
                hidden = root / "hidden"
                hidden.mkdir()
                (hidden / "app.py").write_text("value=1\n")
                hidden.chmod(0)
                try:
                    report = collect_snapshot(root)
                finally:
                    hidden.chmod(0o700)
                self.assertFalse(report["complete"])
                self.assertTrue(report["warnings"])

    def test_single_file_scope_does_not_scan_unrelated_directory_links(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as external:
            root = Path(directory)
            (root / "app.py").write_text("value=1\n")
            (root / "unrelated").symlink_to(external, target_is_directory=True)
            snapshot = collect_snapshot(root, "app.py")
            self.assertTrue(snapshot["complete"])
            self.assertEqual(set(snapshot["files"]), {"app.py"})

    def test_excluded_baseline_is_not_read_or_counted_against_byte_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app.py").write_text("x=1\n")
            (root / "baseline.json").write_bytes(b"x" * 1000)
            with patch("nanolize.repository.MAX_TOTAL_BYTES", 50):
                report = collect_snapshot(root, exclude_paths={"baseline.json"})
            self.assertTrue(report["complete"])
            self.assertEqual(set(report["files"]), {"app.py"})


if __name__ == "__main__":
    unittest.main()
