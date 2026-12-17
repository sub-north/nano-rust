# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a real, synthetic baseline/simplification/regression verification loop."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from nanolize.verification import capture_baseline, verify_repository


def main() -> int:
    fixture = Path(__file__).resolve().parent / "synthetic_config"
    with TemporaryDirectory(prefix="nanolize-demo-") as directory:
        project = Path(directory)
        shutil.copyfile(fixture / "original.py", project / "app.py")
        shutil.copyfile(fixture / "test_behavior.py", project / "test_behavior.py")
        original_tests = (project / "test_behavior.py").read_bytes()
        checks = [
            {
                "name": "original-setting-contract",
                "argv": [sys.executable, "-m", "unittest", "discover", "-s", ".", "-v"],
                "compare": "exit",
                "timeout": 20,
            }
        ]
        baseline = capture_baseline(project, checks, allow_execution=True)
        baseline_path = baseline["baseline_path"]

        shutil.copyfile(fixture / "simplified.py", project / "app.py")
        simplified = verify_repository(project, baseline_path, allow_execution=True)
        if simplified["status"] != "checks_passed":
            raise RuntimeError(
                "Valid synthetic simplification was not accepted: " + json.dumps(simplified)
            )

        shutil.copyfile(fixture / "regressed.py", project / "app.py")
        regressed = verify_repository(project, baseline_path, allow_execution=True)
        if regressed["status"] != "regressed":
            raise RuntimeError("Falsey-value regression was not detected: " + json.dumps(regressed))
        if (project / "test_behavior.py").read_bytes() != original_tests:
            raise RuntimeError("The demonstration's original tests were changed")

        print(
            json.dumps(
                {
                    "example": "synthetic_config",
                    "synthetic": True,
                    "original_tests_unchanged": True,
                    "behavior_preserving_edit": simplified["status"],
                    "deliberately_incorrect_edit": regressed["status"],
                    "real_project_benchmark": False,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
