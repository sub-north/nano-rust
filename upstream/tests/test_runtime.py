# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each session runs from one content-addressed copy of the package."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from nanolize import __version__, runtime


class RuntimeTests(unittest.TestCase):
    def test_pin_runs_the_command_from_one_copy_per_code_version(self):
        with tempfile.TemporaryDirectory() as cache:
            environment = {**os.environ, "XDG_CACHE_HOME": cache}
            environment.pop(runtime.PINNED, None)
            for _ in range(2):
                result = subprocess.run([sys.executable, "-c", "from nanolize import runtime; runtime.pin(['--version'])"],
                                        env=environment, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(__version__, result.stdout)
            [copy] = list((Path(cache) / "nanolize" / "runtime").iterdir())  # reused, not copied twice
            self.assertEqual(copy.name, f"{__version__}-{runtime.identity()['digest'][:16]}")
            for name in ("assets/run-dashboard.html", "prompts/prompts.json", "runtime.py"):
                self.assertTrue((copy / "nanolize" / name).is_file(), name)
            probe = subprocess.run([sys.executable, "-c", "import json, nanolize.runtime as r; print(json.dumps([str(r.PACKAGE), r.identity()]))"],
                                   env={**environment, "PYTHONPATH": str(copy)}, capture_output=True, text=True, timeout=60)
            package, identity = json.loads(probe.stdout)
            self.assertEqual(Path(package), copy / "nanolize")
            self.assertEqual(identity, runtime.identity(), "the copy has the same code identity")

    def test_a_cache_directory_reached_through_a_link_pins_once(self):
        # Before: with ~/.cache a symbolic link (a home directory on a cluster), the pinned process saw
        # its own resolved path, compared it with the copy's path as written, took itself for unpinned
        # and re-executed without end: plugin-serve never answered.
        with tempfile.TemporaryDirectory() as directory:
            real, link = Path(directory) / "real-cache", Path(directory) / "cache"
            real.mkdir()
            link.symlink_to(real)
            environment = {**os.environ, "XDG_CACHE_HOME": str(link)}
            environment.pop(runtime.PINNED, None)
            code = ("import os, sys; from nanolize import runtime; runtime.pin(['--version']) if len(sys.argv) < 2 else None; "
                    "print('pinned at', os.environ.get(runtime.PINNED))")
            result = subprocess.run([sys.executable, "-c", "from nanolize import runtime; runtime.pin(['--version'])"],
                                    env=environment, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(__version__, result.stdout)
            [copy] = list((real / "nanolize" / "runtime").iterdir())
            # The pinned process itself, as execve starts it: it must not pin again.
            again = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env={
                **environment, runtime.PINNED: str(link / "nanolize" / "runtime" / copy.name),
                "PYTHONPATH": str(link / "nanolize" / "runtime" / copy.name)})
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("pinned at " + str(link / "nanolize" / "runtime" / copy.name), again.stdout)

    def test_a_pinned_process_is_not_pinned_again(self):
        with patch.dict(os.environ, {runtime.PINNED: str(runtime.PACKAGE.parent)}), patch.object(os, "execve") as execve:
            runtime.pin(["plugin-serve"])
        execve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
