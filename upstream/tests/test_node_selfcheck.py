# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The self-check of a workspace whose selected capabilities are Node source: it asks the project's own
TypeScript compiler where the workspace can run it, and says why it was not asked where it cannot, as in a
job. Every other workspace gets the self-check it always got."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from nanolize import author_selfcheck

# Stands in for the TypeScript compiler: it writes how it was asked beside itself, leaves what an incremental
# build leaves, and reports two errors.
TSC = """const fs = require('fs')
fs.writeFileSync(__dirname + '/asked.json', JSON.stringify({argv: process.argv.slice(2), cwd: process.cwd()}))
fs.writeFileSync('tsconfig.tsbuildinfo', '{}')
console.log("src/calc.ts(3,5): error TS2322: Type 'string' is not assignable to type 'number'.")
console.log("  a line of the compiler's own explanation")
console.log("src/load.ts(1,22): error TS2307: Cannot find module './missing' or its corresponding type declarations.")
process.exit(2)
"""
NO_CONFIG, NO_COMPILER = "no tsconfig.json at the top of this workspace", "no installed TypeScript (node_modules/typescript)"


def not_asked(*missing):
    """The sentence of a report whose workspace lacks ``missing``, and a node where this machine has none."""
    return ", ".join([*missing, *([] if shutil.which("node") else ["no node on PATH"])]) + (
        ": types are checked by the project's own checks after the save")


def plan(files):
    return {"selection": {"kept": ["app"]}, "capabilities": [{"id": "app", "files": files}], "checks": {"retained": []}}


class NodeSelfCheckTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        (self.root / "src").mkdir()
        (self.root / "src" / "calc.ts").write_text("export const a: number = 1\n")
        author_selfcheck.install(self.root, {"checks": []}, plan(["src/calc.ts"]))
        self.script = self.root / author_selfcheck.CONTROL / author_selfcheck.SCRIPT_NAME

    def run_check(self):
        done = subprocess.run([sys.executable, str(self.script)], capture_output=True, text=True, cwd=self.root)
        return done.returncode, json.loads(done.stdout)

    def test_a_node_selection_gets_its_own_script_and_every_other_workspace_the_one_it_always_got(self):
        self.assertEqual(self.script.read_text(), author_selfcheck.SCRIPT_NODE)
        for chosen in (plan(["pkg/core.py"]), plan(["pkg/core.py", "web/app.ts"]), plan([]), None, {"checks": {"retained": []}}):
            with self.subTest(plan=chosen), tempfile.TemporaryDirectory() as directory:
                author_selfcheck.install(Path(directory), {"checks": []}, chosen)
                self.assertEqual((Path(directory) / author_selfcheck.CONTROL / author_selfcheck.SCRIPT_NAME).read_text(),
                                 author_selfcheck.SCRIPT)
        self.assertNotIn("TypeScript", author_selfcheck.SCRIPT)  # the script of main, which the pinned view holds

    def test_in_a_jobs_workspace_the_compiler_is_not_asked_and_the_report_says_why(self):
        # The layout a job gives an author: the project's tsconfig.json among the lent files, no node_modules.
        lent = self.root / author_selfcheck.CONTROL / "reference"
        lent.mkdir()
        (lent / "tsconfig.json").write_text("{}")
        code, report = self.run_check()
        self.assertEqual(code, 0)
        self.assertEqual(report, {"typescript": {"run": False, "reason": not_asked(NO_CONFIG, NO_COMPILER)},
                                  "reference_tsconfig": ".nanolize-rewrite/reference/tsconfig.json"})
        # Every thing that is missing is named, in one sentence: here a session without a node as well.
        alone = subprocess.run([sys.executable, str(self.script)], capture_output=True, text=True, cwd=self.root, env={"PATH": ""})
        self.assertEqual(json.loads(alone.stdout)["typescript"]["reason"], NO_CONFIG + ", " + NO_COMPILER + ", no node on PATH"
                         ": types are checked by the project's own checks after the save")
        # A job whose runner lends its sessions the project's installed packages (the Claude runners do): the
        # compiler is there and is still not asked, since the project's tsconfig.json is the verifier's and no
        # workspace of a job holds it. The report said "no installed TypeScript" of such a workspace too.
        compiler = self.root / "node_modules" / "typescript" / "bin"
        compiler.mkdir(parents=True)
        (compiler / "tsc").write_text(TSC)
        code, report = self.run_check()
        self.assertEqual((code, report["typescript"]), (0, {"run": False, "reason": not_asked(NO_CONFIG)}))
        self.assertFalse((compiler / "asked.json").exists())
        shutil.rmtree(self.root / "node_modules")
        # Without a lent tsconfig the report names none; with one at the top and no compiler it names the compiler.
        (lent / "tsconfig.json").unlink()
        (self.root / "tsconfig.json").write_text("{}")
        self.assertEqual(self.run_check(), (0, {"typescript": {"run": False, "reason": not_asked(NO_COMPILER)}}))

    def test_a_file_in_a_directory_that_is_never_measured_is_listed_and_decides_the_status(self):
        # The save refuses it (rewrite.integrate: unmeasured); before, this script walked no directory at all.
        # tests/test_author_selfcheck.py holds the list against the save for both scripts.
        (self.root / "src" / "vendor").mkdir()
        (self.root / "src" / "vendor" / "lib.ts").write_text("export {}\n")
        (self.root / "dist").mkdir()
        (self.root / "dist" / "calc.js").write_text("exports.a = 1\n")
        code, report = self.run_check()
        self.assertEqual((code, report["unmeasured_files"], report["not_delivered"]), (1, ["src/vendor/lib.ts"], ["dist"]))
        self.assertIn("unmeasured_files", author_selfcheck.SCRIPT_NODE.split('"""')[1])  # said where an author reads it

    @unittest.skipUnless(shutil.which("node"), "needs a node on PATH")
    def test_where_the_workspace_can_run_it_the_compiler_checks_the_types_and_leaves_the_workspace_as_it_was(self):
        (self.root / "tsconfig.json").write_text('{"compilerOptions": {"incremental": true}}')
        compiler = self.root / "node_modules" / "typescript" / "bin"
        compiler.mkdir(parents=True)
        (compiler / "tsc").write_text(TSC)
        code, report = self.run_check()
        self.assertEqual(report["typescript"]["run"], True)
        self.assertEqual(report["typescript"]["errors"], 2)
        self.assertEqual(report["typescript"]["first"], [{"file": "src/calc.ts", "line": 3, "code": "TS2322"},
                                                         {"file": "src/load.ts", "line": 1, "code": "TS2307"}])
        self.assertIn("not yours to fix", report["typescript"]["note"])
        self.assertEqual(code, 0)  # for the author to look at: it does not decide the status
        # Asked to write nothing, with incremental and composite builds off (they write a build record whatever
        # --noEmit says), from the workspace; and what it left all the same is gone.
        asked = json.loads((compiler / "asked.json").read_text())
        self.assertEqual(asked["argv"], ["--noEmit", "--incremental", "false", "--composite", "false", "--pretty", "false",
                                         "-p", str(self.root / "tsconfig.json")])
        self.assertEqual(asked["cwd"], str(self.root))
        self.assertFalse((self.root / "tsconfig.tsbuildinfo").exists())
        # A build record that was there before the check stays.
        (self.root / "tsconfig.tsbuildinfo").write_text("the author's")
        (compiler / "tsc").write_text(TSC.replace("fs.writeFileSync('tsconfig.tsbuildinfo', '{}')\n", ""))
        self.run_check()
        self.assertEqual((self.root / "tsconfig.tsbuildinfo").read_text(), "the author's")


if __name__ == "__main__":
    unittest.main()
