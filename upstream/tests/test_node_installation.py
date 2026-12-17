# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installation steps that are not Python: a step may start with a Node or its npm, a list without a
Python step makes no venv, and a Node package is proposed the steps that pack, install and import it."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import test_next_candidates as candidates
from nanolize import execution, node_environment as ne, test_environment as te, workflow

# Stand in for a Node installation (no network, no real npm). Each answers its version, and otherwise ends
# with a status of its own for each thing a step has to give it (a step runs confined, so what it is given
# is judged where it runs and not written anywhere): node for `-e 1 <an existing directory named
# environment> demo`; npm for `pack <a directory named repo> --pack-destination <an empty directory named
# environment>` and a cache named npm-cache that is not in the home directory; and, as the real one, it
# starts only with the Node of its own directory first on PATH, whatever it is asked.
NODE = """#!/bin/sh
if [ "$1" = "--version" ]; then echo v20.18.1; exit 0; fi
[ "$1 $2" = "-e 1" ] || exit 11
[ -d "$3" ] && [ "$(basename "$3")" = environment ] || exit 12
[ "$4" = demo ] || exit 13
exit 0
"""
NPM = """#!/bin/sh
# npm is a program of Node's: without the Node of its own directory first on PATH it cannot start at all.
[ "$(command -v node)" = "$(dirname "$0")/node" ] || exit 127
if [ "$1" = "--version" ]; then echo 10.8.2; exit 0; fi
case "$npm_config_cache" in "$HOME"*) exit 22;; */npm-cache) ;; *) exit 23;; esac
[ "$1" = pack ] && [ -d "$2" ] && [ "$(basename "$2")" = repo ] || exit 24
[ "$3" = --pack-destination ] && [ -d "$4" ] && [ "$(basename "$4")" = environment ] || exit 25
[ -z "$(ls -A "$4")" ] || exit 26
exit %d
"""


def installation(directory, npm_exit=0):
    """A directory with the stand-ins; its bin directory."""
    (directory / "bin").mkdir(parents=True)
    for name, text in (("node", NODE), ("npm", NPM % npm_exit)):
        (directory / "bin" / name).write_text(text)
        os.chmod(directory / "bin" / name, 0o755)
    return directory / "bin"


@unittest.skipUnless(os.name == "posix", "the stand-ins for node and npm are shell scripts")
class NodeInstallationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()
        (self.root / "package.json").write_text(json.dumps({"name": "demo", "version": "1.0.0", "main": "index.js"}))
        (self.root / "index.js").write_text("module.exports = 1\n")
        for arguments in (["init", "-q"], ["add", "--all"],
                          ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "Files"]):
            subprocess.run(["git", *arguments], cwd=self.root, check=True, capture_output=True)
        self.bin = installation(self.base / "node")
        self.path = {"PATH": str(self.bin) + os.pathsep + "/usr/bin:/bin"}
        # The stand-ins lie in a temporary directory, which a confined step does not see (it has a /tmp of its
        # own): their steps run as the account. A real Node lies where every step sees it.
        self.own = {"env": self.path, "sandbox": "none"}

    def check(self, steps):
        return workflow.check_installation(self.root, steps, allow_execution=True)

    def test_a_job_accepts_steps_that_start_with_node_or_npm_and_refuses_any_other_program(self):
        steps = [{"name": "pack", "argv": ["{npm}", "pack", "{repo}"]}, {"name": "run", "argv": ["{node}", "-e", "1"]},
                 {"name": "smoke", "argv": ["{python}", "-c", "pass"]}]
        self.assertEqual([step["argv"][0] for step in execution._installation_checks(steps)], ["{npm}", "{node}", "{python}"])
        for program in ("npm", "node", "/usr/bin/npm", "{npx}", "sh"):
            with self.subTest(program=program), self.assertRaisesRegex(ValueError, "must start with {python}"):
                execution._installation_checks([{"name": "step", "argv": [program, "pack"]}])
            with self.assertRaisesRegex(ValueError, "or with {node} or {npm}"):
                self.check([{"name": "step", "argv": [program, "pack"]}])

    def test_a_list_without_a_python_step_makes_no_venv_and_runs_the_node_of_the_steps_path(self):
        report = self.check([
            {"name": "pack", "argv": ["{npm}", "pack", "{repo}", "--pack-destination", "{environment}"], **self.own},
            {"name": "import", "argv": ["{node}", "-e", "1", "{environment}", "demo"], **self.own}])
        self.assertEqual((report["status"], [row["status"] for row in report["results"]]), ("passed", ["passed", "passed"]))
        # No venv: nothing of the steps runs Python, and the report says why none was made.
        self.assertEqual((report["environment_creation"]["status"], report["environment_creation"]["reason"]),
                         ("not_run", "no_python_step"))
        self.assertFalse(report["isolation"]["new_venv"])
        self.assertEqual(report["isolation"]["node_steps"], 2)
        # The placeholders became the programs of the step's PATH, the copy and an empty directory; npm was
        # started with the Node of this step first on PATH and its cache in the scratch (each a status of its
        # own of the stand-ins).
        self.assertEqual([row["exit_code"] for row in report["results"]], [0, 0])
        # What stands for Python's runtime metadata: the Node and the npm that ran, the same before and after.
        recorded = {str(self.bin / "node"): {"status": "recorded", "version": "v20.18.1"},
                    str(self.bin / "npm"): {"status": "recorded", "version": "10.8.2"}}
        # Asked with the step's own PATH: the server's has no such Node first, and this npm starts with no other
        # (before, an installation whose Node came from the step's PATH alone did not pass for that).
        self.assertNotEqual(shutil.which("node"), str(self.bin / "node"))
        self.assertEqual(report["node_runtimes"], {"before": recorded, "after": recorded})
        self.assertTrue(report["environment_metadata_complete"])
        self.assertTrue(any("{node} or {npm}" in line for line in report["limitations"]))

    def test_a_step_whose_node_is_not_on_its_path_fails_for_that_and_the_rest_does_not_run(self):
        nowhere = {"PATH": str(self.base / "empty")}
        report = self.check([{"name": "pack", "argv": ["{npm}", "pack", "{repo}"], "env": nowhere},
                             {"name": "import", "argv": ["{node}", "-e", "1"], **self.own}])
        self.assertEqual(report["status"], "failed")
        self.assertEqual([(row["status"], row.get("reason")) for row in report["results"]],
                         [("failed", "program_not_found"), ("not_run", "previous_installation_step_failed")])

    def test_a_node_step_that_fails_fails_the_installation(self):
        failing = installation(self.base / "broken", npm_exit=1)
        report = self.check([{"name": "pack", "argv": ["{npm}", "pack", "{repo}", "--pack-destination", "{environment}"],
                              "env": {"PATH": str(failing) + os.pathsep + "/usr/bin:/bin"}, "sandbox": "none"}])
        self.assertEqual((report["status"], report["results"][0]["status"], report["results"][0]["exit_code"]),
                         ("failed", "failed", 1))
        self.assertTrue(report["environment_metadata_complete"])  # the runtime was recorded: the step is what failed

    def test_an_installation_whose_npm_does_not_say_what_it_is_does_not_pass(self):
        # What stands for Python's runtime metadata: without it nothing says which npm installed the package.
        silent = installation(self.base / "silent")
        (silent / "npm").write_text(NPM.replace("echo 10.8.2; exit 0", "exit 1") % 0)
        report = self.check([{"name": "pack", "argv": ["{npm}", "pack", "{repo}", "--pack-destination", "{environment}"],
                              "env": {"PATH": str(silent) + os.pathsep + "/usr/bin:/bin"}, "sandbox": "none"}])
        self.assertEqual((report["results"][0]["status"], report["environment_metadata_complete"], report["status"]),
                         ("passed", False, "failed"))
        self.assertEqual(report["node_runtimes"]["before"][str(silent / "npm")]["status"], "unavailable")

    def test_a_node_that_is_another_after_the_steps_than_before_them_does_not_pass(self):
        changing = installation(self.base / "changing")
        (changing / "node").write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then echo x >> "$0.asked"; '
                                       'echo "v20.$(wc -l < "$0.asked" | tr -d " ").0"; fi\nexit 0\n')
        report = self.check([{"name": "run", "argv": ["{node}", "-e", "1"],
                              "env": {"PATH": str(changing) + os.pathsep + "/usr/bin:/bin"}, "sandbox": "none"}])
        before, after = (report["node_runtimes"][side][str(changing / "node")]["version"] for side in ("before", "after"))
        self.assertNotEqual(before, after)
        self.assertEqual((report["results"][0]["status"], report["environment_metadata_complete"], report["status"]),
                         ("passed", False, "failed"))

    def test_a_python_step_beside_a_node_step_gets_its_venv_and_a_python_list_is_as_it_was(self):
        mixed = self.check([{"name": "python", "argv": ["{python}", "-c", "import sys; print(sys.prefix)"]},
                            {"name": "node", "argv": ["{node}", "-e", "1", "{environment}", "demo"], **self.own}])
        self.assertEqual((mixed["status"], mixed["environment_creation"]["status"]), ("passed", "passed"))
        self.assertTrue(mixed["isolation"]["new_venv"])
        plain = self.check([{"name": "python", "argv": ["{python}", "-c", "pass"]}])
        self.assertEqual((plain["status"], plain["environment_creation"]["status"]), ("passed", "passed"))
        self.assertNotIn("node_runtimes", plain)
        self.assertNotIn("node_steps", plain["isolation"])
        self.assertFalse(any("{node}" in line for line in plain["limitations"]))

    def test_the_event_of_an_installation_says_what_its_steps_are(self):
        # Before: a job whose five steps were npm's said it built the candidate in a Python environment.
        from unittest.mock import patch
        node = [{"name": "pack", "argv": ["{npm}", "pack", "{repo}"]}, {"name": "load", "argv": ["{node}", "-e", "1"]},
                {"name": "install", "argv": ["{npm}", "install"]}]
        python = [{"name": "install", "argv": ["{python}", "-m", "pip", "install", "{repo}"]}]
        said = {}
        for name, checks in (("node", node), ("python", python), ("mixed", [*node, *python])):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory, \
                    patch.object(execution, "_installation_binding", return_value={}), \
                    patch.object(execution.workflow, "check_installation", return_value={"status": "passed"}), \
                    patch.object(execution, "_event") as event:
                execution._installation_phase({"job_dir": directory, "installation_checks": checks}, 1)
                (_, phase, said[name]), _ = event.call_args
                self.assertEqual(phase, "installing")
        self.assertEqual(said["node"], "Building and checking this candidate with the owner's installation steps "
                                       "(npm and node) in a fresh empty directory: no Python environment is made.")
        # A list with a Python step makes its environment, and says so as it always did.
        self.assertEqual(said["python"], "Building and checking this candidate in a fresh isolated Python environment.")
        self.assertEqual(said["mixed"], said["python"])


class InstallationStepsTests(unittest.TestCase):
    def steps(self, manifest, files=()):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "package.json").write_text(manifest if isinstance(manifest, str) else json.dumps(manifest))
            for name in files:
                (root / name).write_text("{}")
            return ne.installation_steps(root)

    def test_a_package_is_packed_installed_in_an_empty_place_and_its_entry_imported(self):
        proposed = self.steps({"name": "@scope/tool", "version": "2.1.0", "exports": {".": "./dist/index.js"}})
        self.assertEqual([check["name"] for check in proposed["checks"]], ["pack", "install-archive", "import-entry"])
        pack, install, entry = proposed["checks"]
        self.assertEqual(pack["argv"], ["{npm}", "pack", "{repo}", "--pack-destination", "{environment}", "--ignore-scripts"])
        self.assertEqual(install["argv"], ["{npm}", "install", "--prefix", "{environment}", "{environment}/scope-tool-2.1.0.tgz",
                                           "--ignore-scripts", "--no-audit", "--no-fund"])
        self.assertEqual((entry["argv"][0], entry["argv"][1], entry["argv"][3:]), ("{node}", "-e", ["{environment}", "@scope/tool"]))
        self.assertEqual(proposed["notes"], [])
        execution._installation_checks(proposed["checks"])  # the form a job takes

    def test_a_package_that_is_built_before_it_is_packed_installs_its_lock_file_and_builds_first(self):
        manifest = {"name": "tool", "version": "1.0.0", "main": "dist/index.js", "scripts": {"build": "tsc"},
                    "bin": {"tool": "./dist/cli.js", "bad": "../outside.js"}}
        proposed = self.steps(manifest, files=["package-lock.json"])
        self.assertEqual([check["name"] for check in proposed["checks"]],
                         ["install-dependencies", "build", "pack", "install-archive", "import-entry", "run-tool"])
        self.assertEqual(proposed["checks"][0]["argv"], ["{npm}", "ci", "--prefix", "{repo}", "--ignore-scripts", "--no-audit", "--no-fund"])
        self.assertEqual(proposed["checks"][1]["argv"], ["{npm}", "run", "build", "--prefix", "{repo}"])
        self.assertIn("--ignore-scripts", proposed["checks"][2]["argv"])  # built already: packing builds nothing again
        self.assertEqual(proposed["checks"][5]["argv"], ["{node}", "{environment}/node_modules/tool/dist/cli.js", "--help"])
        self.assertTrue(any("--help, which is a guess" in note for note in proposed["notes"]))
        # A package that builds while it is packed (prepack) is packed with its scripts; without a lock file
        # the step that installs what the script needs is the host's to add, and the notes say so.
        packed = self.steps({"name": "tool", "version": "1.0.0", "main": "index.js", "scripts": {"prepack": "tsc"}})
        self.assertEqual([check["name"] for check in packed["checks"]], ["pack", "install-archive", "import-entry"])
        self.assertNotIn("--ignore-scripts", packed["checks"][0]["argv"])
        self.assertTrue(any("has no lock file" in note for note in packed["notes"]))

    def test_the_lock_file_is_installed_with_the_projects_own_package_manager(self):
        built = {"name": "tool", "version": "1.0.0", "main": "dist/index.js", "scripts": {"build": "tsc"}}

        def first(manager=None, files=()):
            proposed = self.steps({**built, **({"packageManager": manager} if manager else {})}, files=files)
            execution._installation_checks(proposed["checks"])  # the form a job takes
            names = [check["name"] for check in proposed["checks"]]
            self.assertEqual(names[-4:], ["build", "pack", "install-archive", "import-entry"])
            return (proposed["checks"][0]["argv"] if names[0] == "install-dependencies" else None), " ".join(proposed["notes"])
        # pnpm and yarn 1: fetched by npm at the version the project declares (without the digest after it),
        # their store and cache in the installation's own directory. Before, the notes left the step to the
        # host and named no form for it.
        pnpm = ["install", "--frozen-lockfile", "--ignore-scripts", "--dir", "{repo}",
                "--store-dir", "{environment}/.pnpm/store", "--cache-dir", "{environment}/.pnpm/cache"]
        yarn = ["install", "--frozen-lockfile", "--ignore-scripts", "--non-interactive", "--cwd", "{repo}",
                "--cache-folder", "{environment}/.yarn-cache"]
        self.assertEqual(first("pnpm@10.17.0+sha512.0123abcd", ["pnpm-lock.yaml"]),
                         (["{npm}", "exec", "--yes", "--package=pnpm@10.17.0", "--", "pnpm", *pnpm], ""))
        self.assertEqual(first("yarn@1.22.22", ["yarn.lock"]),
                         (["{npm}", "exec", "--yes", "--package=yarn@1.22.22", "--", "yarn", *yarn], ""))
        # No version declared: the manager is the lock file's, and the notes say which one is fetched.
        argv, notes = first(files=["pnpm-lock.yaml"])
        self.assertEqual(argv, ["{npm}", "exec", "--yes", "--package=pnpm", "--", "pnpm", *pnpm])
        self.assertIn("declares no version of pnpm", notes)
        argv, notes = first(files=["yarn.lock"])
        self.assertEqual(argv, ["{npm}", "exec", "--yes", "--package=yarn@1", "--", "yarn", *yarn])
        self.assertIn("the newest yarn 1", notes)
        # yarn 2 and later: no step, and the notes say what the host adds.
        for manager, files in (("yarn@4.1.0", ["yarn.lock"]), (None, ["yarn.lock", ".yarnrc.yml"])):
            with self.subTest(manager=manager):
                argv, notes = first(manager, files)
                self.assertIsNone(argv)
                self.assertIn("yarn 2 or later", notes)
                self.assertIn("--immutable", notes)
        # npm, and a project whose manager has no lock file of its own: as before.
        npm = ["{npm}", "ci", "--prefix", "{repo}", "--ignore-scripts", "--no-audit", "--no-fund"]
        self.assertEqual(first(files=["package-lock.json"]), (npm, ""))
        self.assertEqual(first("pnpm@9.0.0", ["package-lock.json"]), (npm, ""))
        argv, notes = first("pnpm@9.0.0")
        self.assertIsNone(argv)
        self.assertIn("has no lock file", notes)

    def test_the_step_that_loads_the_entry_fits_what_the_package_exports(self):
        def loaded(**fields):
            proposed = self.steps({"name": "tool", "version": "1.0.0", **fields})
            step = next((check for check in proposed["checks"] if check["name"].endswith("-entry")), None)
            return (step["name"], step["argv"][-1]) if step else (None, " ".join(proposed["notes"]))
        self.assertEqual(loaded(main="index.js"), ("import-entry", "tool"))
        self.assertEqual(loaded(exports="./index.js"), ("import-entry", "tool"))
        self.assertEqual(loaded(exports={".": {"import": "./index.mjs", "require": "./index.cjs"}}), ("import-entry", "tool"))
        self.assertEqual(loaded(exports={"import": "./index.mjs"}), ("import-entry", "tool"))
        self.assertEqual(loaded(exports=[{"default": "./index.js"}, "./index.js"]), ("import-entry", "tool"))
        # A root that only require reaches is required; before, the import step was proposed and failed.
        self.assertEqual(loaded(exports={".": {"require": "./index.cjs"}}), ("require-entry", "tool"))
        require = self.steps({"name": "tool", "version": "1.0.0", "exports": {"require": "./index.cjs"}})["checks"][-1]
        self.assertIn("require(", require["argv"][2])
        self.assertIn("nanolize-require.cjs", require["argv"][2])
        # No root: the first plain subpath is what a program can load.
        self.assertEqual(loaded(exports={"./package.json": "./package.json", "./feature": "./feature.js"}), ("import-entry", "tool/feature"))
        for exports, why in (({"./*": "./dist/*.js"}, "no root and no plain subpath"),
                             ({".": {"types": "./index.d.ts", "browser": "./browser.js"}}, "under no condition a Node program loads"),
                             ({".": None}, "under no condition a Node program loads")):
            with self.subTest(exports=exports):
                name, notes = loaded(exports=exports)
                self.assertIsNone(name)
                self.assertIn(why, notes)
        # `module` alone is no entry Node loads.
        self.assertEqual(loaded(module="index.mjs"), (None, "package.json names no entry (main, exports) and no program (bin): "
                                                      "the archive is installed and nothing of it is started"))

    def test_a_package_without_a_name_and_version_or_without_anything_to_start_says_so(self):
        for manifest in ({"name": "tool"}, {"version": "1.0.0"}, {"name": "Bad Name", "version": "1.0.0"},
                         {"name": "tool", "version": "next"}, "{not json"):
            with self.subTest(manifest=manifest):
                proposed = self.steps(manifest)
                self.assertEqual(proposed["checks"], [])
                self.assertTrue(any("no name and version" in note for note in proposed["notes"]))
        bare = self.steps({"name": "tool", "version": "1.0.0"})
        self.assertEqual([check["name"] for check in bare["checks"]], ["pack", "install-archive"])
        self.assertTrue(any("nothing of it is started" in note for note in bare["notes"]))

    def test_a_proposal_holds_the_installation_checks_of_the_node_project(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "package.json").write_text(json.dumps({"name": "tool", "version": "1.0.0", "main": "index.js"}))
            (root / "index.js").write_text("module.exports = 1\n")
            proposal = te.propose_test_environment(root)
        self.assertEqual([check["name"] for check in proposal["node"]["installation"]["checks"]],
                         ["pack", "install-archive", "import-entry"])

    @unittest.skipUnless(shutil.which("node") and shutil.which("npm"), "needs a Node with its npm on PATH")
    def test_the_proposed_steps_pack_install_and_import_a_real_package(self):
        # A package without dependencies: npm packs and installs it without reaching a registry.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "repo"
            root.mkdir()
            good = {"name": "tool", "version": "1.0.0", "type": "module", "exports": "./index.js"}
            (root / "package.json").write_text(json.dumps(good))
            (root / "index.js").write_text("export const value = 1\n")
            steps = ne.installation_steps(root)["checks"]
            report = workflow.check_installation(root, steps, allow_execution=True)
            self.assertEqual((report["status"], [row["status"] for row in report["results"]]),
                             ("passed", ["passed", "passed", "passed"]), json.dumps(report["results"])[:2000])
            # An entry that does not load fails the import step, and with it the installation.
            (root / "index.js").write_text("import './missing.js'\n")
            report = workflow.check_installation(root, steps, allow_execution=True)
            self.assertEqual((report["status"], [row["status"] for row in report["results"]]),
                             ("failed", ["passed", "passed", "failed"]))
            # A package that only require reaches is loaded with require.
            (root / "package.json").write_text(json.dumps({"name": "tool", "version": "1.0.0", "exports": {".": {"require": "./index.cjs"}}}))
            (root / "index.cjs").write_text("module.exports = 1\n")
            steps = ne.installation_steps(root)["checks"]
            report = workflow.check_installation(root, steps, allow_execution=True)
            self.assertEqual(([step["name"] for step in steps], report["status"]),
                             (["pack", "install-archive", "require-entry"], "passed"), json.dumps(report["results"])[:2000])


class NextStepTests(unittest.TestCase):
    def proposal(self, files):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name, text in files.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            return te.propose_test_environment(root)

    PYTHON = {"pyproject.toml": "[project]\nname = 'tool'\nversion = '1'\n", "tool/__init__.py": "VALUE = 1\n"}
    NODE = {"package.json": json.dumps({"name": "tool", "version": "1.0.0"}), "src/index.ts": "export const a = 1\n"}

    def test_a_project_that_is_neither_python_nor_node_is_told_that_nothing_is_prepared(self):
        prepare = ("Review suggested_requirements: keep what the project needs to run (runtime_dependencies, and of "
                   "other_groups and conditional_dependencies what the selected features import, such as a GPU build) "
                   "and the test tools; drop coverage upload tools and notebook validators. Then call "
                   "prepare_test_environment with explicit authorization, and add what a trial of the checks shows "
                   "to be missing with mode=\"add\".")
        self.assertEqual(te.PREPARE_PYTHON, prepare)
        # A Go module: its notes say that no environment is prepared, and so does the next step (before, it
        # still told the host to call prepare_test_environment and to add packages).
        go = self.proposal({"go.mod": "module example.test/tool\n\ngo 1.22\n", "main.go": "package main\n\nfunc main() {}\n"})
        self.assertTrue(any("nanolize prepares no environment for this project's own tests" in note for note in go["notes"]))
        self.assertEqual(go["next_step"], te.NOTHING_TO_PREPARE)
        for word in ("Nothing to prepare", "the host declares in the manifest"):
            self.assertIn(word, go["next_step"])
        self.assertNotIn("mode=", go["next_step"])
        # A project with Python source reads the step it always read: a Python project, one of another language
        # that holds a Python script (a Python environment is proposed for the tests a job designs), a Python
        # project whose package.json is a tool's and comes with no Node source, and a tree without source.
        for files in (self.PYTHON, {**self.PYTHON, "package.json": json.dumps({"name": "tool", "devDependencies": {"prettier": "3"}})},
                      {"go.mod": "module example.test/tool\n", "main.go": "package main\n", "cmd/a.go": "package main\n",
                       "scripts/gen.py": "print(1)\n"},
                      {"README.md": "# nothing\n"}):
            with self.subTest(files=sorted(files)):
                self.assertEqual(self.proposal(files)["next_step"], prepare)

    def test_a_project_of_another_language_is_denied_no_language_a_job_designs_tests_for(self):
        # A Go module with a Python script. One note proposes a Python environment "for the tests a job designs,
        # which are pytest files", and the note beside it said that a job designs tests for C/C++, Rust and Go
        # source "and none for any other language": the two cannot both be read as true. Nor is any other denial
        # of a language true: a capability is asked for tests of its own language where that is Python,
        # TypeScript or JavaScript, and one of any other source is asked too, for pytest files, where the job's
        # command for a designed test file is pytest's. The note says who is asked for what, and denies nothing.
        from nanolize import ecosystems, leaf_test_design
        notes = " ".join(self.proposal({"go.mod": "module example.test/tool\n", "main.go": "package main\n",
                                        "cmd/a.go": "package main\n", "scripts/gen.py": "print(1)\n"})["notes"])
        self.assertIn("a Python environment for the tests a job designs, which are pytest files", notes)
        self.assertIn("nanolize prepares no environment for this project's own tests. A job designs tests for its "
                      "leaves of C/C++, Rust and Go source where it has a build shell for the language", notes)
        for gone in ("none for any other language", "none for a language other than these"):
            self.assertNotIn(gone, notes)
        # The first half of that sentence had no condition where the second has one ("a capability of Python,
        # TypeScript or JavaScript source is asked for tests of its own language alone"): it read as a statement
        # that such a capability is asked. A Python capability under a vitest command, and a TypeScript one under
        # pytest's where no retained check starts its runner, are asked for nothing; and a capability that holds
        # both is asked as a Python one, so the sentence speaks of source of one of the two alone.
        self.assertIn("With a command for one designed test file, a capability whose source is Python alone, or "
                      "TypeScript or JavaScript alone, is asked only for tests of that language, where a command runs "
                      "them, and one that holds source of neither, a leaf of C/C++, Rust or Go source without a build "
                      "shell among them, for pytest files alone, where that command is pytest's.", notes)
        self.assertNotIn("is asked for tests of its own language alone", notes)
        python, node = ecosystems.PYTHON, ecosystems.NODE
        asked = {(name, kind): leaf_test_design.asked([name], kind)
                 for name in ("scripts/gen.py", "web/view.ts", "lib/tool.rb", "main.c") for kind in (python, node)}
        self.assertEqual(asked, {("scripts/gen.py", python): True, ("scripts/gen.py", node): False,
                                 ("web/view.ts", python): False, ("web/view.ts", node): True,
                                 ("lib/tool.rb", python): True, ("lib/tool.rb", node): False,
                                 ("main.c", python): True, ("main.c", node): False})
        self.assertEqual([leaf_test_design.asked(["web/view.ts", "scripts/gen.py"], kind) for kind in (python, node)],
                         [True, False])
        self.assertEqual(sorted(entry.name for entry in ecosystems.ECOSYSTEMS.values() if entry.designs),
                         sorted([python, node]))
        # "Where a command runs them": under a pytest command a TypeScript capability is asked where a retained
        # check starts its runner (the command is then that check's), and by nobody where none does.
        checks = [{"name": "suite", "argv": ["python", "-m", "pytest", "tests"], "capabilities": ["py"]},
                  {"name": "cases", "argv": ["node", "node_modules/vitest/vitest.mjs", "run"], "capabilities": ["ts"]}]

        def designed(retained):
            plan = {"selection": {"kept": ["app", "py", "ts"]}, "checks": {"retained": [{"name": name} for name in retained]},
                    "capabilities": [{"id": "app", "files": []}, {"id": "py", "parent": "app", "files": ["pkg/a.py"]},
                                     {"id": "ts", "parent": "app", "files": ["web/view.ts"]}],
                    "manifest": {"checks": checks, "dependency_directories": []}}
            return sorted(execution._asked_by_design(plan)), sorted(execution._own_templates(plan))
        self.assertEqual((designed(["suite", "cases"]), designed(["suite"])), ((["py", "ts"], ["ts"]), (["py"], [])))
        page = Path(__file__).resolve().parents[1] / "docs" / "node-projects.md"
        guide = " ".join(page.read_text(encoding="utf-8").split())
        self.assertNotIn("designs tests only for its leaves of C/C++, Rust and Go source", guide)
        self.assertIn("only tests of that language for a capability whose source is Python alone, or TypeScript or "
                      "JavaScript alone, where a command runs them, and pytest files for one that holds source of "
                      "neither where that command is pytest's", guide)

    def test_a_node_project_without_python_source_is_told_to_prepare_its_node_environment(self):
        # Before, it read Python's step: requirements to review and additions, which a Node environment takes none of.
        node = self.proposal(self.NODE)["next_step"]
        self.assertEqual(node, te.PREPARE_NODE)
        self.assertIn('ecosystem="node"', node)
        for word in ("suggested_requirements", "mode=", "pytest"):
            self.assertNotIn(word, node)
        # A dependency fetched from Git: the call needs the argument that allows it.
        git = self.proposal({**self.NODE, "package.json": json.dumps({"name": "tool", "version": "1.0.0", "dependencies": {
            "left": "github:someone/left#v1"}})})["next_step"]
        self.assertEqual(git, te.PREPARE_NODE + te.GIT_DEPENDENCIES)
        self.assertIn("git_dependencies=true", git)
        # A project no Node environment can be made from is not told to make one.
        refused = self.proposal({**self.NODE, "package.json": json.dumps({"name": "tool", "dependencies": {"a": "file:../outside"}})})
        self.assertIsNone(refused["node"]["environment"])
        self.assertEqual(refused["next_step"], te.NODE_REFUSED)
        # A tree of both: Python's step word for word, and one sentence more for the second environment.
        both = self.proposal({**self.PYTHON, **self.NODE})["next_step"]
        self.assertEqual(both, te.PREPARE_PYTHON + te.ALSO_NODE)
        self.assertIn('once more with ecosystem="node" and another output_dir', both)


class InstallationWordingTests(unittest.TestCase):
    NODE = [{"name": "pack", "argv": ["{npm}", "pack", "{repo}"]}, {"name": "entry", "argv": ["{node}", "-e", "1"]},
            {"name": "install", "argv": ["{npm}", "ci"]}]
    PYTHON = [{"name": "install", "argv": ["{python}", "-m", "pip", "install", "{repo}"]}]

    def test_the_steps_say_whether_a_python_environment_is_made(self):
        self.assertEqual(execution.installation_without_python(self.NODE), ["npm", "node"])
        for checks in (self.PYTHON, [*self.NODE, *self.PYTHON], [], None):
            with self.subTest(checks=checks):
                self.assertIsNone(execution.installation_without_python(checks))
        self.assertEqual(execution.installing_message(self.PYTHON),
                         "Building and checking this candidate in a fresh isolated Python environment.")
        self.assertIn("(npm and node) in a fresh empty directory", execution.installing_message(self.NODE))

    def test_the_controllers_guide_and_the_tools_summary_follow_the_jobs_steps(self):
        import types
        from nanolize import job_tools, prompts
        from nanolize.strategies import controller
        # The guide speaks of a fresh Python environment. A job whose steps start none reads one paragraph more;
        # every other job reads the prompt it always read.
        added = prompts.text("controller.guide.installation_without_python")
        python = {"job": {"installation_checks": 1}}
        self.assertEqual(controller._prompt(python), prompts.text("controller.guide") + "\n" + controller._line(python))
        node = {"job": {"installation_checks": 3, "installation_starts": ["npm", "node"]}}
        self.assertEqual(controller._prompt(node), prompts.text("controller.guide") + "\n" + added + "\n" + controller._line(node))
        self.assertIn("fresh isolated Python environment", prompts.text("controller.guide"))
        # The tool's summary, as a job is told it (before, a job of npm steps read "a fresh isolated Python
        # environment"); the declared summary, and with it every listing made for no job, is as it was.
        check, compare = (next(spec for spec in job_tools.tools() if spec.name == name)
                          for name in ("check_installation", "compare_behavior"))
        of_node = types.SimpleNamespace(config={"installation_checks": self.NODE})
        self.assertEqual(job_tools.summary_for(check, of_node),
                         "Build and check the current worktree with the owner's installation steps (npm and node) in a "
                         "fresh empty directory: no Python environment is made (not_configured without them).")
        self.assertEqual(check.summary, "Build and check the current worktree in a fresh isolated Python environment "
                                        "with the owner's installation checks (not_configured without them).")
        for config in ({"installation_checks": self.PYTHON}, {"installation_checks": [*self.PYTHON, *self.NODE]}, {}):
            with self.subTest(config=config):
                self.assertEqual(job_tools.summary_for(check, types.SimpleNamespace(config=config)), check.summary)
        self.assertEqual(job_tools.summary_for(check), check.summary)
        self.assertEqual(job_tools.summary_for(compare, of_node), compare.summary)
        self.assertEqual({item["name"]: item["summary"] for item in job_tools.catalog()}["check_installation"], check.summary)


class InstallationContextTests(candidates.NextJob, unittest.TestCase):
    def test_a_jobs_context_names_what_its_steps_start_only_where_none_starts_python(self):
        from unittest.mock import patch
        from nanolize.strategies import advice, controller
        self.start(max_attempts=3)
        state = self.job_state()

        def job(checks):
            with patch.dict(state.config, {"installation_checks": checks}), \
                    patch.object(controller, "_seconds_left", return_value=3600):
                return controller._context(state, advice.step(state), 1, 600, None)["job"]
        node = job(InstallationWordingTests.NODE)
        self.assertEqual((node["installation_checks"], node["installation_starts"]), (3, ["npm", "node"]))
        # A job with a Python step, and one without steps: the context it always had, without the key.
        for checks in (InstallationWordingTests.PYTHON, [*InstallationWordingTests.PYTHON, *InstallationWordingTests.NODE], []):
            with self.subTest(checks=checks):
                self.assertNotIn("installation_starts", job(checks))
        self.assertEqual({key: value for key, value in node.items() if key not in ("installation_starts", "installation_checks")},
                         {key: value for key, value in job([]).items() if key != "installation_checks"})


if __name__ == "__main__":
    unittest.main()
