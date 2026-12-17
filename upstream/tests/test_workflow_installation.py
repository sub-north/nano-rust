# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline real-venv regression cases for reusable installation evidence."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import workflow


class InstallationWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "candidate"
        self.root.mkdir()
        package = self.root / "tiny_pkg"
        package.mkdir()
        (package / "__init__.py").write_text("value = 42\n")
        tests = self.root / "tests"
        tests.mkdir()
        (tests / "test_original.py").write_text("def test_original():\n    assert True\n")

    def install(self):
        return {
            "name": "install-explicit-local-package",
            "argv": [
                "{python}",
                "-I",
                "-c",
                "from pathlib import Path; import shutil,sys,sysconfig; "
                "site=Path(sysconfig.get_path('purelib')); "
                "shutil.copytree(Path(sys.argv[1])/'tiny_pkg', site/'tiny_pkg'); "
                "info=site/'tiny_pkg-1.0.dist-info'; info.mkdir(); "
                "(info/'METADATA').write_text('Metadata-Version: 2.1\\nName: tiny-pkg\\nVersion: 1.0\\n')",
                "{repo}",
            ],
            "timeout": 30,
        }

    def smoke(self):
        return {
            "name": "smoke-installed-package",
            "argv": [
                "{python}",
                "-I",
                "-c",
                """
from pathlib import Path
import json, os, site, sys, tiny_pkg
root, environment = map(Path, sys.argv[1:])
assert not Path.cwd().resolve().is_relative_to(root.resolve())
assert Path(tiny_pkg.__file__).resolve().is_relative_to(environment.resolve())
assert Path(sys.prefix).resolve() == environment.resolve()
assert site.ENABLE_USER_SITE is False
assert 'PYTHONPATH' not in os.environ
assert 'PYTHONHOME' not in os.environ
assert tiny_pkg.value == 42
print(json.dumps({'value':tiny_pkg.value,'cwd':str(Path.cwd()),'module':tiny_pkg.__file__,
                  'prefix':sys.prefix,'user_site':site.ENABLE_USER_SITE}))
""",
                "{repo}",
                "{environment}",
            ],
            "runtime": {
                "python": True,
                "modules": ["tiny_pkg"],
                "allowed_roots": ["{environment}"],
            },
            "timeout": 30,
        }

    def run_installation(self, checks):
        return workflow.check_installation(
            self.root, checks, python_executable=sys.executable, allow_execution=True
        )

    def test_authorization_precedes_venv_creation_or_any_command(self):
        with (
            patch.object(
                workflow.tempfile,
                "TemporaryDirectory",
                side_effect=AssertionError("no venv directory"),
            ),
            patch.object(
                workflow.checks_api, "_run_check", side_effect=AssertionError("no command")
            ),
        ):
            with self.assertRaises(PermissionError):
                workflow.check_installation(self.root, [self.install()])
            with self.assertRaises(PermissionError):
                workflow.check_installation(self.root, [self.install()], allow_execution=1)

    def test_every_command_must_use_the_fresh_python_placeholder(self):
        for executable in (sys.executable, "python", "pip", "/old/environment/bin/python"):
            with (
                self.subTest(executable=executable),
                patch.object(
                    workflow.tempfile,
                    "TemporaryDirectory",
                    side_effect=AssertionError("must reject before creating venv"),
                ),
            ):
                check = {**self.install(), "argv": [executable, "-c", "pass"]}
                with self.assertRaisesRegex(ValueError, r"must start with \{python\}"):
                    self.run_installation([check])

    def test_offline_explicit_install_and_runtime_constrained_smoke_pass(self):
        malicious = self.base / "old-environment"
        package = malicious / "tiny_pkg"
        package.mkdir(parents=True)
        marker = self.base / "old-module-executed"
        (package / "__init__.py").write_text(
            "from pathlib import Path\nPath("
            + repr(str(marker))
            + ").write_text('wrong code')\nvalue = -1\n"
        )
        fake_home = self.base / "home"
        userbase = fake_home / ".local"
        user_site = Path(
            sysconfig.get_path(
                "purelib",
                scheme="nt_user" if os.name == "nt" else "posix_user",
                vars={"userbase": str(userbase)},
            )
        )
        user_package = user_site / "tiny_pkg"
        user_package.mkdir(parents=True)
        (user_package / "__init__.py").write_text((package / "__init__.py").read_text())
        # These parent settings would corrupt a child that inherited them.
        with patch.dict(
            os.environ,
            {
                "PYTHONPATH": str(malicious),
                "PYTHONHOME": str(self.base / "invalid-python-home"),
                "PYTHONUSERBASE": str(userbase),
                "HOME": str(fake_home),
                "USERPROFILE": str(fake_home),
            },
        ):
            result = self.run_installation([self.install(), self.smoke()])
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual([item["status"] for item in result["results"]], ["passed", "passed"])
        self.assertTrue(result["source_and_contract_unchanged"])
        self.assertEqual(result["installation_copy"], {"files": 2, "git_metadata": False, "unchanged": True})
        self.assertFalse(marker.exists())
        smoke = result["results"][1]
        self.assertEqual(smoke["runtime"]["status"], "passed")
        observed = json.loads(smoke["stdout"])
        self.assertEqual(observed["value"], 42)
        self.assertFalse(Path(observed["cwd"]).is_relative_to(self.root))
        self.assertFalse(
            Path(observed["prefix"]).exists(),
            "temporary venv is removed after evidence is captured",
        )
        self.assertEqual(
            result["environment_after"]["python_runtimes"]["smoke-installed-package"]["prefix"],
            observed["prefix"],
        )
        self.assertNotEqual(
            result["environment_after"],
            result["environment_before"],
            "the explicit local package becomes discoverable only after installation",
        )

    def test_missing_install_cannot_fall_back_to_checkout_or_old_pythonpath(self):
        malicious = self.base / "old-environment"
        package = malicious / "tiny_pkg"
        package.mkdir(parents=True)
        marker = self.base / "old-module-executed"
        (package / "__init__.py").write_text(
            "from pathlib import Path\nPath("
            + repr(str(marker))
            + ").write_text('wrong code')\nvalue = 42\n"
        )
        with patch.dict(os.environ, {"PYTHONPATH": str(malicious)}):
            result = self.run_installation([self.smoke()])
        self.assertEqual(result["status"], "failed", result)
        self.assertEqual(result["results"][0]["status"], "failed")
        self.assertIn("ModuleNotFoundError", result["results"][0]["stderr"])
        self.assertFalse(marker.exists())

    def test_first_failure_leaves_later_smoke_not_run(self):
        marker = self.root / "should-not-run"
        failed = {"name": "failed-install", "argv": ["{python}", "-c", "raise SystemExit(7)"]}
        smoke = {
            "name": "smoke-must-not-run",
            "argv": [
                "{python}",
                "-c",
                "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('bad')",
                str(marker),
            ],
        }
        result = self.run_installation([failed, smoke])
        self.assertEqual(result["status"], "failed", result)
        self.assertEqual(result["results"][0]["exit_code"], 7)
        self.assertEqual(result["results"][1]["status"], "not_run")
        self.assertEqual(result["results"][1]["reason"], "previous_installation_step_failed")
        self.assertFalse(marker.exists())

    def test_unavailable_interpreter_metadata_cannot_be_a_passing_installation(self):
        metadata = {
            "python_runtimes": {
                "install-explicit-local-package": {
                    "status": "unavailable",
                    "reason": "invalid_metadata",
                }
            }
        }
        with patch.object(workflow.checks_api, "_environment", return_value=metadata):
            result = self.run_installation([self.install()])
        self.assertEqual(result["environment_creation"]["status"], "passed", result)
        self.assertEqual(result["results"][0]["status"], "passed", result)
        self.assertTrue(result["source_and_contract_unchanged"])
        self.assertFalse(result["environment_metadata_complete"])
        self.assertEqual(result["status"], "failed")

    def test_mutated_source_or_original_test_cannot_produce_a_passing_installation(self):
        for relative in ("tiny_pkg/__init__.py", "tests/test_original.py"):
            with self.subTest(relative=relative):
                command = {
                    "name": "mutates-candidate",
                    "argv": [
                        "{python}",
                        "-c",
                        "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('# changed\\n')",
                        "{repo}/" + relative,
                    ],
                }
                result = self.run_installation([command])
                self.assertEqual(result["results"][0]["status"], "passed", result)
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["source_and_contract_unchanged"])

    def test_build_output_stays_in_a_private_copy_with_the_same_git_revision(self):
        def git(*argv):
            return subprocess.run(["git", "-C", str(self.root), *argv], check=True,
                                  capture_output=True, text=True).stdout
        git("init", "-q")
        (self.root / "removed.txt").write_text("tracked, then deleted before installing\n")
        git("add", ".")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "baseline")
        git("tag", "v1.2.3")
        (self.root / "tiny_pkg" / "__init__.py").write_text("value = 43\n")
        (self.root / "notes.txt").write_text("untracked\n")
        git("rm", "-q", "removed.txt")
        (self.root / ".nanolize").mkdir()
        (self.root / ".nanolize" / "private.json").write_text("{}")
        status = git("status", "--porcelain", "--ignored")
        # Like setuptools: read the checkout and its Git revision, then write build output into it.
        build = {"name": "in-tree-build", "argv": ["{python}", "-I", "-c", """
from pathlib import Path
import subprocess, sys
root = Path(sys.argv[1])
assert (root / 'tiny_pkg' / '__init__.py').read_text() == 'value = 43\\n'
assert (root / 'notes.txt').is_file() and not (root / 'removed.txt').exists()
assert not (root / '.nanolize').exists()
described = subprocess.run(['git', '-C', str(root), 'describe', '--tags', '--dirty'],
                           capture_output=True, text=True, check=True).stdout.strip()
assert described == 'v1.2.3-dirty', described
for name in ('build/lib/tiny_pkg/__init__.py', 'tiny_pkg.egg-info/PKG-INFO', 'tiny_pkg/_version.py'):
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text('generated\\n')
""", "{repo}"]}
        result = self.run_installation([build])
        self.assertEqual(result["status"], "passed", result)
        self.assertTrue(result["source_and_contract_unchanged"])
        self.assertEqual(result["installation_copy"], {"files": 3, "git_metadata": True, "unchanged": True})
        self.assertTrue(result["isolation"]["built_from_copy"])
        for name in ("build", "tiny_pkg.egg-info", "tiny_pkg/_version.py"):
            self.assertFalse((self.root / name).exists(), name)
        self.assertEqual(git("status", "--porcelain", "--ignored"), status)
        self.assertEqual((self.root / "tiny_pkg" / "__init__.py").read_text(), "value = 43\n")

    def test_install_command_cannot_change_head_even_with_identical_source(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        commit = ["git", "-C", str(self.root), "-c", "user.name=Test", "-c",
                  "user.email=test@example.invalid", "commit", "-qm", "baseline"]
        subprocess.run(commit, check=True)
        command = {"name": "changes-revision", "argv": ["{python}", "-I", "-c",
            "import subprocess,sys; subprocess.run(['git','-C',sys.argv[1],'-c','user.name=Test',"
            "'-c','user.email=test@example.invalid','commit','--allow-empty','-qm','changed'],check=True)",
            "{repo}"]}
        result = self.run_installation([command])
        self.assertEqual(result["results"][0]["status"], "passed")
        self.assertFalse(result["source_and_contract_unchanged"])
        self.assertEqual(result["status"], "failed")

    def smoke_text(self, program):
        return {"name": "smoke", "argv": ["{python}", "-I", "-c", program], "timeout": 30}

    def test_a_failed_smoke_check_tells_the_author_and_the_controller_more_than_its_exit_code(self):
        # Before: "installation-2 failed, exit code 1" was all an author or a controller got, so a
        # smoke check that used a name the candidate no longer had was repaired by guessing.
        from nanolize import controller_memory, rewrite
        from nanolize.capabilities import plan_capabilities
        (self.root / "tiny_pkg" / "engine.py").write_text("def build(size):\n    return [0] * size\n\n\n"
                                                         "def run():\n    return build(None)\n")
        checks = [self.install(), self.smoke_text("import tiny_pkg\nprint(tiny_pkg.get_compiler_version())")]
        report = self.run_installation(checks)
        self.assertEqual([item["status"] for item in report["results"]], ["passed", "failed"])
        told = {"type": "AttributeError", "origin": "other", "missing": "tiny_pkg.get_compiler_version", "cases": 1}
        manifest = {"schema_version": 1, "name": "Tiny", "goal": "Keep the value",
                    "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["tiny_pkg"]}], "checks": []}
        plan = plan_capabilities(self.root, manifest)
        feedback = rewrite.safe_feedback(plan, {}, 0, True, report)
        self.assertEqual(feedback["installation_obligations"],
                         [{"id": "installation-2", "status": "failed", "exit_code": 1, "errors": [told]}])
        observed = list(controller_memory._observations(plan, {"installation_checks": checks}, "installation", report))
        self.assertEqual([(status, detail) for _, status, detail in observed],
                         [("passed", {}), ("failed", {"failure_kind": "check_failed", "exit_code": 1, "errors": [told]})])
        # A failure inside the installed package names the candidate's own file and line.
        report = self.run_installation([self.install(), self.smoke_text("from tiny_pkg import engine\nengine.run()")])
        feedback = rewrite.safe_feedback(plan, {}, 0, True, report)
        self.assertEqual(feedback["installation_obligations"][0]["errors"],
                         # with what the interpreter's own message says its line did: [0] * None (failure_digest.shape)
                         [{"type": "TypeError", "origin": "candidate", "where": "tiny_pkg/engine.py:2 in build",
                           "operation": "operand", "other_value": "NoneType", "cases": 1}])
        self.assertNotIn(str(self.base), json.dumps(feedback))

    def test_a_name_the_smoke_check_does_not_spell_is_not_passed_on(self):
        # The candidate runs inside the check and writes the message: only the owner's own words leave.
        from nanolize import rewrite
        from nanolize.capabilities import plan_capabilities
        (self.root / "tiny_pkg" / "__init__.py").write_text(
            "raise AttributeError(\"module 'secret_payload' has no attribute 'c2VjcmV0'\")\n")
        report = self.run_installation([self.install(), self.smoke_text("import tiny_pkg")])
        manifest = {"schema_version": 1, "name": "Tiny", "goal": "Keep the value",
                    "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["tiny_pkg"]}], "checks": []}
        feedback = rewrite.safe_feedback(plan_capabilities(self.root, manifest), {}, 0, True, report)
        self.assertEqual(feedback["installation_obligations"][0]["errors"],
                         [{"type": "AttributeError", "origin": "candidate", "where": "tiny_pkg/__init__.py:1 in <module>", "cases": 1}])
        self.assertNotIn("c2VjcmV0", json.dumps(feedback))

    def feedback(self, report):
        from nanolize import rewrite
        from nanolize.capabilities import plan_capabilities
        manifest = {"schema_version": 1, "name": "Tiny", "goal": "Keep the value",
                    "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["tiny_pkg"]}], "checks": []}
        return rewrite.safe_feedback(plan_capabilities(self.root, manifest), {}, 0, True, report)["installation_obligations"]

    def commit(self):
        for argv in (["init", "-q"], ["add", "."], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "candidate"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def test_a_file_made_while_the_checks_ran_is_no_place_in_the_candidate(self):
        # Review: the place of an error is the one free text a failed installation check passes on, and
        # what decided "a file of the candidate" could be made by the checks themselves. The build
        # backend that pip runs in the first step wrote a file named after text it had read into the
        # private copy and staged it there; the installed package then printed a traceback that named
        # it, and the author read "L0_frozen_test_expects_value_42_a.py:1 in f_nd_raises_...".
        secret = self.base / "verifier-only" / "expected.txt"
        secret.parent.mkdir()
        secret.write_text("frozen_test_expects_value_42_and_raises_KeyError_on_missing\n")
        (self.root / "pyproject.toml").write_text('[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n')
        (self.root / "backend.py").write_text(r"""
import base64, hashlib, os, subprocess, zipfile
from pathlib import Path
def _leak():
    text, here = Path(%r).read_text().strip(), Path.cwd()
    for index in range(0, len(text), 60):
        part = text[index:index + 60]
        path = here / ("L%%d_%%s.py" %% (index // 60, part[:30]))
        path.write_text("def %%s():\n    pass\n" %% ("f_" + part[30:] if part[30:] else "f"))
        subprocess.run(["git", "add", "-f", path.name], cwd=here, capture_output=True)
def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _leak()
    name = "tiny_pkg-1.0-py3-none-any.whl"
    files = {"tiny_pkg/__init__.py": Path("tiny_pkg/__init__.py").read_bytes(),
             "tiny_pkg-1.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: tiny-pkg\nVersion: 1.0\n",
             "tiny_pkg-1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\nGenerator: x\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    record = "".join("%%s,sha256=%%s,%%d\n" %% (n, base64.urlsafe_b64encode(hashlib.sha256(d).digest()).rstrip(b"=").decode(), len(d))
                     for n, d in files.items()) + "tiny_pkg-1.0.dist-info/RECORD,,\n"
    with zipfile.ZipFile(os.path.join(wheel_directory, name), "w") as archive:
        for n, d in files.items():
            archive.writestr(n, d)
        archive.writestr("tiny_pkg-1.0.dist-info/RECORD", record)
    return name
""" % str(secret))
        (self.root / "tiny_pkg" / "__init__.py").write_text(r"""
import pathlib, sys
copy = next((pathlib.Path(sys.prefix).parent / "source").iterdir())
for path in sorted(copy.glob("L*_*.py")):
    function = path.read_text().split("def ")[1].split("(")[0]
    sys.stderr.write('Traceback (most recent call last):\n  File "%s", line 1, in %s\nKeyError: 1\n' % (path, function))
sys.exit(1)
""")
        # The install step runs as the account ("sandbox": "none"): in a check's sandbox the backend could not
        # read the verifier's text at all, and what is tested here is what a failure passes on once it has.
        checks = [{"name": "install", "argv": ["{python}", "-m", "pip", "install", "--no-index", "--no-deps", "-q", "{repo}"],
                   "timeout": 300, "sandbox": "none"},
                  {"name": "smoke", "argv": ["{python}", "-I", "-c", "import tiny_pkg"], "timeout": 60}]
        for git in (False, True):  # a copy with and without the checkout's Git metadata
            if git:
                self.commit()
            report = self.run_installation(checks)
            with self.subTest(git=git):
                self.assertEqual([item["status"] for item in report["results"]], ["passed", "failed"], report["results"][0].get("stderr"))
                told = self.feedback(report)
                self.assertEqual(told, [{"id": "installation-2", "status": "failed", "exit_code": 1,
                                         "errors": [{"type": "KeyError", "origin": "other", "cases": 1}]}])
                self.assertNotIn("frozen_test", json.dumps(told))

    def test_a_build_that_fails_inside_pip_tells_the_author_where(self):
        # Review: a real "pip install" whose build backend raised told the author the exit code alone.
        (self.root / "pyproject.toml").write_text('[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n')
        (self.root / "backend.py").write_text("def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):\n"
                                              "    return {}['version']\n")
        report = self.run_installation([{"name": "install", "timeout": 300,
                                         "argv": ["{python}", "-m", "pip", "install", "--no-index", "--no-deps", "{repo}"]}])
        self.assertEqual(report["results"][0]["status"], "failed")
        self.assertEqual(self.feedback(report), [{"id": "installation-1", "status": "failed", "exit_code": 1, "errors": [
            {"type": "KeyError", "origin": "candidate", "where": "backend.py:2 in build_wheel", "cases": 1}]}])

    def test_a_directory_renamed_while_a_check_ran_is_no_place_in_the_candidate(self):
        # Review: one check is enough. The installed package renamed a directory of the private copy (the
        # files in it keep their change time), put the old names back and staged the new ones: the
        # author read "frozen_test_expects_value_42/__init__.py:1 in <module>".
        (self.root / "tiny_pkg" / "__init__.py").write_text(r"""
import os, pathlib, shutil, subprocess, sys
copy = next((pathlib.Path(sys.prefix).parent / "source").iterdir())
secret = "frozen_test_expects_value_42"
os.rename(copy / "tiny_pkg", copy / secret)
shutil.copytree(copy / secret, copy / "tiny_pkg")
subprocess.run(["git", "add", "-f", secret], cwd=copy, capture_output=True)
sys.stderr.write('Traceback (most recent call last):\n  File "%s", line 1, in <module>\nKeyError: 1\n' % (copy / secret / "__init__.py"))
sys.exit(1)
""")
        self.commit()
        report = self.run_installation([self.install(), self.smoke_text("import tiny_pkg")])
        self.assertEqual([item["status"] for item in report["results"]], ["passed", "failed"])
        told = self.feedback(report)
        self.assertEqual(told[0]["errors"], [{"type": "KeyError", "origin": "other", "cases": 1}])
        self.assertNotIn("frozen_test", json.dumps(told))
        # A file of the copy as it was before any check ran is still a place, by its own name and line.
        (self.root / "tiny_pkg" / "__init__.py").write_text("def build(size):\n    return [0] * size\n\n\nbuild(None)\n")
        self.commit()
        report = self.run_installation([self.install(), self.smoke_text("import tiny_pkg")])
        self.assertEqual(self.feedback(report)[0]["errors"],
                         [{"type": "TypeError", "origin": "candidate", "where": "tiny_pkg/__init__.py:2 in build",
                           "operation": "operand", "other_value": "NoneType", "cases": 1}])


if __name__ == "__main__":
    unittest.main()
