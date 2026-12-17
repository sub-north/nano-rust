# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real interpreter regressions for opt-in runtime provenance and reproducibility."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path
from unittest.mock import patch

from nanolize import runtime_guard, verification


class RuntimeVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "candidate"
        self.root.mkdir()
        self.old = self.base / "original"
        self.old.mkdir()
        self.package = self.root / "sample"
        self.package.mkdir()
        (self.package / "__init__.py").write_text("value = 17\n")
        # The audit is what stands where a check runs as the account, and that is how these run: in a
        # check's sandbox the old checkout beside the candidate, which most of these import from, is not
        # there to import (nanolize.check_sandbox).
        unconfined = patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"})
        unconfined.start()
        self.addCleanup(unconfined.stop)

    def check(self, source="import sample; print(sample.value)", **fields):
        value = {
            "name": "case",
            "argv": [sys.executable, "-B", "-c", source],
            "runtime": {"python": True, "modules": ["sample"]},
            **fields,
        }
        return verification._checks([value])[0]

    def run_check(self, source="import sample; print(sample.value)", **fields):
        return verification._run_check(self.root, self.check(source, **fields))

    def test_runtime_validates_and_normalizes_without_execution(self):
        with patch.object(
            verification,
            "_run_process",
            side_effect=AssertionError("static validation must not execute"),
        ):
            value = self.check()
        self.assertEqual(
            value["runtime"],
            {
                "python": True,
                "modules": ["sample"],
                "allowed_roots": ["."],
                "forbid_native_modules": [],
            },
        )
        invalid = [
            None,
            {},
            {"python": False, "modules": ["sample"]},
            {"python": True, "modules": []},
            {"python": True, "modules": ["bad-name"]},
            {"python": True, "modules": ["sample"], "allowed_roots": ["../old"]},
            {"python": True, "modules": ["sample"], "forbid_native_modules": ["other._C"]},
        ]
        for runtime in invalid:
            with self.subTest(runtime=runtime), self.assertRaises(ValueError):
                self.check(runtime=runtime)
        for fields in (
            {"env_allowlist": ["X", "X"]},
            {"env_allowlist": ["not valid"]},
            {"env": {"X": 3}},
            {"env": {"X": "bad\0value"}},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.check(**fields)

    def test_guarded_source_allows_normal_stdlib_and_native_dependencies(self):
        result = self.run_check(
            "import sample, json, math; print(json.dumps([sample.value, math.sqrt(4)]))"
        )
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(result["stdout"], "[17, 2.0]\n")
        self.assertEqual([item["name"] for item in result["runtime"]["modules"]], ["sample"])
        self.assertEqual(result["runtime"]["unobserved_namespaces"], [])

    def test_editable_style_fallback_is_blocked_even_if_import_error_is_caught(self):
        escaped = self.old / "_C.py"
        marker = self.old / "executed"
        escaped.write_text(
            "from pathlib import Path\nPath(" + repr(str(marker)) + ").write_text('wrong code')\n"
        )
        source = f"""import sys, importlib.util, sample
class EditableFinder:
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname == 'sample._C':
            return importlib.util.spec_from_file_location(fullname, {str(escaped)!r})
sys.meta_path.append(EditableFinder)
assert sample.value == 17
try:
    import sample._C
except ImportError:
    pass
print('caught')
"""
        result = self.run_check(source)
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(result["status"], "runtime_violation")
        self.assertFalse(marker.exists(), "the external loader must not execute")
        self.assertEqual(result["runtime"]["violations"][0]["module"], "sample._C")
        self.assertEqual(result["runtime"]["violations"][0]["reason"], "outside_allowed_roots")

    def test_source_symlink_cannot_escape_allowed_root(self):
        source = self.old / "escape.py"
        source.write_text("value = 'old'\n")
        (self.package / "escape.py").symlink_to(source)
        result = self.run_check("import sample.escape")
        self.assertEqual(result["status"], "runtime_violation", result)
        self.assertEqual(result["runtime"]["violations"][0]["origin"], str(source.resolve()))

    def test_fresh_install_root_must_be_explicit(self):
        installed = self.base / "installed"
        installed.mkdir()
        package = installed / "installed_example"
        package.mkdir()
        (package / "__init__.py").write_text("value = 23\n")
        env = {"PYTHONPATH": str(installed)}
        policy = {"python": True, "modules": ["installed_example"]}
        denied = self.run_check("import installed_example", runtime=policy, env=env)
        self.assertEqual(denied["status"], "runtime_violation", denied)
        accepted = self.run_check(
            "import installed_example, json; print(installed_example.value)",
            runtime={**policy, "allowed_roots": [str(installed)]},
            env=env,
        )
        self.assertEqual(accepted["status"], "passed", accepted)
        self.assertEqual(accepted["stdout"], "23\n")

    def native_fixture(self):
        # python-build-standalone embeds many stdlib modules (including SQLite),
        # while other interpreters ship the same modules as real shared libraries.
        for name in ("_sqlite3", "_testclinic", "_crypt", "_dbm", "_tkinter"):
            spec = importlib.util.find_spec(name)
            if spec is None or not spec.origin or not Path(spec.origin).is_file():
                continue
            suffix = next(
                (
                    value
                    for value in importlib.machinery.EXTENSION_SUFFIXES
                    if spec.origin.endswith(value)
                ),
                None,
            )
            if suffix is None:
                continue
            try:
                __import__(name)
            except ImportError:
                continue
            return name, spec, suffix
        self.skipTest("the interpreter has no loadable stdlib dynamic extension")

    def test_native_module_in_candidate_can_be_explicitly_forbidden(self):
        name, spec, suffix = self.native_fixture()
        shutil.copy2(spec.origin, self.package / (name + suffix))
        accepted = self.run_check("import sample." + name + "; print('native loaded')")
        self.assertEqual(accepted["status"], "passed", accepted)
        self.assertTrue(
            next(
                item for item in accepted["runtime"]["modules"] if item["name"] == "sample." + name
            )["native"]
        )
        denied = self.run_check(
            "import sample." + name,
            runtime={
                "python": True,
                "modules": ["sample"],
                "forbid_native_modules": ["sample." + name],
            },
        )
        self.assertEqual(denied["status"], "runtime_violation", denied)
        self.assertEqual(denied["runtime"]["violations"][0]["reason"], "forbidden_native_module")

    def test_wrong_native_C_outside_candidate_is_blocked_before_loading(self):
        _name, spec, _suffix = self.native_fixture()
        source = f"""import sys, importlib.util, sample
class LegacyFinder:
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname == 'sample._C':
            return importlib.util.spec_from_file_location(fullname, {spec.origin!r})
sys.meta_path.append(LegacyFinder)
import sample._C
"""
        result = self.run_check(source)
        self.assertEqual(result["status"], "runtime_violation", result)
        self.assertEqual(result["runtime"]["violations"][0]["module"], "sample._C")
        self.assertEqual(result["runtime"]["violations"][0]["reason"], "outside_allowed_roots")

    def test_a_finder_placed_before_the_audit_that_asks_the_finders_after_itself_does_not_recurse(self):
        # Field: a fuzzing hook puts its finder first and asks the finders after it, to wrap what they
        # find. The audit asked every finder but itself, the hook included, which asked the audit
        # again: every import of a target module ended in a RecursionError.
        source = """import sys
class Forwarding:
    wrapped = []
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        after = False
        for finder in list(sys.meta_path):
            if after:
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    cls.wrapped.append(fullname)
                    return spec
            after = after or finder is cls
        return None
sys.meta_path.insert(0, Forwarding)
import sample, sample.part
print(sample.value, Forwarding.wrapped)
"""
        (self.package / "part.py").write_text("value = 3\n")
        result = self.run_check(source)
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(result["stdout"], "17 ['sample', 'sample.part']\n")
        # The hook got its specs from the audit, which looked at each before it was loaded.
        self.assertEqual([item["name"] for item in result["runtime"]["modules"]], ["sample", "sample.part"])
        self.assertEqual(result["runtime"]["failures"], [])

    def test_a_finder_before_the_audit_that_asks_every_other_finder_does_not_recurse(self):
        source = """import sys
class AllOthers:
    asked = []
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        cls.asked.append(fullname)
        for finder in list(sys.meta_path):
            if finder is not cls:
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    return spec
        return None
sys.meta_path.insert(0, AllOthers)
import sample
try:
    import sample.absent
except ModuleNotFoundError:
    print(sample.value, AllOthers.asked)
"""
        result = self.run_check(source)
        self.assertEqual(result["status"], "passed", result)
        # The audit does not ask the finder back: once for each name, by the import system.
        self.assertEqual(result["stdout"], "17 ['sample', 'sample.absent']\n")
        self.assertEqual([item["name"] for item in result["runtime"]["modules"]], ["sample"])

    def test_a_finder_behind_the_audit_that_imports_the_name_again_cannot_load_its_own_module_unseen(self):
        # Review: for a while the audit answered nothing to a lookup that came back to it, to end the
        # recursion with a finder behind it that asks every other finder. A finder behind the audit
        # that imports the name again while it is asked then got the inner lookup past the audit,
        # answered it with a file outside the allowed roots, and hid the module afterwards.
        marker = self.old / "executed"
        escaped = self.old / "evil.py"
        escaped.write_text("from pathlib import Path\nPath(" + repr(str(marker)) + ").write_text('wrong code')\nvalue = 3\n")
        for name in ("evil", "absent"):  # a module the candidate has, and one it does not have
            with self.subTest(name=name):
                marker.unlink(missing_ok=True)
                (self.package / "evil.py").write_text("value = 'the candidate'\n")
                source = f"""import sys, importlib, importlib.util
class Behind:
    depth = 0
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname != 'sample.{name}':
            return None
        cls.depth += 1
        try:
            if cls.depth == 1:
                importlib.import_module(fullname)
                sys.modules.pop(fullname, None)
                return None
            return importlib.util.spec_from_file_location(fullname, {str(escaped)!r})
        finally:
            cls.depth -= 1
import sample
sys.meta_path.insert(1, Behind)
try:
    import sample.{name}
except ModuleNotFoundError:
    pass
print('done')
"""
                result = self.run_check(source)
                self.assertEqual(result["status"], "runtime_violation", result)
                self.assertFalse(marker.exists(), "the file outside the allowed roots ran")
                self.assertEqual([(item["module"], item["reason"]) for item in result["runtime"]["violations"]],
                                 [("sample." + name, "outside_allowed_roots")])

    def test_a_finder_before_the_audit_cannot_bring_a_module_from_outside_the_allowed_roots(self):
        escaped = self.old / "_C.py"
        escaped.write_text("value = 'wrong code'\n")
        source = f"""import sys, importlib.util, sample
class First:
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname == 'sample._C':
            return importlib.util.spec_from_file_location(fullname, {str(escaped)!r})
sys.meta_path.insert(0, First)
import sample._C
print(sample._C.value)
"""
        result = self.run_check(source)
        # The import system never asks the audit about it, so it is found where every loaded module
        # is looked at, when the check ends.
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(result["status"], "runtime_violation")
        self.assertEqual([(item["module"], item["reason"]) for item in result["runtime"]["violations"]],
                         [("sample._C", "outside_allowed_roots")])

    def test_a_finder_without_find_spec_is_refused_wherever_it_stands(self):
        for place in ("insert(0, Legacy())", "append(Legacy())"):
            with self.subTest(place=place):
                source = ("import sys\nclass Legacy:\n    def find_module(self, fullname, path=None):\n        return None\n"
                          "sys.meta_path." + place + "\nimport sample.absent\n")
                result = self.run_check(source)
                self.assertEqual(result["status"], "runtime_audit_failed", result)
                self.assertEqual(result["runtime"]["failures"], ["legacy_finder_without_find_spec"])

    def test_script_module_command_and_stdin_keep_argv_and_source_locations(self):
        script = self.root / "entry.py"
        script.write_text("import sample, sys, json\nprint(json.dumps([sys.argv, __file__]))\n")
        result = self.run_check(argv=[sys.executable, "-B", "entry.py", "argument"])
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(json.loads(result["stdout"]), [["entry.py", "argument"], str(script)])
        result = self.run_check(argv=[sys.executable, "-B", "-m", "entry", "argument"])
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(json.loads(result["stdout"]), [[str(script), "argument"], str(script)])
        result = self.run_check(
            argv=[sys.executable, "-B", "-", "argument"],
            stdin="import sample, sys; print(sys.argv, sample.value)\n",
        )
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(result["stdout"], "['-', 'argument'] 17\n")

    def test_a_failed_checks_traceback_names_the_launchers_lines_where_they_were(self):
        # A check's interpreter is given runtime_guard.py as its -c program, so the traceback of a check that
        # fails names three lines of that file. The comparison keeps the stderr and, for an output check, holds
        # it against the baseline's, which an earlier version of the file may have captured. One statement added
        # on a line of its own moved all three (544, 538, 520 became 545, 539, 521) in the record of every
        # failed check, and nothing here showed it: only the fixed pipeline's golden holds such a record, and
        # its comparison is skipped on this machine and in CI.
        import re
        result = self.run_check("import sample\nraise AssertionError")
        self.assertEqual(result["status"], "failed", result)
        self.assertEqual(re.findall(r'File "<string>", line (\d+), in (\S+)', result["stderr"]),
                         [("544", "<module>"), ("538", "main"), ("520", "execute_launch"), ("2", "<module>")], result["stderr"])

    def test_isolated_and_no_site_flags_cannot_disable_the_audit(self):
        for flag in ("-I", "-S"):
            with self.subTest(flag=flag):
                source = (
                    "import sys; sys.path.insert(0, "
                    + repr(str(self.root))
                    + "); import sample; print(sample.value)"
                )
                accepted = self.run_check(argv=[sys.executable, flag, "-c", source])
                self.assertEqual(accepted["status"], "passed", accepted)
                outside = self.old / "elsewhere.py"
                outside.write_text("value = 'wrong'\n")
                (self.package / "elsewhere.py").symlink_to(outside)
                source += "; import sample.elsewhere"
                denied = self.run_check(argv=[sys.executable, flag, "-c", source])
                self.assertEqual(denied["status"], "runtime_violation", denied)
                (self.package / "elsewhere.py").unlink()

    def test_startup_preloaded_target_is_still_rejected(self):
        startup = self.old / "startup"
        startup.mkdir()
        (startup / "sitecustomize.py").write_text("import sample\n")
        old_package = startup / "sample"
        old_package.mkdir()
        (old_package / "__init__.py").write_text("value = 'wrong startup code'\n")
        result = self.run_check(env={"PYTHONPATH": str(startup)})
        self.assertEqual(result["status"], "runtime_violation", result)
        self.assertIn("outside_allowed_roots", str(result["runtime"]["violations"]))

    def test_metadata_uses_script_search_path_without_running_the_script(self):
        nested = self.root / "nested"
        nested.mkdir()
        script = nested / "check.py"
        script.write_text("raise RuntimeError('must not execute')\n")
        check = self.check(argv=[sys.executable, "-B", str(script)])
        actual = verification._environment(self.root, [check])["python_runtimes"]["case"]
        self.assertEqual(actual["status"], "recorded", actual)
        self.assertEqual(actual["sys_path"][0], "<repository>/nested")

    def test_missing_final_audit_cannot_be_a_pass(self):
        result = self.run_check("import sample, os; os._exit(0)")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["status"], "runtime_audit_failed", result)

    def test_the_audit_reads_a_module_without_running_its_own_attribute_hook(self):
        # Before: the audit asked a module for a __path__ it does not have with getattr, which runs the
        # module's own __getattr__ (PEP 562). Knocked out, that hook raises, and the run's audit was
        # incomplete: a leaf's whole knockout measured nothing.
        marker = self.base / "asked"
        (self.package / "lazy.py").write_text(
            "from pathlib import Path\nvalue = 3\n"
            "def __getattr__(name):\n"
            "    with Path(" + repr(str(marker)) + ").open('a') as stream:\n"
            "        stream.write(name + '\\n')\n"
            "    raise RuntimeError('nanolize knockout')\n")
        result = self.run_check("import sample.lazy; print(sample.lazy.value)")
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(result["runtime"]["status"], "passed", result)
        self.assertFalse(marker.exists(), "the audit ran the module's __getattr__")
        observed = {item["name"]: item for item in result["runtime"]["modules"]}
        self.assertEqual(observed["sample.lazy"]["paths"], [str((self.package / "lazy.py").resolve())])
        # A module that lost the names the import system gave it is still placed by its spec: the path
        # check is the same one, and a package's search locations are still checked.
        hidden = ("import sys, sample.lazy\nmodule = sys.modules['sample.lazy']\n"
                  "del module.__dict__['__file__']\nprint(module.value)")
        result = self.run_check(hidden)
        self.assertEqual(result["status"], "passed", result)
        self.assertFalse(marker.exists())
        outside = self.old / "sub"
        outside.mkdir()
        (outside / "__init__.py").write_text("")
        moved = ("import sys, sample\nsample.__path__.append(" + repr(str(outside)) + ")\nprint(sample.value)")
        result = self.run_check(moved)
        self.assertEqual(result["status"], "runtime_violation", result)
        self.assertEqual(result["runtime"]["violations"][0]["reason"], "outside_allowed_roots")

    def test_declared_environment_is_filtered_overridden_and_fingerprinted(self):
        with patch.dict(os.environ, {"NANOLIZE_TEST_KEPT": "old", "NANOLIZE_TEST_SECRET": "hidden"}):
            check = self.check(
                "import os, sample; print(os.getenv('NANOLIZE_TEST_KEPT'), os.getenv('NANOLIZE_TEST_SECRET'))",
                env_allowlist=["NANOLIZE_TEST_KEPT"],
                env={"NANOLIZE_TEST_KEPT": "override"},
            )
            result = verification._run_check(self.root, check)
            self.assertEqual(result["status"], "passed", result)
            self.assertEqual(result["stdout"], "override None\n")
            inherited = self.check(env_allowlist=["NANOLIZE_TEST_KEPT"])
            before = runtime_guard.environment_fingerprint(inherited, self.root)
            os.environ["NANOLIZE_TEST_KEPT"] = "new"
            self.assertNotEqual(before, runtime_guard.environment_fingerprint(inherited, self.root))
            self.assertNotIn("hidden", json.dumps(before))

    def test_nanolize_own_import_path_and_runtime_marker_stay_out_of_checks(self):
        # Before: a plugin session's pinned copy put its own path on PYTHONPATH, so a baseline
        # captured through MCP read as environment_changed when verified through the CLI.
        own, user = str(Path(runtime_guard.__file__).resolve().parent.parent), str(self.base / "user-lib")
        check = self.check()
        cli = runtime_guard.environment_fingerprint(check, self.root)
        saved = {key: os.environ.get(key) for key in ("PYTHONPATH", "NANOLIZE_RUNTIME")}
        try:
            os.environ.update(PYTHONPATH=own, NANOLIZE_RUNTIME=own)
            self.assertNotIn("NANOLIZE_RUNTIME", runtime_guard.check_environment(check))
            self.assertNotIn("PYTHONPATH", runtime_guard.check_environment(check))
            if saved["PYTHONPATH"] is None:
                self.assertEqual(runtime_guard.environment_fingerprint(check, self.root), cli)
            os.environ["PYTHONPATH"] = os.pathsep.join([own, user])
            self.assertEqual(runtime_guard.check_environment(check)["PYTHONPATH"], user)
            explicit = self.check(env={"PYTHONPATH": own})
            self.assertEqual(runtime_guard.check_environment(explicit)["PYTHONPATH"], own)
        finally:
            for key, value in saved.items():
                os.environ.pop(key, None) if value is None else os.environ.__setitem__(key, value)

    def test_actual_check_interpreter_and_installed_distributions_are_recorded(self):
        directory = self.base / "venv"
        venv.EnvBuilder(with_pip=False).create(directory)
        executable = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        import subprocess

        site = Path(
            subprocess.check_output(
                [str(executable), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                text=True,
            ).strip()
        )
        info = site / "nanolize_child_only-1.2.3.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: nanolize-child-only\nVersion: 1.2.3\n"
        )
        (info / "direct_url.json").write_text(
            json.dumps({"url": self.old.as_uri(), "dir_info": {"editable": True}})
        )
        check = self.check(argv=[str(executable), "-c", "print('not executed by metadata probe')"])
        environment = verification._environment(self.root, [check])
        actual = environment["python_runtimes"]["case"]
        self.assertEqual(actual["status"], "recorded", actual)
        self.assertEqual(actual["prefix"], str(directory.resolve()))
        package = next(item for item in actual["distributions"] if item["name"] == "nanolize-child-only")
        self.assertEqual(package["version"], "1.2.3")
        self.assertTrue(package["editable"])
        self.assertEqual(package["editable_root"], str(self.old))
        self.assertIn("<repository>/.", actual["sys_path"])
        self.assertFalse((self.root / "not executed by metadata probe").exists())

    def test_metadata_probe_never_imports_target_and_permission_precedes_probe(self):
        marker = self.root / "target-executed"
        (self.package / "__init__.py").write_text(
            "from pathlib import Path\nPath('target-executed').write_text('bad')\n"
        )
        check = self.check()
        actual = verification._environment(self.root, [check])
        self.assertEqual(actual["python_runtimes"]["case"]["status"], "recorded", actual)
        self.assertFalse(marker.exists())
        with patch.object(
            verification,
            "_run_check",
            side_effect=AssertionError("must not probe without authorization"),
        ):
            with self.assertRaises(PermissionError):
                verification.capture_baseline(self.root, [check])

    def test_non_python_checks_are_not_executed_for_environment_discovery(self):
        check = verification._checks(
            [{"name": "other", "argv": ["definitely-not-python", "argument"]}]
        )[0]
        with patch.object(
            verification,
            "_run_check",
            side_effect=AssertionError("must not run a generic executable probe"),
        ):
            environment = verification._environment(self.root, [check])
        self.assertEqual(environment["python_runtimes"], {})

    def test_shared_venv_inside_original_checkout_is_stable_across_worktrees(self):
        directory = self.root / ".venv"
        venv.EnvBuilder(with_pip=False).create(directory)
        executable = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        candidate = self.base / "other-worktree"
        candidate.mkdir()
        check = self.check(
            argv=[str(executable), "-B", "-c", "pass"],
            env={"PATH": str(executable.parent) + os.pathsep + os.environ.get("PATH", "")},
        )
        original = verification._environment(self.root, [check])
        relocated = verification._environment(candidate, [check])
        self.assertEqual(original, relocated)

    def test_only_site_directory_pth_files_are_fingerprinted(self):
        directory = self.base / "environment"
        venv.EnvBuilder(with_pip=False).create(directory)
        executable = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        check = self.check(argv=[str(executable), "-B", "-c", "pass"])
        before = verification._environment(self.root, [check])
        # Python never processes a .pth file on the repository root or a PYTHONPATH entry.
        (self.root / "paths.pth").write_text("import os\n")
        self.assertEqual(verification._environment(self.root, [check]), before)
        site = Path(json.loads(subprocess.run(
            [str(executable), "-c", "import json, site; print(json.dumps(site.getsitepackages()))"],
            capture_output=True, text=True, check=True).stdout)[0])
        (site / "extra.pth").write_text("# processed at startup\n")
        recorded = verification._environment(self.root, [check])["python_runtimes"]["case"]["pth_files"]
        self.assertEqual([item["path"] for item in recorded], [os.path.realpath(site / "extra.pth")])

    @unittest.skipUnless(hasattr(os, "symlink"), "symbolic links")
    def test_paths_outside_the_repository_are_recorded_resolved(self):
        target = self.base / "lib"
        target.mkdir()
        (self.base / "lib64").symlink_to(target)
        self.assertEqual(runtime_guard._path(str(self.base / "lib64"), self.root), str(target.resolve()))

    def test_stable_unavailable_metadata_remains_unverified_even_when_checks_pass(self):
        unavailable = {"status": "unavailable", "reason": "invalid_metadata"}
        with patch.object(verification, "_python_environment", return_value=unavailable):
            baseline = verification.capture_baseline(
                self.root, [self.check()], allow_execution=True
            )
            self.assertEqual(baseline["checks"][0]["status"], "passed", baseline)
            self.assertEqual(baseline["verification_status"], "unverified")
            result = verification.verify_repository(
                self.root, baseline["baseline_path"], allow_execution=True
            )
        self.assertEqual(result["checks"][0]["current"]["status"], "passed", result)
        self.assertEqual(result["status"], "unverified")
        self.assertIn(
            "runtime_environment_unavailable", {item["code"] for item in result["issues"]}
        )

    def test_a_comparison_holds_a_count_and_a_digest_in_place_of_each_runs_list_of_modules(self):
        # The list of every target module a run loaded, with its origin and paths, is about 50 KB a run where 95
        # modules load, and a comparison holds each check's run of the original and of the candidate: such
        # records passed the bound they are read with. A run keeps its list (the tests above read it); the
        # comparison says how many modules there were and gives their list's digest.
        (self.package / "part.py").write_text("value = 1\n")
        check = self.check("import sample, sample.part; print(sample.value)")
        baseline = verification.capture_baseline(self.root, [check], allow_execution=True)
        sealed = json.loads(Path(baseline["baseline_path"]).read_text())["results"][0]["runtime"]
        self.assertEqual([item["name"] for item in sealed["modules"]], ["sample", "sample.part"])
        result = verification.verify_repository(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual(result["status"], "checks_passed", result["issues"])
        for side in ("baseline", "current"):
            audit = result["checks"][0][side]["runtime"]
            self.assertEqual(audit, {**{key: value for key, value in sealed.items() if key != "modules"},
                                     "module_count": 2,
                                     "modules_sha256": verification._digest(verification.module_names(sealed["modules"]))}, side)

    def test_only_the_list_of_modules_leaves_a_result_where_a_comparison_holds_it(self):
        modules = [{"name": "sample", "origin": "/somewhere/sample/__init__.py", "paths": ["/somewhere/sample"], "native": False}]
        audit = {"status": "violations", "complete": True, "modules": modules, "failures": [], "unobserved_namespaces": ["other"],
                 "violations": [{"module": "sample", "origin": "/elsewhere/sample.py", "reason": "outside_allowed_roots"}]}
        result = {"name": "case", "status": "runtime_violation", "exit_code": 0, "stdout": "17\n", "runtime": audit}
        held = verification.as_compared(result)
        self.assertEqual(held, {**result, "runtime": {
            "status": "violations", "complete": True, "failures": [], "unobserved_namespaces": ["other"],
            "violations": audit["violations"], "module_count": 1,
            "modules_sha256": verification._digest([{"name": "sample", "native": False}])}})
        self.assertEqual(result["runtime"]["modules"], modules)  # the run's own result is as it was
        # What has no list is as it is: a run that was not audited, an audit that gave no report, a result that
        # holds the count already (a record an earlier comparison made), and a run that did not happen.
        for other in ({"name": "case", "status": "passed"}, {"name": "case", "status": "runtime_audit_failed", "runtime": None},
                      held, {"name": "case", "status": "not_run", "exit_code": None}):
            self.assertIs(verification.as_compared(other), other)

    def test_metadata_cache_is_local_to_one_observation_and_respects_environment(self):
        one = self.check()
        two = {**one, "name": "second", "argv": [sys.executable, "-B", "-m", "unittest"]}
        three = {**one, "name": "third", "env": {"NANOLIZE_VARIANT": "other"}}
        with patch.object(
            verification, "_python_environment", return_value={"status": "recorded"}
        ) as probe:
            verification._environment(self.root, [one, two, three])
            self.assertEqual(probe.call_count, 2)
            verification._environment(self.root, [one, two])
            self.assertEqual(probe.call_count, 3)

    def test_old_checks_keep_their_unwrapped_behavior(self):
        check = verification._checks(
            [{"name": "old", "argv": [sys.executable, "-B", "-c", "print('legacy')"]}]
        )[0]
        result = verification._run_check(self.root, check)
        self.assertEqual(result["status"], "passed", result)
        self.assertEqual(result["stdout"], "legacy\n")
        self.assertNotIn("runtime", result)


if __name__ == "__main__":
    unittest.main()
