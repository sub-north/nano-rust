# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize.analysis import inspect_repository
from nanolize.repository import collect_snapshot


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, name, text):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p

    def test_inspection_never_executes_target_and_reports_reviewable_evidence(self):
        marker = self.root / "executed"
        code = f"from pathlib import Path\nPath({str(marker)!r}).write_text('bad')\n"
        body = (
            "    total = 0\n"
            + "".join(f"    if value > {n}:\n        total += {n}\n" for n in range(10))
            + "    return total\n"
        )
        self.write(
            "module.py", code + "def first(value):\n" + body + "\ndef second(value):\n" + body
        )
        result = inspect_repository(self.root)
        self.assertFalse(marker.exists())
        kinds = {c["kind"] for c in result["candidates"]}
        self.assertIn("duplicate_body", kinds)
        self.assertIn("complex_function", kinds)
        location = next(c for c in result["candidates"] if c["kind"] == "complex_function")[
            "locations"
        ][0]
        self.assertEqual(location["path"], "module.py")
        self.assertGreater(location["end_line"], location["line"])
        self.assertEqual(result["metrics"]["function_count"], 2)
        json.dumps(result)

    def test_scope_excludes_unrelated_files_and_rejects_escape(self):
        self.write("package/a.py", "def public(a=0):\n    return a\n")
        self.write("other.py", "def other():\n    return 2\n")
        snapshot = collect_snapshot(self.root, "package")
        self.assertEqual(set(snapshot["files"]), {"package/a.py"})
        self.assertIn("public", snapshot["contracts"]["package/a.py"])
        with self.assertRaises(ValueError):
            collect_snapshot(self.root, "../")
        with self.assertRaises(ValueError):
            collect_snapshot(self.root, str(self.root))

    def test_original_tests_dependencies_and_non_python_coverage_are_distinguished(self):
        self.write("src/app.py", "def run():\n    return 1\n")
        self.write("tests/test_app.py", "def test_run():\n    assert True\n")
        self.write("pyproject.toml", '[project]\nname="test"\n')
        self.write("src/app.ts", "export function run() { return 1; }\n")
        snapshot = collect_snapshot(self.root)
        self.assertEqual(snapshot["files"]["tests/test_app.py"]["kind"], "test")
        self.assertEqual(snapshot["files"]["pyproject.toml"]["kind"], "dependency")
        self.assertEqual(snapshot["metrics"]["function_count"], 1)
        report = inspect_repository(self.root)
        self.assertTrue(
            any("Non-Python" in item and ".ts" in item for item in report["limitations"])
        )

    def test_a_metal_shader_is_production_source(self):
        # Field: seven Metal kernels of a real project were classified "other", as a data file is.
        self.write("pkg/kernels/Add.metal", "#include <metal_stdlib>\nkernel void add() {}\n")
        self.write("pkg/kernels/Mul.METAL", "kernel void mul() {}\n")
        self.write("tests/shaders/Check.metal", "kernel void check() {}\n")
        self.write("pkg/kernels/Add.metallib", "compiled\n")
        files = collect_snapshot(self.root)["files"]
        self.assertEqual({name: (entry["kind"], entry.get("lines")) for name, entry in files.items()},
                         {"pkg/kernels/Add.metal": ("source", 2), "pkg/kernels/Mul.METAL": ("source", 1),
                          "tests/shaders/Check.metal": ("test", 1), "pkg/kernels/Add.metallib": ("other", None)})
        self.assertIn("Non-Python source is inventoried only; no semantic analysis: .metal",
                      inspect_repository(self.root)["limitations"])

    def test_a_test_module_the_projects_own_pytest_configuration_collects_is_a_test(self):
        # bidict: microbenchmarks.py holds pytest tests, fixtures and assertions. By its name it was production
        # source and a frozen pytest input at once, and the job stopped when it sealed its contract:
        # "Rewrite checks freeze production implementation as oracle input (microbenchmarks.py)".
        # A file is a test by its path, or because the project's own pytest configuration collects it and it
        # defines a test case pytest collects. Nothing else of what a file holds makes it one: a guess would
        # take a module of the product out of the rewrite.
        from nanolize import failure_digest, rewrite
        from nanolize.capabilities import _source_inventory
        from nanolize.capability_verification import _test_inventory_changes
        from nanolize.code_size import measure_code_size
        self.write("pkg/__init__.py", "from .core import run\n")
        self.write("pkg/core.py", "def run(value):\n    return value\n")
        self.write("microbenchmarks.py", "import pytest\nfrom pkg import run\n\n\n@pytest.fixture\ndef value():\n    return 1\n\n\n"
                                         "def test_run(benchmark, value):\n    assert benchmark(run, value) == 1\n")
        # No runner is imported: the benchmark fixture is all it uses. A unittest case's method is testRun.
        self.write("bench_core.py", "from pkg import run\n\n\ndef test_speed(benchmark):\n    assert benchmark(run, 1) == 1\n")
        self.write("suite.py", "import unittest\nfrom pkg import run\n\n\nclass Cases(unittest.TestCase):\n"
                               "    def testRun(self):\n        self.assertEqual(run(1), 1)\n")
        # Modules of the product, each of which a guess by content took for a test: a suite users subclass, a
        # pytest plugin whose fixture is called test_client, a tool with unittest cases of its own, a console
        # script with a test_connection() helper, and a file the configuration collects that defines no test.
        self.write("pkg/testing.py", "import pytest\nfrom .core import run\n\n\nclass ContractSuite:\n"
                                     "    def test_roundtrip(self):\n        assert run(1) == 1\n")
        self.write("pkg/plugin.py", "import pytest\nfrom .core import run\n\n\n@pytest.fixture\ndef test_client():\n    return run(1)\n")
        self.write("tool.py", "import unittest\n\n\ndef solve(x):\n    return x + 1\n\n\nclass SolveTests(unittest.TestCase):\n"
                              "    def test_solve(self):\n        self.assertEqual(solve(1), 2)\n\n\nif __name__ == '__main__':\n    unittest.main()\n")
        self.write("pkg/cli.py", "from unittest import mock\n\n\ndef test_connection(host):\n    return host\n\n\n"
                                 "def main():\n    return test_connection('x')\n")
        self.write("bench_fixtures.py", "import pytest\n\n\n@pytest.fixture\ndef test_data():\n    return 1\n")
        product = ["pkg/__init__.py", "pkg/core.py", "pkg/testing.py", "pkg/plugin.py", "tool.py", "pkg/cli.py", "bench_fixtures.py"]
        named = ["microbenchmarks.py", "bench_core.py", "suite.py"]

        def kinds(**options):
            return {name: entry["kind"] for name, entry in collect_snapshot(self.root, **options)["files"].items()
                    if name.endswith(".py")}

        # Without a configuration that collects them, every one of them is production, as its name says.
        self.assertEqual(kinds(), dict.fromkeys(product + named, "source"))
        self.write("pytest.ini", "[pytest]\npython_files = test_*.py bench_*.py microbenchmarks.py suite.py\n")
        expected = {**dict.fromkeys(product, "source"), **dict.fromkeys(named, "test")}
        self.assertEqual(kinds(), expected)
        self.assertEqual(kinds(analyze=False), expected)  # the same without the Python analysis
        snapshot = collect_snapshot(self.root)
        inventory = _source_inventory(snapshot)
        self.assertEqual(sorted(inventory), sorted(product))
        self.assertNotIn("microbenchmarks.py", snapshot["contracts"])
        # Not rewritten, frozen, and no part of the size an author has to bring down.
        size = measure_code_size(self.root, snapshot=snapshot)
        self.assertEqual(size["excluded_files"]["microbenchmarks.py"]["category"], "test")
        self.assertNotIn("microbenchmarks.py", size["inventory"])
        record = {"snapshot": snapshot, "checks": [], "verification_inputs": {"benchmarks": {"microbenchmarks.py": "frozen"}}}
        with patch("nanolize.verification._load_baseline", return_value=record):
            protected = rewrite.protected_files(self.root, {"original_baseline_path": "unused"}, inventory)
            self.assertLessEqual(set(named), set(protected))
            # Its name is a test's: the author is not told it.
            self.assertEqual(rewrite.verifier_paths(protected, snapshot["files"]), ["pytest.ini"])
            # The guard still stops a check that freezes production source, and says what makes a file a test.
            record["verification_inputs"] = {"tool": {"tool.py": "frozen"}}
            with self.assertRaisesRegex(ValueError, r"oracle input \(tool.py\).*python_files"):
                rewrite.protected_files(self.root, {"original_baseline_path": "unused"}, inventory)
        # A failure inside such a file is the verifier's, not a place in the author's code.
        self.assertEqual([failure_digest._is_test(self.root, name) for name in ("microbenchmarks.py", "tool.py", "pkg/testing.py")],
                         [True, False, False])
        # The kind is read from the file and the configuration alone, so it is the same in a candidate: no other
        # file's import line changes it, and a module an author writes is not made a test by what it holds.
        self.write("pkg/__init__.py", "from .core import run\nfrom timeit import default_timer as microbenchmarks\nimport suite\n")
        self.write("pkg/extra.py", "import pytest\n\n\nclass ContractSuite:\n    def test_roundtrip(self):\n        pass\n\n\n"
                                   "def test_extra():\n    pass\n")
        candidate = collect_snapshot(self.root)
        self.assertEqual({name: candidate["files"][name]["kind"] for name in named + ["pkg/extra.py"]},
                         {**dict.fromkeys(named, "test"), "pkg/extra.py": "source"})
        self.assertEqual(_test_inventory_changes(snapshot, candidate, {"inventory": inventory}), [])
        # A pattern that takes every Python file names no test module; the first configuration file pytest
        # itself would read decides; a file it lists among its testpaths is collected whatever its name.
        self.write("pytest.ini", "[pytest]\npython_files = *.py\n")
        self.assertEqual(set(kinds().values()), {"source"})
        self.write("pyproject.toml", "[tool.pytest.ini_options]\npython_files = [\"bench_*.py\"]\n")
        self.assertEqual(kinds()["bench_core.py"], "source")  # pytest.ini is read, not pyproject.toml
        (self.root / "pytest.ini").unlink()
        self.assertEqual((kinds()["bench_core.py"], kinds()["suite.py"]), ("test", "source"))
        self.write("pyproject.toml", "[tool.pytest.ini_options]\ntestpaths = [\"tests\", \"suite.py\"]\n")
        self.assertEqual((kinds()["bench_core.py"], kinds()["suite.py"]), ("source", "test"))

    def test_a_notebook_the_projects_pytest_configuration_collects_is_a_test_and_no_configuration(self):
        # tqdm: python_files = tests_*.py tests_*.ipynb, and tests_notebook.ipynb at the root, run under nbval.
        # It was counted as configuration, so an author had to bring its size down, and no candidate held it.
        from nanolize import rewrite
        from nanolize.capabilities import _source_inventory
        from nanolize.code_size import measure_code_size
        notebook = json.dumps({"cells": [{"cell_type": "code", "source": ["assert 1 + 1 == 2"], "outputs": []}],
                               "metadata": {}, "nbformat": 4, "nbformat_minor": 5})
        self.write("pkg/__init__.py", "VALUE = 1\n")
        self.write("tests_notebook.ipynb", notebook)
        self.write("DEMO.ipynb", notebook)

        def kinds():
            snapshot = collect_snapshot(self.root)
            return snapshot, {name: snapshot["files"][name]["kind"] for name in ("tests_notebook.ipynb", "DEMO.ipynb")}

        self.assertEqual(kinds()[1], {"tests_notebook.ipynb": "other", "DEMO.ipynb": "other"})
        self.write("pyproject.toml", '[tool.pytest.ini_options]\npython_files = ["tests_*.py", "tests_*.ipynb"]\n')
        snapshot, found = kinds()
        self.assertEqual(found, {"tests_notebook.ipynb": "test", "DEMO.ipynb": "other"})
        size = measure_code_size(self.root, snapshot=snapshot)
        self.assertEqual(size["excluded_files"]["tests_notebook.ipynb"]["category"], "test")
        self.assertNotIn("tests_notebook.ipynb", size["inventory"])
        self.assertEqual(size["inventory"]["DEMO.ipynb"]["category"], "configuration")  # any other notebook is as before
        inventory = _source_inventory(snapshot)
        record = {"snapshot": snapshot, "checks": [], "verification_inputs": {}}
        with patch("nanolize.verification._load_baseline", return_value=record):
            protected = rewrite.protected_files(self.root, {"original_baseline_path": "unused"}, inventory)
        self.assertIn("tests_notebook.ipynb", protected)  # frozen as the original's, so every candidate holds it
        self.assertNotIn("DEMO.ipynb", protected)
        # Only where the configuration names notebooks: a pattern written for modules, one that takes every
        # notebook and an editor's saved copy make none a test.
        self.write(".ipynb_checkpoints/tests_notebook-checkpoint.ipynb", notebook)
        for patterns in ('["tests_*"]', '["*.ipynb"]', '["tests_*.py"]'):
            self.write("pyproject.toml", "[tool.pytest.ini_options]\npython_files = %s\n" % patterns)
            self.assertEqual(kinds()[1], {"tests_notebook.ipynb": "other", "DEMO.ipynb": "other"}, patterns)
        self.write("pyproject.toml", '[tool.pytest.ini_options]\npython_files = ["tests_*.ipynb"]\n')
        self.assertEqual(collect_snapshot(self.root)["files"][".ipynb_checkpoints/tests_notebook-checkpoint.ipynb"]["kind"], "other")
        # A notebook listed among the testpaths is one too.
        self.write("pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests", "DEMO.ipynb"]\n')
        self.assertEqual(kinds()[1], {"tests_notebook.ipynb": "other", "DEMO.ipynb": "test"})

    def test_symbolic_links_and_generated_state_are_not_read(self):
        external = Path(self.temp.name + "-outside")
        external.write_text('def external():\n    return "not inspected"\n')
        self.addCleanup(lambda: external.unlink(missing_ok=True))
        (self.root / "link.py").symlink_to(external)
        self.write(".nanolize/baselines/private.py", "private state")
        self.write(".nanolize-previous/baselines/private.py", "historical private state")
        self.write(".lma/baselines/private.py", "legacy private state")
        self.write("node_modules/vendor.py", "vendored code")
        snapshot = collect_snapshot(self.root)
        self.assertNotIn("link.py", snapshot["files"])
        self.assertFalse(snapshot["complete"])
        self.assertTrue(any("symbolic link" in w for w in snapshot["warnings"]))
        self.assertFalse(any(".nanolize" in p or ".lma" in p or "node_modules" in p for p in snapshot["files"]))

    def test_a_test_directory_linked_to_another_inside_the_repository_is_part_of_the_snapshot(self):
        # requests: tests/certs/mtls/client/ca and tests/certs/valid/ca are tracked links to the directory
        # tests/certs/expired/ca, and the snapshot was incomplete: "Skipped symbolic link into an excluded or
        # non-file target: tests/certs/mtls/client/ca".
        import os
        from nanolize import verification
        from nanolize.leaf_test_validity import _fingerprint
        from nanolize.repository import fingerprint, write_commit_tree
        self.write("pkg/core.py", "VALUE = 1\n")
        self.write("pkg/data/table.txt", "1\n")
        self.write("tests/certs/expired/ca/root.pem", "PEM\n")
        self.write("tests/test_core.py", "from pkg.core import VALUE\n")
        (self.root / "tests/certs/valid").mkdir()
        os.symlink("../expired/ca", self.root / "tests/certs/valid/ca")
        for git in (False, True):
            with self.subTest(git=git):
                if git:
                    subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
                    subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
                    subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@example.test",
                                    "commit", "--quiet", "-m", "original"], check=True)
                snapshot = collect_snapshot(self.root)
                self.assertEqual((snapshot["complete"], snapshot["warnings"]), (True, []))
                # The link's text is what is frozen; what it leads to is hashed once, where it is.
                self.assertEqual(snapshot["files"]["tests/certs/valid/ca"], {
                    "sha256": fingerprint(b"", "../expired/ca"), "size": 0, "kind": "test", "symlink_target": "../expired/ca"})
                self.assertIn("tests/certs/expired/ca/root.pem", snapshot["files"])
                self.assertNotIn("tests/certs/valid/ca/root.pem", snapshot["files"])
                self.assertEqual(collect_snapshot(self.root, analyze=False)["files"], snapshot["files"])
        # The export that knockouts run in keeps the link, and it is the frozen tree by the snapshot's own fingerprints.
        export = Path(self.temp.name + "-export")
        self.addCleanup(lambda: __import__("shutil").rmtree(export, ignore_errors=True))
        write_commit_tree(self.root, "HEAD", export)
        self.assertEqual(os.readlink(export / "tests/certs/valid/ca"), "../expired/ca")
        self.assertEqual((export / "tests/certs/valid/ca/root.pem").read_text(), "PEM\n")
        self.assertTrue(all(_fingerprint(export / name) == entry["sha256"] for name, entry in snapshot["files"].items()
                            if entry["kind"] in verification.MONITORED_KINDS))
        # Still refused, each with a warning and an incomplete snapshot: a link out of the repository, a test
        # directory linked into production (also into a production directory called test_support: a directory
        # is one of tests by a part of its path, not by a prefix of its name), a link from a package to a
        # directory of test modules (they would be production source by the path the link gives them), a
        # link to what holds it, a link that reaches its directory through another link (only the first
        # would be frozen), and a link to a directory of which the snapshot holds no file (Git ignores
        # it), or not every file (one is excluded).
        outside = Path(self.temp.name + "-certs")
        outside.mkdir()
        self.addCleanup(lambda: __import__("shutil").rmtree(outside, ignore_errors=True))
        self.write("pkg/test_support/rows.py", "ROWS = [1]\n")
        self.write("tests/helpers/rows.py", "ROWS = [2]\n")
        self.write(".gitignore", "tests/generated/\n")
        self.write("tests/generated/big.bin", "generated\n")
        os.symlink("tests/certs/expired", self.root / "alias")
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        self.assertEqual(collect_snapshot(self.root, exclude_paths={"alias"})["warnings"], [])
        excluded = collect_snapshot(self.root, exclude_paths={"alias", "tests/certs/expired/ca/root.pem"})
        self.assertEqual(("tests/certs/valid/ca" in excluded["files"], excluded["complete"]), (False, False))
        for name, target in (("tests/certs/outside", str(outside)), ("tests/data", "../pkg/data"),
                             ("tests/support", "../pkg/test_support"), ("tests/through", "../alias/ca"),
                             ("tests/made", "generated"),
                             ("pkg/shared", "../tests/helpers"), ("tests/certs/expired/loop", "..")):
            with self.subTest(link=name):
                link = self.root / name
                os.symlink(target, link)
                subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
                snapshot = collect_snapshot(self.root, exclude_paths={"alias"})
                self.assertNotIn(name, snapshot["files"])
                self.assertFalse(snapshot["complete"])
                self.assertTrue(any("symbolic link" in warning and name in warning for warning in snapshot["warnings"]),
                                snapshot["warnings"])
                # The same finding as data: which file, and that every reader is stopped by it.
                self.assertEqual([(item["code"], item["path"], item["blocking"]) for item in snapshot["findings"]],
                                 [("external_link" if name == "tests/certs/outside" else "link_target", name, True)])
                link.unlink()
                subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)

    def test_a_link_among_a_checks_inputs_is_fingerprinted_and_its_provenance_proven_by_its_text(self):
        import os
        from nanolize import verification
        from nanolize.leaf_assignment import _blobs, _provenance, _referenced
        self.write("pkg/core.py", "VALUE = 1\n")
        self.write("tests/real/a.txt", "a\n")
        self.write("tests/other/a.txt", "something else\n")
        self.write("tests/test_a.py", "def test_a():\n    assert open('tests/l/a.txt').read() == 'a\\n'\n")
        os.symlink("real", self.root / "tests/l")

        def git(*arguments):
            return subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@example.test",
                                   *arguments], check=True, capture_output=True, text=True).stdout.strip()

        git("init", "--quiet")
        git("add", ".")
        git("commit", "--quiet", "-m", "original")
        upstream = git("rev-parse", "HEAD")
        # requests: a check that names the directory tests among its inputs could not be fingerprinted
        # ("Input directory contains a symlink"), and the error did not say which check's input or why. A
        # link that stays inside the input directory is fingerprinted by its text, like the snapshot's
        # entry for it: what it leads to is fingerprinted where it is, in the same directory.
        first = verification._input_fingerprint(self.root, "tests")
        self.assertEqual((first.get("status"), first["kind"], first["files"]), (None, "directory", 3))
        check = {"name": "a", "argv": ["python", "-m", "pytest", "tests/test_a.py"], "inputs": ["tests"], "capabilities": ["core"],
                 "compare": "exit"}
        blobs = _blobs(self.root, upstream)
        self.assertIn("tests/l", _referenced(self.root, check, check, blobs))
        self.assertEqual(_provenance(self.root, check, check, _referenced(self.root, check, check, blobs), blobs, upstream)
                         ["provenance"], "original_verified")
        # The link is pointed elsewhere after the upstream commit: the input changed, and the role is not proven.
        os.unlink(self.root / "tests/l")
        os.symlink("other", self.root / "tests/l")
        self.assertNotEqual(verification._input_fingerprint(self.root, "tests")["sha256"], first["sha256"])
        proven = _provenance(self.root, check, check, _referenced(self.root, check, check, blobs), blobs, upstream)
        self.assertEqual((proven["provenance"], proven["changed_files"]), ("unknown", ["tests/l"]))
        # A link that leads out of the input directory is not part of what the fingerprint covers: refused,
        # and the error names the check, the input and the link.
        os.unlink(self.root / "tests/l")
        os.symlink("../pkg", self.root / "tests/l")
        unavailable = verification._input_fingerprint(self.root, "tests")
        self.assertEqual(unavailable["status"], "unavailable")
        self.assertIn("tests/l", unavailable["error"])
        with self.assertRaisesRegex(ValueError, r"check a.*tests: .*symlink.*tests/l"):
            verification._verification_inputs(self.root, [check])

    def test_private_namespaces_are_excluded_even_when_tracked(self):
        for directory in (".nanolize", ".nanolize-previous", ".lma"):
            self.write(directory + "/private.py", "SECRET = 1\n")
        self.write("nanolize_plugin/core.py", "PUBLIC = 1\n")
        (self.root / "private_link.py").symlink_to(".nanolize-previous/private.py")
        for git in (False, True):
            with self.subTest(git=git):
                if git:
                    subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
                    subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
                self.assertEqual(set(collect_snapshot(self.root)["files"]), {"nanolize_plugin/core.py"})

    def test_git_ignore_and_unusual_filenames_are_preserved(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.write(".gitignore", "ignored.py\n")
        self.write("ignored.py", 'raise Exception("ignored")\n')
        self.write(" leading.py", "def public():\n    return 1\n")
        self.write("line\nbreak.py", "x=1\n")
        snapshot = collect_snapshot(self.root)
        self.assertIn(" leading.py", snapshot["files"])
        self.assertIn("line\nbreak.py", snapshot["files"])
        self.assertNotIn("ignored.py", snapshot["files"])

    def test_parse_failures_and_limits_cannot_look_complete(self):
        self.write("bad.py", "def broken(\n")
        self.write("large.py", "a = 1\n" * 20)
        with patch("nanolize.repository.MAX_TOTAL_BYTES", 80):
            snapshot = collect_snapshot(self.root)
        self.assertFalse(snapshot["complete"])
        self.assertTrue(any("SyntaxError" in w for w in snapshot["warnings"]))
        self.assertTrue(any("Total byte limit exceeded" in w for w in snapshot["warnings"]))
        # Each is a finding of its own, as data: the file where there is one, and that it is blocking.
        self.assertEqual([(item["code"], item["path"], item["kind"], item["blocking"]) for item in snapshot["findings"]],
                         [("unparsable", "bad.py", "source", True), ("byte_limit", None, None, True)])
        self.assertEqual((snapshot["notes"], snapshot["notes_total"]), ([], 0))

    def test_a_python_file_that_is_no_production_source_and_does_not_parse_is_noted(self):
        # SWE-agent: tests/test_data/data_sources/ctf/pwn/warmup/warmup.py is Python 2. black: tests/data/cases
        # holds files written for a newer Python. Such a file is frozen with the tests by its bytes, which were
        # read; nothing asks for its analysis. Production source that does not parse still stops the snapshot,
        # and so does a test by nothing but its name beside the source, which is production source until it
        # shows an import of a test runner (capabilities._test_file).
        from nanolize.capabilities import _source_inventory
        self.write("pkg/core.py", "VALUE = 1\n")
        self.write("tests/data/python2.py", "print 'old'\n")
        self.write("setup.py", "print 'old'\n")
        snapshot = collect_snapshot(self.root)
        self.assertEqual((snapshot["complete"], snapshot["warnings"]), (True, []))
        self.assertEqual([(item["code"], item["path"], item["kind"], item["blocking"]) for item in snapshot["findings"]],
                         [("unparsable", "setup.py", "dependency", False),
                          ("unparsable", "tests/data/python2.py", "test", False)])
        self.assertEqual(snapshot["notes_total"], 2)
        self.assertEqual(snapshot["notes"], [item["message"] for item in snapshot["findings"]])
        self.assertTrue(all("Python analysis unavailable for " + item["path"] + ": SyntaxError" in item["message"]
                            for item in snapshot["findings"]))
        self.assertIn("tests/data/python2.py", snapshot["files"])  # kept, by its bytes
        self.write("pkg/test_support.py", "print 'old'\n")
        self.write("pkg/broken.py", "def broken(\n")
        snapshot = collect_snapshot(self.root)
        self.assertFalse(snapshot["complete"])
        self.assertEqual(sorted(item["path"] for item in snapshot["findings"] if item["blocking"]),
                         ["pkg/broken.py", "pkg/test_support.py"])
        self.assertEqual(len(snapshot["warnings"]), 2)
        self.assertEqual(snapshot["notes_total"], 2)
        # What blocks is what the production inventory holds: no file of it is only noted.
        self.assertEqual(sorted(set(_source_inventory(snapshot)) & {item["path"] for item in snapshot["findings"]
                                                                    if item["blocking"]}),
                         ["pkg/broken.py", "pkg/test_support.py"])
        # The words that are kept are bounded, the findings and their count are not.
        for number in range(45):
            self.write("tests/data/case%02d.py" % number, "print 'old'\n")
        snapshot = collect_snapshot(self.root)
        self.assertEqual((len(snapshot["notes"]), snapshot["notes_total"]), (40, 47))
        self.assertEqual(sum(not item["blocking"] for item in snapshot["findings"]), 47)

    def test_a_reader_that_knows_what_its_run_uses_is_stopped_only_by_what_it_uses(self):
        # The snapshot's own answer (``complete``) is for a reader that knows nothing of a selection. One that
        # does asks ``blocking`` with its question: a Python file that does not parse, and a link that leads
        # nowhere, stop it only where its run uses the file. Everything else stops every reader.
        import os
        from nanolize.repository import blocking, stops_every_reader
        self.write("pkg/core.py", "VALUE = 1\n")
        self.write("stubs/blocker.py", "def broken(\n")
        os.symlink("nowhere", self.root / "dangling")
        os.symlink(self.temp.name + "-outside", self.root / "pkg/outside.py")
        Path(self.temp.name + "-outside").write_text("x = 1\n")
        self.addCleanup(Path(self.temp.name + "-outside").unlink)
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        snapshot = collect_snapshot(self.root)
        self.assertFalse(snapshot["complete"])
        codes = lambda findings: sorted((item["code"], item["path"]) for item in findings)
        every = [("broken_link", "dangling"), ("external_link", "pkg/outside.py"), ("unparsable", "stubs/blocker.py")]
        self.assertEqual(codes(blocking(snapshot)), every)
        self.assertEqual(codes(blocking(snapshot, lambda finding: True)), every)
        self.assertEqual(codes(blocking(snapshot, lambda finding: finding["path"] == "dangling")),
                         [("broken_link", "dangling"), ("external_link", "pkg/outside.py")])
        self.assertEqual(codes(stops_every_reader(snapshot)), [("external_link", "pkg/outside.py")])
        (self.root / "pkg/outside.py").unlink()
        subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)
        snapshot = collect_snapshot(self.root)
        self.assertEqual((snapshot["complete"], stops_every_reader(snapshot)), (False, []))
        # A file that is listed and gone is no such finding (the tree changed), nor is one that is no file.
        self.write("pkg/gone.py", "x = 1\n")
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        (self.root / "pkg/gone.py").unlink()
        self.assertEqual(codes(stops_every_reader(collect_snapshot(self.root))), [("missing", "pkg/gone.py")])
        # A snapshot of an earlier version recorded no findings, and one that says incomplete and names no
        # finding for it gives nothing to decide by: each is incomplete for every reader.
        earlier = {key: value for key, value in snapshot.items() if key not in {"findings", "notes", "notes_total"}}
        for record in (earlier, {**snapshot, "findings": []}):
            self.assertEqual([(item["code"], item["message"]) for item in blocking(record, lambda finding: False)],
                             [("unrecorded", message) for message in snapshot["warnings"]])
        self.assertEqual(blocking({**earlier, "complete": True, "warnings": []}, lambda finding: False), [])

    def test_typescript_modules_are_source_in_a_tree_that_declares_a_node_package(self):
        # .mts and .cts are to .ts what .mjs and .cjs are to .js. Before, a snapshot took them for neither
        # source nor a test: no capability owned them, no author rewrote them, and the size measure counted
        # them as configuration. The suffix alone does not say it, though (.mts is a camera's video too), so
        # such a file is source where a Node package is declared at or above it and it is text.
        from nanolize.capabilities import source_inventory
        from nanolize.code_size import measure_code_size
        from nanolize.repository import MODULE_SUFFIXES, SOURCE_SUFFIXES, classify, is_source, may_be_production
        self.assertEqual(MODULE_SUFFIXES & SOURCE_SUFFIXES, set())
        self.assertEqual([classify(name) for name in ("src/lib.mts", "src/lib.cts", "src/lib.mjs", "src/lib.test.mts",
                                                      "tests/helper.cts")],
                         ["other", "other", "source", "test", "test"])  # by the path alone, as it was
        self.assertFalse(may_be_production("src/lib.mts"))
        self.write("web/package.json", '{"name": "web"}\n')
        self.write("web/src/lib.mts", "export const answer = (): number => 42;\n")
        self.write("web/src/old.cts", "module.exports = { answer: 42 };\n")
        self.write("web/src/lib.d.mts", "export declare const answer: () => number;\n")
        self.write("web/src/lib.test.mts", "import { answer } from './lib.mjs';\n")
        (self.root / "web/src/clip.mts").write_bytes(b"G\x40\x00\x10\x00" * 400)  # a recording among the modules
        self.write("tools/notes.mts", "export const outside = 1;\n")  # text, with no Node package above it
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        snapshot = collect_snapshot(self.root)
        self.assertTrue(snapshot["complete"], snapshot["warnings"])
        self.assertEqual({name: entry["kind"] for name, entry in snapshot["files"].items()},
                         {"web/package.json": "dependency", "web/src/lib.mts": "source", "web/src/old.cts": "source",
                          "web/src/lib.d.mts": "source", "web/src/lib.test.mts": "test", "web/src/clip.mts": "other",
                          "tools/notes.mts": "other"})
        self.assertEqual(snapshot["files"]["web/src/lib.mts"]["lines"], 1)  # counted as source lines are
        self.assertNotIn("lines", snapshot["files"]["web/src/clip.mts"])
        self.assertTrue(is_source("web/src/lib.mts", snapshot["files"]["web/src/lib.mts"]))
        self.assertFalse(is_source("tools/notes.mts", snapshot["files"]["tools/notes.mts"]))
        self.assertFalse(is_source("web/src/lib.mts"))  # nothing is known of a file no snapshot holds
        self.assertEqual(sorted(source_inventory(self.root)), ["web/src/lib.d.mts", "web/src/lib.mts", "web/src/old.cts"])
        measured = measure_code_size(self.root, snapshot=snapshot)
        categories = {name: entry["category"] for name, entry in measured["inventory"].items()}
        self.assertEqual(categories, {"web/src/lib.mts": "source", "web/src/old.cts": "source",
                                      "web/src/lib.d.mts": "source", "tools/notes.mts": "configuration"})

    def test_a_file_with_a_modules_suffix_in_a_project_without_a_node_package_is_what_it_was(self):
        # A Python project that keeps a camera's clip beside its code: the clip is hashed and never read
        # whole, whatever its size, so it reaches no limit on what a snapshot reads.
        from unittest import mock
        from nanolize import repository
        self.write("pkg/core.py", "VALUE = 1\n")
        self.write("pyproject.toml", '[project]\nname = "tool"\n')
        (self.root / "media").mkdir()
        (self.root / "media/clip.mts").write_bytes(b"G\x40\x00\x10\x00" * 2000)
        self.write("media/notes.mts", "text with a module's suffix\n")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        with mock.patch.object(repository, "MAX_TOTAL_BYTES", 5000):  # less than the clip holds
            snapshot = collect_snapshot(self.root)
        self.assertTrue(snapshot["complete"], snapshot["warnings"])
        self.assertEqual((snapshot["files"]["media/clip.mts"]["kind"], snapshot["files"]["media/notes.mts"]["kind"]),
                         ("other", "other"))
        self.assertEqual(snapshot["metrics"]["source_files"], 1)

    def test_a_python_file_in_an_agent_tools_directory_that_does_not_parse_is_noted(self):
        # A script of a skill is no production source, so one that does not parse stops no reader, whether
        # it is source or a test by its name. Before, the first stopped every reader.
        self.write("pkg/core.py", "VALUE = 1\n")
        self.write(".claude/skills/review/run.py", "def broken(:\n")
        self.write(".claude/skills/review/test_run.py", "def broken(:\n")
        self.write("pkg/broken.py", "def broken(:\n")
        snapshot = collect_snapshot(self.root)
        self.assertEqual(sorted((item["path"], item["blocking"]) for item in snapshot["findings"]
                                if item["code"] == "unparsable"),
                         [(".claude/skills/review/run.py", False), (".claude/skills/review/test_run.py", False),
                          ("pkg/broken.py", True)])

    def test_a_link_between_the_directories_of_agent_tools_is_kept_as_a_link(self):
        # pandas, zod and home-assistant: one agent tool's skills are a link to another's
        # (.claude/skills/<name> -> ../../.agents/skills/<name>, .gemini/skills -> ../.claude/skills/), and a
        # skill holds scripts. A script there is a file that other tools run: no capability owns it and no
        # candidate holds it, so it is no production source, and the link gives no source a second path.
        # Before, such a link made the snapshot incomplete, and no review of the repository started.
        import os
        from nanolize.repository import may_be_production, note_lines, stops_every_reader
        self.write("pkg/core.py", "VALUE = 1\n")
        self.write(".agents/skills/review/SKILL.md", "how to review\n")
        self.write(".agents/skills/review/scripts/check.py", "print('checked')\n")
        self.write(".claude/skills/local/run.sh", "echo run\n")
        (self.root / ".claude/skills").mkdir(parents=True, exist_ok=True)
        os.symlink("../../.agents/skills/review", self.root / ".claude/skills/review")
        (self.root / ".gemini").mkdir()
        os.symlink("../.agents/skills/", self.root / ".gemini/skills")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        snapshot = collect_snapshot(self.root)
        self.assertEqual((snapshot["complete"], snapshot["warnings"]), (True, []))
        self.assertEqual(sorted((item["code"], item["path"], item["blocking"]) for item in snapshot["findings"]),
                         [("linked_directory", ".claude/skills/review", False), ("linked_directory", ".gemini/skills", False)])
        self.assertEqual(snapshot["files"][".claude/skills/review"]["directory"], True)
        self.assertIn(".agents/skills/review/scripts/check.py", snapshot["files"])  # hashed once, where it lies
        self.assertEqual(note_lines(snapshot), [
            "Noted when the original was read, and no reason against it: 2 links to directories without production "
            "source are kept as links (.claude/skills/review, .gemini/skills)."])
        self.assertFalse(may_be_production(".agents/skills/review/scripts/check.py"))
        self.assertTrue(may_be_production("pkg/core.py"))
        # A link that gives such a script a path outside every agent tool's directory still stops: by that
        # path the script would be production source.
        self.write("docs/index.md", "docs\n")
        os.symlink("../.agents/skills", self.root / "docs/skills")
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        self.assertEqual([(item["code"], item["path"]) for item in stops_every_reader(collect_snapshot(self.root))],
                         [("link_target", "docs/skills")])

    def test_a_link_to_a_directory_without_production_source_is_kept_as_a_link(self):
        # SWE-agent: docs/assets/readme_assets is a tracked link to the directory assets/readme_assets, which
        # holds images. The snapshot was incomplete for it. It is one entry now, as a link to a file is: its
        # text is what is frozen, the files it leads to are hashed once, where they are, and a note says so.
        import os
        from nanolize.repository import fingerprint, note_lines
        self.write("pkg/core.py", "VALUE = 1\n")
        self.write("assets/readme_assets/logo.svg", "<svg/>\n")
        self.write("assets/readme_assets/notes.md", "notes\n")
        self.write("docs/index.md", "docs\n")
        os.symlink("../assets/readme_assets", self.root / "docs/readme_assets")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        snapshot = collect_snapshot(self.root)
        self.assertEqual((snapshot["complete"], snapshot["warnings"]), (True, []))
        self.assertEqual(snapshot["files"]["docs/readme_assets"], {
            "sha256": fingerprint(b"", "../assets/readme_assets"), "size": 0, "kind": "other",
            "symlink_target": "../assets/readme_assets", "directory": True})
        self.assertIn("assets/readme_assets/logo.svg", snapshot["files"])
        self.assertNotIn("docs/readme_assets/logo.svg", snapshot["files"])
        self.assertEqual(snapshot["findings"], [{
            "code": "linked_directory", "path": "docs/readme_assets", "kind": "other", "blocking": False,
            "message": "Link to a directory without production source, kept as a link: docs/readme_assets"}])
        self.assertEqual(snapshot["notes"], [snapshot["findings"][0]["message"]])
        self.assertEqual(note_lines(snapshot), [
            "Noted when the original was read, and no reason against it: 1 link to a directory without production "
            "source is kept as a link (docs/readme_assets)."])
        self.assertEqual(collect_snapshot(self.root, analyze=False)["files"], snapshot["files"])
        # The tools a host reads the repository with before any review say it too. Before, only the receipt of
        # the review's start named a note (inventory_notes).
        from nanolize.analysis import inspect_repository
        from nanolize.capabilities import discover_capabilities
        for answer in (inspect_repository(self.root), discover_capabilities(self.root)):
            self.assertEqual((answer["notes"], answer["warnings"], answer["complete"]), (note_lines(snapshot), [], True))
        # A link from a package to a directory of test data is one too: nothing there is production source,
        # where it lies or by the path the link gives it.
        self.write("tests/certs/root.pem", "PEM\n")
        os.symlink("../tests/certs", self.root / "pkg/certs")
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        snapshot = collect_snapshot(self.root)
        self.assertTrue(snapshot["complete"], snapshot["warnings"])
        self.assertEqual(snapshot["files"]["pkg/certs"]["directory"], True)
        (self.root / "pkg/certs").unlink()
        # Refused as before, each with a warning and an incomplete snapshot: a link into production source,
        # a link whose own name is source or a dependency file's, a link that leads there through another
        # link, a link to a directory that holds it, a link to a directory with a file left out, a link to
        # a directory under one that is never inspected, and such a link in a tree Git does not list.
        self.write("pkg/sub/module.py", "VALUE = 2\n")
        self.write("vendor/data/table.txt", "1\n")
        os.symlink("assets", self.root / "alias")
        subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)
        for name, target in (("docs/code", "../pkg/sub"), ("docs/assets.py", "../assets/readme_assets"),
                             ("docs/requirements.txt", "../assets/readme_assets"),
                             ("docs/through", "../alias/readme_assets"), ("assets/readme_assets/loop", ".."),
                             ("docs/vendored", "../vendor/data")):
            with self.subTest(link=name):
                os.symlink(target, self.root / name)
                subprocess.run(["git", "-C", str(self.root), "add", "-f", "."], check=True)
                snapshot = collect_snapshot(self.root)
                self.assertNotIn(name, snapshot["files"])
                self.assertFalse(snapshot["complete"])
                self.assertIn(("link_target", name, True),
                              [(item["code"], item["path"], item["blocking"]) for item in snapshot["findings"]])
                (self.root / name).unlink()
                subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)
        left_out = collect_snapshot(self.root, exclude_paths={"assets/readme_assets/notes.md"})
        self.assertEqual(("docs/readme_assets" in left_out["files"], left_out["complete"]), (False, False))
        plain = Path(self.temp.name + "-plain")
        self.addCleanup(lambda: __import__("shutil").rmtree(plain, ignore_errors=True))
        __import__("shutil").copytree(self.root, plain, symlinks=True, ignore=lambda *_: [".git"])
        walked = collect_snapshot(plain)
        self.assertEqual(("docs/readme_assets" in walked["files"], walked["complete"]), (False, False))
        self.assertIn(("directory_link", "docs/readme_assets", True),
                      [(item["code"], item["path"], item["blocking"]) for item in walked["findings"]])

    def test_a_file_larger_than_two_mebibytes_is_in_a_complete_snapshot(self):
        (self.root / "ext").mkdir()
        (self.root / "ext" / "logo.ai").write_bytes(b"\0" * (2 * 1024 * 1024 + 37344))  # requests' logo size
        snapshot = collect_snapshot(self.root, analyze=False)
        self.assertTrue(snapshot["complete"], snapshot["warnings"])
        self.assertEqual(snapshot["files"]["ext/logo.ai"]["size"], 2 * 1024 * 1024 + 37344)

    def test_total_byte_limit_names_the_total_the_limit_and_the_largest_files(self):
        self.write("a.py", "a" * 30)
        self.write("big/b.py", "b" * 50)
        self.write("c.py", "c" * 10)
        self.write("media/clip.mp4", "m" * 500)
        with patch("nanolize.repository.MAX_TOTAL_BYTES", 60):
            snapshot = collect_snapshot(self.root, analyze=False)
        self.assertFalse(snapshot["complete"])
        # The total and the count are of the files the limit is about; the file that was only hashed is no part.
        self.assertEqual(snapshot["warnings"], [
            "Total byte limit exceeded: 90 bytes of source, test and dependency files in scope, limit 60; 1 of 3 "
            "such files not read; largest: big/b.py (50 bytes), a.py (30 bytes), c.py (10 bytes); narrow --scope "
            "to complete inspection"])
        self.assertEqual([(item["code"], item["path"], item["blocking"]) for item in snapshot["findings"]],
                         [("byte_limit", None, True)])
        self.assertEqual(set(snapshot["files"]), {"a.py", "c.py", "media/clip.mp4"})

    def test_a_commit_is_written_without_its_files_being_held_whole(self):
        # Review A-7: the export a knockout runs in was written from one answer of Git that held every file
        # of the commit (537 MiB for one 256 MB video, and several exports are written at once). It is now
        # read in batches, and a file larger than a batch is written by Git into its place.
        import os
        import tracemalloc
        from nanolize import repository
        from nanolize.repository import write_commit_tree
        block = 1024 * 1024
        media = bytes(range(256)) * (6 * 4096)  # 6 MiB
        self.write("pkg/core.py", "VALUE = 1\n")
        (self.root / "pkg" / "run.sh").write_text("#!/bin/sh\n")
        (self.root / "pkg" / "run.sh").chmod(0o755)
        (self.root / "assets").mkdir()
        (self.root / "assets" / "demo.mp4").write_bytes(media)
        for index in range(3):  # three files that do not fit one batch together
            (self.root / "assets" / ("part%d.bin" % index)).write_bytes(bytes([index]) * (block * 6 // 10))
        (self.root / "assets" / "empty.bin").write_bytes(b"")
        os.symlink("demo.mp4", self.root / "assets" / "latest.mp4")
        self.write("zz/last.txt", "the last file\n")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@example.test",
                        "commit", "--quiet", "-m", "original"], check=True)
        export = Path(self.temp.name + "-export")
        self.addCleanup(lambda: __import__("shutil").rmtree(export, ignore_errors=True))
        with patch.object(repository, "BATCH_BYTES", block), \
                patch.object(repository, "run_git", wraps=repository.run_git) as ran:
            tracemalloc.start()
            try:
                write_commit_tree(self.root, "HEAD", export)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        self.assertLess(peak, 4 * block, peak)  # of 7.8 MiB in the commit
        # One listing, the video by itself, and the other files in three batches, in the tree's order.
        self.assertEqual([call.args[1:3] for call in ran.call_args_list],
                         [("ls-tree", "-r"), ("cat-file", "blob"), ("cat-file", "--batch"), ("cat-file", "--batch"),
                          ("cat-file", "--batch")])
        names = sorted(path.relative_to(export).as_posix() for path in export.rglob("*") if not path.is_dir())
        self.assertEqual(names, sorted(path.relative_to(self.root).as_posix() for path in self.root.rglob("*")
                                       if not path.is_dir() and ".git" not in path.parts))
        for name in names:
            if name != "assets/latest.mp4":
                self.assertEqual((export / name).read_bytes(), (self.root / name).read_bytes(), name)
                self.assertEqual((export / name).stat().st_mode & 0o777, 0o755 if name == "pkg/run.sh" else 0o644, name)
        self.assertEqual(os.readlink(export / "assets" / "latest.mp4"), "demo.mp4")
        # With the batch a commit of this size fits in, the same tree is written from one answer.
        whole = Path(self.temp.name + "-whole")
        self.addCleanup(lambda: __import__("shutil").rmtree(whole, ignore_errors=True))
        with patch.object(repository, "run_git", wraps=repository.run_git) as ran:
            write_commit_tree(self.root, "HEAD", whole)
        self.assertEqual([call.args[1:3] for call in ran.call_args_list], [("ls-tree", "-r"), ("cat-file", "--batch")])
        self.assertEqual({name: (whole / name).read_bytes() for name in names if name != "assets/latest.mp4"},
                         {name: (export / name).read_bytes() for name in names if name != "assets/latest.mp4"})

    def test_files_that_are_only_hashed_do_not_count_against_the_byte_limit(self):
        # llm-awq: a snapshot of 190 MB, most of it demo images and videos, left 89 files unread at the
        # 128 MiB limit, production source among them (files are read in path order). A file that is neither
        # source, a test nor a dependency file is hashed as it is read and counts nothing, so every file
        # stays in the snapshot, with the fingerprint a file read whole has.
        import os
        from nanolize import repository
        from nanolize.repository import fingerprint
        media = bytes(range(256)) * 5000  # larger than one block of the reading, and no text
        (self.root / "assets").mkdir()
        (self.root / "assets" / "demo.mp4").write_bytes(media)
        (self.root / "assets" / "empty.bin").write_bytes(b"")
        os.symlink("demo.mp4", self.root / "assets" / "latest.mp4")
        self.write("zz/core.py", "VALUE = 1\n")
        self.write("notebooks/tests_demo.ipynb", "{}\n")
        self.write("pytest.ini", "[pytest]\npython_files = tests_*.py tests_*.ipynb\n")
        with patch("nanolize.repository.MAX_TOTAL_BYTES", 100), \
                patch("nanolize.repository.fingerprint", wraps=fingerprint) as whole:
            snapshot = collect_snapshot(self.root)
        self.assertEqual((snapshot["complete"], snapshot["warnings"], snapshot["findings"]), (True, [], []))
        self.assertEqual(snapshot["files"]["assets/demo.mp4"],
                         {"sha256": fingerprint(media), "size": len(media), "kind": "other"})
        self.assertEqual(snapshot["files"]["assets/empty.bin"], {"sha256": fingerprint(b""), "size": 0, "kind": "other"})
        self.assertEqual(snapshot["files"]["assets/latest.mp4"], {
            "sha256": fingerprint(media, "demo.mp4"), "size": len(media), "kind": "other", "symlink_target": "demo.mp4"})
        self.assertEqual(snapshot["files"]["zz/core.py"]["kind"], "source")  # read, after 2.5 MB of media
        # A notebook the project's pytest collects is a test by its name, which needs none of its bytes.
        self.assertEqual(snapshot["files"]["notebooks/tests_demo.ipynb"]["kind"], "test")
        # No file that is only hashed was held whole: the whole-file fingerprint was asked of the others alone.
        self.assertEqual(sorted(len(call.args[0]) for call in whole.call_args_list),
                         sorted(len((self.root / name).read_bytes()) for name in ("pytest.ini", "zz/core.py")))
        # One that grows while it is hashed is reported like one that grows while it is read.
        grown = repository._hashed(__import__("io").BytesIO(b"x" * 10), None, 4)
        self.assertGreater(grown[0], 4)

    def test_nested_functions_do_not_inflate_parent_complexity(self):
        self.write(
            "nested.py",
            "def outer():\n    def inner(x):\n        if x:\n            return 1\n        return 2\n    return inner\n",
        )
        snapshot = collect_snapshot(self.root)
        functions = {f["name"]: f for f in snapshot["analysis"]["nested.py"]["functions"]}
        self.assertEqual(functions["outer"]["branches"], 0)
        self.assertEqual(functions["outer.<locals>.inner"]["branches"], 1)

    def test_relative_internal_import_cycle_is_a_candidate(self):
        self.write("pkg/__init__.py", "")
        self.write("pkg/a.py", "from .b import b\ndef a():\n    return b()\n")
        self.write("pkg/b.py", "from .a import a\ndef b():\n    return a()\n")
        report = inspect_repository(self.root)
        group = next(c for c in report["candidates"] if c["kind"] == "import_cycle")
        self.assertEqual({x["path"] for x in group["locations"]}, {"pkg/a.py", "pkg/b.py"})

    def test_cli_inspection_is_real_json_and_matches_core(self):
        self.write("app.py", "def value():\n    return 0\n")
        completed = subprocess.run(
            [sys.executable, "-m", "nanolize", "inspect", str(self.root), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(completed.stdout)
        self.assertEqual(result["metrics"], inspect_repository(self.root)["metrics"])
        self.assertEqual(completed.stderr, "")
        failed = subprocess.run(
            [sys.executable, "-m", "nanolize", "inspect", str(self.root), "--limit", "0", "--json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(failed.returncode, 2)
        self.assertIn("error", json.loads(failed.stdout))


if __name__ == "__main__":
    unittest.main()
