# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test-environment proposal is static; preparation is authorized, isolated and recorded, runs in
the background, and takes additions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import test_environment as te
from nanolize.execution_backends import FileLocksUnsupported, machine, process_identity

ROOT = Path(__file__).resolve().parents[1]


def in_process(output, identifier, env):
    """Stands in for the detached worker: the preparation runs in the test's process, where its
    parts can be replaced, and has ended when the claim returns."""
    te._work(output, identifier)


class Installer:
    """Stands in for pip where it would install or remove something (no network): it prints what
    an installer prints and each step ends as the test says. Making the venv stays real."""

    def __init__(self, *outcomes, seconds=1.0, during=None, lines=("Collecting demo", "Successfully installed demo-1.0")):
        self.outcomes, self.seconds, self.during, self.lines = list(outcomes), seconds, during, lines
        self.calls, self.real = [], te._run

    def __call__(self, argv, cwd, log, deadline, env, started=None):
        if "pip" not in argv:
            return self.real(argv, cwd, log, deadline, env, started)
        self.calls.append({"argv": argv, "remaining": deadline - time.monotonic()})
        log.write(("\n".join(self.lines) + "\n").encode())
        if self.during:
            self.during()
        status = self.outcomes.pop(0) if self.outcomes else "passed"
        return {"argv": argv, "status": status, "exit_code": {"passed": 0, "failed": 1}.get(status),
                "duration_seconds": self.seconds}

PYPROJECT = '''
[project]
name = "demo-pkg"
requires-python = ">=3.8"
dependencies = ["requests>=2", 'colorama; platform_system == "Windows"']

[project.optional-dependencies]
test = ["pytest"]
docs = ["sphinx"]

[dependency-groups]
test = ["hypothesis", {include-group = "lint"}]
lint = ["ruff"]

[tool.tox]
legacy_tox_ini = """
[core]
deps =
    pytest-timeout
[testenv]
deps =
    {[core]deps}
    numpy
    tf: tensorflow
    -r requirements-test.txt
commands =
    {envpython} -m pytest -k "not slow"
"""
'''


class TestEnvironmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "repo"
        (self.root / "demo_pkg").mkdir(parents=True)
        (self.root / "demo_pkg" / "__init__.py").write_text("VALUE = 1\n")
        (self.root / "tests").mkdir()
        (self.root / "tests" / "__init__.py").write_text("")
        (self.root / "pyproject.toml").write_text(PYPROJECT)
        (self.root / "requirements-test.txt").write_text("pandas\n-e .\n# comment\n")
        marker = self.base / "setup-ran"
        (self.root / "setup.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
        self.marker = marker
        for argv in [["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "init"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def test_proposal_reads_declared_requirements_without_executing(self):
        proposal = te.propose_test_environment(self.root)
        self.assertEqual(proposal["project"], {"name": "demo-pkg", "requires_python": ">=3.8", "import_names": ["demo_pkg"]})
        for requirement in ("requests>=2", "pytest", "hypothesis", "ruff", "pytest-timeout", "numpy", "pandas"):
            self.assertIn(requirement, proposal["suggested_requirements"])
        self.assertNotIn("sphinx", proposal["suggested_requirements"])
        self.assertIn("extra:docs", proposal["other_groups"])
        self.assertEqual(proposal["conditional_dependencies"][0]["requirement"], "tensorflow")
        self.assertNotIn("tensorflow", proposal["suggested_requirements"])
        self.assertEqual([item["command"] for item in proposal["test_commands"]], ['{envpython} -m pytest -k "not slow"'])
        self.assertTrue(any("-e ." in note for note in proposal["notes"]))
        self.assertTrue(any("setup.py was not executed" in note for note in proposal["notes"]))
        # Before: "drop ... heavy optional frameworks unless the selected checks need them", which on a
        # repository without tests left out what the project itself needs to run.
        self.assertIn("keep what the project needs to run", proposal["next_step"])
        self.assertNotIn("heavy", proposal["next_step"])
        self.assertIn('mode="add"', proposal["next_step"])
        self.assertFalse(self.marker.exists())
        self.assertEqual(subprocess.run(["git", "status", "--porcelain"], cwd=self.root, capture_output=True,
                                        text=True, check=True).stdout, "")

    def prepare(self, output, requirements=None, installer=None, **more):
        """A preparation in the test's process, with pip replaced (Installer)."""
        with patch.object(te, "_launch", in_process), patch.object(te, "_run", installer or Installer()):
            return te.prepare_test_environment(self.root, output, requirements, allow_execution=True, **more)

    def test_a_repository_that_declares_no_test_dependency_is_given_pytest(self):
        # A repository without tests declares none. The environment made from the proposal then had no pytest,
        # and the tests a job designs for such a repository are pytest files: none of them could run.
        declared = te.propose_test_environment(self.root)
        self.assertEqual(declared["suggested_requirements"].count("pytest"), 1)  # its own, once
        self.assertFalse(any("pytest was added" in note for note in declared["notes"]))
        bare = self.base / "bare"
        (bare / "tool").mkdir(parents=True)
        (bare / "tool" / "__init__.py").write_text("VALUE = 1\n")
        (bare / "pyproject.toml").write_text('[project]\nname = "tool"\ndependencies = ["requests>=2"]\n')
        proposal = te.propose_test_environment(bare)
        self.assertEqual((proposal["test_dependencies"], proposal["suggested_requirements"]), ([], ["requests>=2", "pytest"]))
        self.assertEqual([note for note in proposal["notes"] if "pytest" in note], [
            "No test dependency is declared: pytest was added to suggested_requirements. The tests a job designs "
            "are pytest files, and the command that runs one of them (the first retained pytest check, or "
            "check_validation test_template) starts pytest with the environment's interpreter."])
        # No project file at all: the same.
        (bare / "pyproject.toml").unlink()
        self.assertEqual(te.propose_test_environment(bare)["suggested_requirements"], ["pytest"])
        # A runtime dependency that brings pytest already (the project is a plugin of it): nothing is added.
        (bare / "pyproject.toml").write_text('[project]\nname = "tool"\ndependencies = ["pytest-xdist>=3"]\n')
        proposal = te.propose_test_environment(bare)
        self.assertEqual((proposal["suggested_requirements"], [note for note in proposal["notes"] if "pytest" in note]),
                         (["pytest-xdist>=3"], []))
        # What is suggested is a requirement the preparation accepts.
        self.assertIsNone(te._unsafe_reason(te.PYTEST, "tool"))

    def test_only_named_or_remote_requirements_are_accepted(self):
        # An option is no requirement, as before: a package index is named by its own parameters
        # (test_a_package_index_is_named_by_a_parameter_and_recorded), and no other option reaches pip.
        accepted = ["pytest", "dask[delayed]", "numpy>=1.20,<3", "numpy (>=1.0)", 'colorama; platform_system == "Windows"',
                    "git+https://github.com/casperdcl/nbval", "nbval @ git+https://github.com/casperdcl/nbval",
                    "git+ssh://git@github.com/org/dep", "git+https://github.com/org/dep@main#subdirectory=python",
                    "dep @ https://host.example/dep-1.0-py3-none-any.whl#sha256=0a1b ; python_version >= '3.9'"]
        refused = {".": "local_path", "-e .": "pip_option", "--index-url=https://x": "pip_option",
                   "--extra-index-url https://x": "pip_option", "--find-links=/tmp/wheels": "pip_option",
                   "../other": "local_path", "/abs/pkg.whl": "local_path", ".[test]": "local_path",
                   "pkg @ file:///tmp/x": "local_path", "demo_pkg>=1": "target_project_itself",
                   "Demo.Pkg": "target_project_itself", "a b c": "unrecognized_requirement", "x\ny": "invalid_text",
                   # A reference is kept in the receipt, its steps, the preparation's record and the lock file:
                   # no place for a secret (before, only an index URL was refused one).
                   "https://user:tok@host.example/p.whl": "credentials_in_url",
                   "pkg @ https://user:tok@host.example/p.whl": "credentials_in_url",
                   "git+https://ghp_token@github.com/org/dep": "credentials_in_url",
                   "git+ssh://git:secret@github.com/org/dep": "credentials_in_url",
                   "pkg @ https://host.example/p.whl?X-Signature=0a1b": "query_in_url",
                   "https://host.example/p.whl?token=0a1b": "query_in_url"}
        for value in accepted:
            self.assertIsNone(te._unsafe_reason(value, "demo-pkg"), value)
        for value, reason in refused.items():
            self.assertEqual(te._unsafe_reason(value, "demo-pkg"), reason, value)

    def test_preparation_needs_authorization_and_refuses_before_creating_anything(self):
        output = self.base / "env"
        with self.assertRaises(PermissionError):
            te.prepare_test_environment(self.root, output, [])
        invalid = [
            dict(output_dir=self.root / "env", requirements=[]),
            dict(output_dir=output, requirements=["."]),
            dict(output_dir=output, requirements=["demo-pkg"]),
            dict(output_dir=output, requirements="pytest"),
            dict(output_dir=output, requirements=[], timeout=0),
            dict(output_dir=output, requirements=[], timeout=te.MAX_TIMEOUT + 1),
            dict(output_dir=output, requirements=[], wait=-1),
            dict(output_dir=output, requirements=[], mode="replace"),
            dict(output_dir=output, requirements=[], index_url="http://plain.example/simple"),
            dict(output_dir=output, requirements=[], extra_index_urls="https://one.example/simple"),
            dict(output_dir=output, requirements=[], extra_index_urls=["https://user:secret@one.example/simple"]),
            dict(output_dir=output, requirements=["pytest"], mode="add"),  # nothing there to add to
            dict(output_dir=output, requirements=[], mode="status"),
        ]
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                te.prepare_test_environment(self.root, allow_execution=True, **item)
        pyproject = self.root / "pyproject.toml"
        pyproject.write_text(pyproject.read_text().replace('">=3.8"', '">=99"'))
        with self.assertRaisesRegex(ValueError, "requires-python"):
            te.prepare_test_environment(self.root, output, [], allow_execution=True)
        self.assertFalse(output.exists())
        self.assertFalse((self.root / "env").exists())
        (self.base / "taken").mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            te.prepare_test_environment(self.root, self.base / "taken", [], allow_execution=True)

    def test_no_mode_writes_into_the_repository(self):
        # A status call closes a preparation whose worker is gone: it takes the directory's lock and writes its
        # records. Before, mode "status" did not ask where the directory lies, so records in the checkout (data
        # of the repository, which anybody may have written) were rewritten there and a lock file was left.
        inside = self.root / "env"
        inside.mkdir()
        lost = {"schema_version": 1, "id": "env-000000000000", "round": 0, "request": {"mode": "create"},
                "status": "running", "step": "starting", "claimed_at": "2026-01-01T00:00:00+00:00", "claimed_epoch": 0}
        (inside / te.STATUS).write_text(json.dumps(lost))
        (inside / te.RECEIPT).write_text(json.dumps({"schema_version": 1, "operation": "test_environment", "status": "running"}))
        (self.base / "link").symlink_to(inside)
        before = {item.name: item.read_text() for item in inside.iterdir()}
        for output in (inside, self.base / "link", self.root):
            for arguments in (dict(mode="status"), dict(mode="add", requirements=["pytest"], allow_execution=True),
                              dict(mode="create", requirements=[], allow_execution=True)):
                with self.subTest(output=output, arguments=arguments), \
                        self.assertRaisesRegex(ValueError, "outside the target repository"):
                    te.prepare_test_environment(self.root, output, **arguments)
        self.assertEqual({item.name: item.read_text() for item in inside.iterdir()}, before)

    def test_offline_environment_is_isolated_recorded_and_leaves_the_repository(self):
        # The one test whose preparation runs in the detached worker, as a call's does. A call that does
        # not wait gets the preparation's id and its progress, mode "status" follows it without an
        # authorization, and the same call again gets the same preparation and its receipt.
        output = self.base / "env"
        first = te.prepare_test_environment(self.root, output, [], allow_execution=True, timeout=300, wait=0)
        self.assertIn(first["status"], ("running", "ready"), first)
        self.assertRegex(first["id"], r"^env-[0-9a-f]{12}$")
        seen, limit = first, time.monotonic() + 280
        while seen["status"] == "running" and time.monotonic() < limit:
            self.assertEqual((seen["id"], seen["mode"], seen["operation"]), (first["id"], "create", "test_environment"))
            time.sleep(0.2)
            seen = te.prepare_test_environment(self.root, output, mode="status")
        receipt = te.prepare_test_environment(self.root, output, [], allow_execution=True, timeout=300)
        self.assertEqual(receipt, seen)
        self.assertEqual(receipt["status"], "ready", receipt)
        self.assertEqual((receipt["id"], receipt["additions"], receipt["time_limit_seconds"]), (first["id"], 0, 300))
        self.assertEqual([(step["name"], step["round"], step["status"]) for step in receipt["steps"]],
                         [("create_venv", 0, "passed")])
        self.assertEqual(receipt["accelerators"], {"status": "read", "frameworks": [], "cuda_distributions": [],
                                                   "cuda_distribution_count": 0, "device_probed": False})
        self.assertEqual(receipt["indexes"], [])
        state = json.loads((output / te.STATUS).read_text())
        self.assertEqual((state["status"], state["step"], state["id"]), ("ready", "finished", first["id"]))
        self.assertNotIn("installer", state)
        environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        told = subprocess.run([sys.executable, "-m", "nanolize", "env-prepare", str(self.root), "--output", str(output),
                               "--mode", "status", "--json"], capture_output=True, text=True, env=environment, timeout=60)
        self.assertEqual((told.returncode, json.loads(told.stdout)["id"]), (0, first["id"]), told.stderr)
        with self.assertRaisesRegex(ValueError, "already exists"):  # other arguments: no second preparation there
            te.prepare_test_environment(self.root, output, ["pytest"], allow_execution=True, timeout=300)
        self.assertTrue(Path(receipt["python"]).is_file())
        self.assertEqual(receipt["requires_python_check"], "satisfied")
        self.assertEqual(receipt["isolation"]["importable_outside_checkout"], [])
        self.assertTrue(receipt["repository_unchanged"])
        lock = Path(receipt["lock_path"]).read_text()
        self.assertIn("pip==", lock)
        self.assertEqual(json.loads((output / "nanolize-environment.json").read_text())["status"], "ready")
        self.assertTrue((output / "nanolize-environment.log").is_file())
        probe = subprocess.run([receipt["python"], "-I", "-c", "import demo_pkg"], cwd=self.base, capture_output=True)
        self.assertNotEqual(probe.returncode, 0)
        self.assertFalse(self.marker.exists())

    def test_a_target_still_importable_from_the_environment_is_a_failure(self):
        leaked = {"demo_pkg": "/env/site-packages/demo_pkg/__init__.py"}
        with patch.object(te, "_visible_modules", return_value=leaked), patch.object(te, "_launch", in_process):
            receipt = te.prepare_test_environment(self.root, self.base / "env", [], allow_execution=True, timeout=300)
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["reason"], "target_importable_in_environment")
        self.assertIn("remove_target_project", [step["name"] for step in receipt["steps"]])
        self.assertEqual(receipt["isolation"]["importable_outside_checkout"], ["demo_pkg"])

    def test_cli_proposal_matches_the_core_operation(self):
        environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        result = subprocess.run([sys.executable, "-m", "nanolize", "env-propose", str(self.root), "--json"],
                                capture_output=True, text=True, env=environment, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["suggested_requirements"],
                         te.propose_test_environment(self.root)["suggested_requirements"])


    def test_a_failed_isolation_probe_is_reported_as_such_and_removes_nothing(self):
        root = self.base / "probe-repo"
        (root / "demo_pkg").mkdir(parents=True)
        (root / "demo_pkg" / "__init__.py").write_text("VALUE = 1\n")
        (root / "pyproject.toml").write_text('[project]\nname = "demo-pkg"\n')
        for argv in [["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "init"]]:
            subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
        root = root.resolve()
        with patch.object(te, "_visible_modules", side_effect=RuntimeError("probe broke")), \
                patch.object(te, "_launch", in_process):
            receipt = te.prepare_test_environment(root, self.base / "probe-env", [], allow_execution=True, timeout=300)
        self.assertEqual((receipt["status"], receipt["reason"]), ("failed", "isolation_probe_failed"))
        self.assertTrue(receipt["isolation"]["probe_failed"])
        self.assertEqual(receipt["isolation"]["importable_outside_checkout"], [])
        self.assertNotIn("remove_target_project", [step["name"] for step in receipt["steps"]])
        self.assertEqual(receipt["repository"], str(root))

    def test_a_package_index_is_named_by_a_parameter_and_recorded(self):
        accepted = ["https://download.pytorch.org/whl/cu124", "https://pypi.org/simple/", "https://mirror.example:8443/simple",
                    "https://pkgs.dev.azure.com/org/_packaging/feed/pypi/simple/", "https://devpi.example/root/pypi/+simple/",
                    "https://[::1]:8443/simple", "https://mirror.example/whl/torch%2Bcu124/"]
        refused = {"http://mirror.example/simple": "not_https", "file:///srv/wheels": "not_https", "/srv/wheels": "not_https",
                   "git+https://example.org/x": "not_https", "--trusted-host": "not_https",
                   "https://user:secret@mirror.example/simple": "credentials_in_url",
                   "https://token@mirror.example/simple": "credentials_in_url",
                   "https://mirror.example/simple?token=secret": "query_or_fragment",
                   "https://mirror.example/simple#x": "query_or_fragment", "https:///simple": "no_host",
                   "https://mirror.example:port/simple": "invalid_url", "https://mirror.example/a b": "invalid_text",
                   "https://mirror.example/\x07": "invalid_text", "": "invalid_text", 7: "not_text",
                   # The lock file names the index, and pip reads it as a requirements file: it would expand the
                   # variable from the environment of whoever reinstalls, join the next line, or fail on the quote.
                   "https://mirror.example/${GITHUB_TOKEN}/simple": "unsafe_character",
                   "https://mirror.example/simple\\": "unsafe_character", "https://mirror.example/it's": "unsafe_character"}
        for value in accepted:
            self.assertIsNone(te._index_reason(value), value)
        for value, reason in refused.items():
            self.assertEqual(te._index_reason(value), reason, value)
        request = {"index_url": "https://download.pytorch.org/whl/cu124", "extra_index_urls": ["https://pypi.org/simple"]}
        self.assertEqual(te._index_options(request), ["--index-url", "https://download.pytorch.org/whl/cu124",
                                                      "--extra-index-url", "https://pypi.org/simple"])
        self.assertEqual(te._index_options({"index_url": None, "extra_index_urls": []}), [])
        # What the server's environment adds is recorded without its credentials; a configuration file by its path.
        inherited = {"PIP_INDEX_URL": "https://bot:secret@mirror.example:8443/simple?t=1",
                     "PIP_EXTRA_INDEX_URL": "https://a.example/simple https://u:p@b.example/simple",
                     "PIP_CONFIG_FILE": "/etc/pip-owner.conf"}
        self.assertEqual(te._index_record({"index_url": None, "extra_index_urls": []}, inherited), {
            "index_url": None, "extra_index_urls": [], "pip_default_index": False,
            "server_environment": {"PIP_INDEX_URL": "https://mirror.example:8443/simple",
                                   "PIP_EXTRA_INDEX_URL": "https://a.example/simple https://b.example/simple",
                                   "PIP_CONFIG_FILE": "/etc/pip-owner.conf"}})
        self.assertEqual(te._index_record(request, {}), {**request, "server_environment": {}, "pip_default_index": False})
        self.assertTrue(te._index_record({"index_url": None, "extra_index_urls": ["https://a.example/simple"]},
                                         {})["pip_default_index"])
        # The receipt's indexes: of every install step the primary index that pip used and the additional ones.
        # Before: nothing for pip's own default, and a PIP_INDEX_URL beside the caller's index that replaced it.
        steps = [{"index": te._index_record(dict(index_url=named, extra_index_urls=extra), server)} for named, extra, server in (
            (None, [], {}), (None, ["https://a.example/simple"], {}),
            ("https://used.example/simple", [], {"PIP_INDEX_URL": "https://overridden.example/simple",
                                                 "PIP_EXTRA_INDEX_URL": "https://b.example/simple"}),
            (None, [], {"PIP_INDEX_URL": "https://bot:secret@server.example/simple"}))] + [{"name": "create_venv"}]
        self.assertEqual(te._named_indexes(steps), [
            te.PIP_DEFAULT_INDEX, "https://a.example/simple", "https://used.example/simple", "https://b.example/simple",
            "https://server.example/simple"])
        self.assertEqual(te._named_indexes(steps, own_only=True), ["https://a.example/simple", "https://used.example/simple"])

    def test_a_preparation_runs_in_the_background_and_the_same_call_names_the_same_one(self):
        output, launched = self.base / "env", []
        arguments = dict(requirements=["pytest"], allow_execution=True, timeout=300, wait=0,
                         index_url="https://download.example/whl/cu124")
        with patch.object(te, "_launch", lambda *call: launched.append(call)):
            first = te.prepare_test_environment(self.root, output, **arguments)
            again = te.prepare_test_environment(self.root, output, **arguments)
            told = te.prepare_test_environment(self.root, output, mode="status")  # no authorization: it starts nothing
            for other in ({"requirements": ["pytest", "numpy"]}, {"index_url": None}, {"timeout": 600}):
                with self.assertRaisesRegex(ValueError, "already exists"):
                    te.prepare_test_environment(self.root, output, **{**arguments, **other})
            with self.assertRaisesRegex(ValueError, "Another preparation of this environment is running"):
                te.prepare_test_environment(self.root, output, ["numpy"], allow_execution=True, mode="add")
        self.assertEqual(len(launched), 1)  # never a second preparation
        self.assertEqual((first["status"], first["step"], first["mode"], first["log_tail"]), ("running", "starting", "create", []))
        self.assertEqual(first["allowed_seconds"], 300)  # what its installer is given
        for answer in (again, told):
            self.assertEqual({key: answer[key] for key in ("id", "status", "step", "output_dir", "log_path")},
                             {key: first[key] for key in ("id", "status", "step", "output_dir", "log_path")})
        self.assertIn("same arguments", first["next_step"])
        # From its claim on the directory says which repository it belongs to (what reset reads), with nothing installed.
        claimed = json.loads((output / te.STATUS).read_text())["claimed_at"]
        self.assertEqual(json.loads((output / te.RECEIPT).read_text()),
                         {"schema_version": 1, "operation": "test_environment", "created_at": claimed, "id": first["id"],
                          "status": "running", "repository": str(self.root.resolve())})
        self.assertEqual(launched[0][:2], (output, first["id"]))
        self.assertNotIn("PYTHONPATH", launched[0][2])  # what an installer may see of the caller's environment
        # The worker, here in the test's process: while its installer runs a call gets the step and its last lines.
        during = []
        noisy = ["line %d" % index for index in range(60)] + ["x" * 1000, "wrote /srv/cache/pip/wheel.whl \x1b[0m", "last line"]
        installer = Installer(lines=noisy, during=lambda: during.append(
            te.prepare_test_environment(self.root, output, **arguments)))
        with patch.object(te, "_run", installer):
            te._work(output, first["id"])
            te._work(output, first["id"])  # a second worker for a preparation that has ended does nothing
            done = te.prepare_test_environment(self.root, output, **arguments)
        (progress,) = during
        self.assertEqual((progress["status"], progress["id"], progress["step"]), ("running", first["id"], "install_requirements"))
        self.assertEqual(len(progress["log_tail"]), te.TAIL_LINES)
        self.assertEqual(progress["log_tail"][-3:], ["x" * (te.TAIL_LINE - 1) + "…", "wrote /srv/cache/pip/wheel.whl [0m", "last line"])
        self.assertGreaterEqual(progress["elapsed_seconds"], 0)
        self.assertEqual((done["status"], done["id"]), ("ready", first["id"]), done)
        self.assertNotIn("log_tail", done)
        (call,) = installer.calls  # one install, with the index as pip's own option before the requirements
        self.assertEqual(call["argv"][1:], ["-m", "pip", "install", "--progress-bar", "off", "--index-url",
                                            "https://download.example/whl/cu124", "pytest"])
        self.assertLessEqual(call["remaining"], 300)
        install = done["steps"][1]
        self.assertEqual((install["name"], install["round"], install["requirements"], install["index"]),
                         ("install_requirements", 0, ["pytest"],
                          {"index_url": "https://download.example/whl/cu124", "extra_index_urls": [],
                           "server_environment": install["index"]["server_environment"], "pip_default_index": False}))
        self.assertEqual(done["indexes"][0], "https://download.example/whl/cu124")
        lock = Path(done["lock_path"]).read_text().splitlines()  # the index a caller named, then the packages
        self.assertEqual((lock[0][:1], lock[1][:1], lock[2]), ("#", "#", "--extra-index-url https://download.example/whl/cu124"))
        self.assertTrue(all("==" in line for line in lock[3:]) and "pip==" in " ".join(lock[3:]), lock)
        self.assertEqual(done["package_count"], len(lock) - 3)

    def test_a_preparation_whose_worker_is_gone_is_closed_and_its_installer_stopped(self):
        # No worker ever put its name on the record: after LAUNCH_SECONDS the preparation is lost.
        output = self.base / "never"
        with patch.object(te, "_launch", lambda *call: None), patch.object(te, "LAUNCH_SECONDS", -1):
            receipt = te.prepare_test_environment(self.root, output, [], allow_execution=True, wait=0)
            self.assertEqual((receipt["status"], receipt["reason"], receipt["repository"], receipt["log_tail"]),
                             ("failed", "preparation_interrupted", str(self.root.resolve()), []))
            self.assertEqual(te.prepare_test_environment(self.root, output, [], allow_execution=True)["id"], receipt["id"])
            te._work(output, receipt["id"])  # a worker that comes up late leaves a closed preparation alone
            self.assertFalse((output / "bin").exists())
        with self.assertRaisesRegex(ValueError, "never created"):
            te.prepare_test_environment(self.root, output, ["pytest"], allow_execution=True, mode="add")
        # A worker that was killed while its installer ran: the installer is stopped before the record says failed.
        output = self.base / "killed"
        with patch.object(te, "_launch", lambda *call: None):
            first = te.prepare_test_environment(self.root, output, [], allow_execution=True, wait=0)
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        worker = process_identity(gone.pid) or {"pid": gone.pid, "start": "1", "uid": os.getuid()}
        gone.wait()
        installer = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], start_new_session=True)
        self.addCleanup(lambda: (installer.kill(), installer.wait()))
        state = json.loads((output / te.STATUS).read_text())
        (output / te.STATUS).write_text(json.dumps({**state, "worker": worker, "installer": process_identity(installer.pid)}))
        told = te.prepare_test_environment(self.root, output, mode="status")
        self.assertEqual((told["status"], told["reason"], told["id"]), ("failed", "preparation_interrupted", first["id"]))
        self.assertIsNotNone(installer.wait(timeout=30))
        self.assertNotIn("installer", json.loads((output / te.STATUS).read_text()))
        # A call without authorization stopped a process: the tool's declared effects say that it may.
        from nanolize.operations import OPERATIONS
        self.assertIn("stop_owned_process", OPERATIONS["prepare_test_environment"]["effects"])
        # A worker that cannot be started leaves no preparation that nobody runs.
        output = self.base / "unstarted"
        with patch.object(te, "_launch", side_effect=OSError("no process")), self.assertRaises(OSError):
            te.prepare_test_environment(self.root, output, [], allow_execution=True, wait=0)
        self.assertEqual(te.prepare_test_environment(self.root, output, mode="status")["reason"], "worker_not_started")

    def test_a_stop_that_lands_while_the_worker_records_its_installer_ends_the_installer(self):
        # The worker is told the installer it has just started and records it (its identity, then a save of
        # the record on the environment's filesystem). A stop raises in the worker wherever it is (_stopped).
        # Before, that step stood outside the try that ends the installer: the stop left the installer
        # running, in a session of its own, and the worker then closed the record without it.
        seen = []

        def recording(process):
            seen.append(process)
            raise SystemExit(143)  # what _stopped raises for SIGTERM, here while the record is saved
        with open(self.base / "log", "ab", buffering=0) as log, self.assertRaises(SystemExit) as stopped:
            try:
                te._run([sys.executable, "-c", "import time; time.sleep(120)"], str(self.base), log,
                        time.monotonic() + 120, dict(os.environ), recording)
            finally:
                ended = seen[0].poll() is not None  # reaped: _run killed its group and waited for it
                if not ended:
                    seen[0].kill(), seen[0].wait()  # the test's own child
        self.assertEqual(stopped.exception.code, 143)
        self.assertTrue(ended, "the installer was left running")
        self.assertLess(seen[0].returncode, 0)  # ended by the signal _run sent, not by itself

    def test_a_worker_that_is_asked_to_stop_ends_its_installer_and_closes_the_preparation(self):
        # What `nanolize stop` sends the worker it finds by its command line (stop.WORKERS). Before, the worker
        # died of the signal and its installer, which runs in a session of its own, went on installing.
        import signal
        fake = self.base / "python-stand-in"  # answers the version probe, and "makes the venv" for five minutes
        fake.write_text('#!/bin/sh\ncase "$*" in *"-m venv"*) exec sleep 300;; *) echo "[3, 11, 0]";; esac\n')
        fake.chmod(0o755)
        output = self.base / "env"
        first = te.prepare_test_environment(self.root, output, [], python=str(fake), allow_execution=True, wait=0)
        self.assertEqual(first["status"], "running", first)
        state, limit = {}, time.monotonic() + 120
        while not state.get("installer") and time.monotonic() < limit:  # the worker has started its installer
            time.sleep(0.1)
            state = json.loads((output / te.STATUS).read_text())
        worker, installer = state["worker"], state["installer"]
        self.assertEqual(te.prepare_test_environment(self.root, output, mode="status")["step"], "create_venv")
        from nanolize.execution_backends import process_matches
        self.assertTrue(process_matches(worker) and process_matches(installer))
        os.kill(worker["pid"], signal.SIGTERM)  # the worker this test started, and no other process
        limit = time.monotonic() + 60
        while (process_matches(worker) or process_matches(installer)) and time.monotonic() < limit:
            time.sleep(0.1)
        self.assertFalse(process_matches(installer))  # no installation goes on
        self.assertFalse(process_matches(worker))
        told = te.prepare_test_environment(self.root, output, mode="status")
        self.assertEqual((told["status"], told["reason"], told["id"]), ("failed", "preparation_interrupted", first["id"]))
        self.assertNotIn("error", told)  # an interruption, not an error of the preparation
        self.assertNotIn("installer", json.loads((output / te.STATUS).read_text()))

    def test_a_call_that_cannot_see_the_worker_leaves_a_running_preparation_alone(self):
        # The directory is on storage that two machines share. Before, a status call on the machine the worker
        # does not run on found no process of its identity and wrote the preparation failed, the caller that
        # waited was told so and an addition was refused, while the worker went on and ended "ready".
        output = self.base / "env"
        with patch.object(te, "_launch", lambda *call: None):
            first = te.prepare_test_environment(self.root, output, [], allow_execution=True, wait=0)
        state = json.loads((output / te.STATUS).read_text())
        self.assertEqual(state["machine"], machine())  # where it was claimed, and so where its worker runs
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        worker = process_identity(gone.pid) or {"pid": gone.pid, "start": "1", "uid": os.getuid()}
        gone.wait()
        local = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], start_new_session=True)
        self.addCleanup(lambda: (local.kill(), local.wait()))
        other = {**state, "worker": worker, "installer": process_identity(local.pid),
                 "machine": {**state["machine"], "host": "node-b"}}
        (output / te.STATUS).write_text(json.dumps(other))
        told = te.prepare_test_environment(self.root, output, mode="status")
        self.assertEqual((told["status"], told["id"]), ("running", first["id"]), told)
        self.assertIn("another machine or in another process namespace (host node-b)", told["next_step"])
        self.assertEqual(json.loads((output / te.STATUS).read_text()), other)
        with self.assertRaisesRegex(ValueError, "Another preparation of this environment is running"):
            te.prepare_test_environment(self.root, output, ["pytest"], allow_execution=True, mode="add")
        # Long after its installer's limit nothing of it can run any more: then any reader closes it, and
        # stops no process, since the installer the record names is one of the other machine's table.
        with patch.object(te, "ELSEWHERE_SECONDS", -10 ** 7):
            told = te.prepare_test_environment(self.root, output, mode="status")
        self.assertEqual((told["status"], told["reason"]), ("failed", "preparation_interrupted"))
        self.assertIsNone(local.poll())

    def test_a_directory_without_file_locks_is_refused_before_anything_is_created(self):
        # The worker and every later call take the directory's lock. On a mount without file locks the worker
        # ended at its first line, the call answered "running", and thirty seconds later every call raised
        # beside a receipt that said "running" for ever. (The creation of earlier versions took no lock.)
        def no_locks(stream, operation, path):  # what flock gives on such a mount, as execution_backends raises it
            raise FileLocksUnsupported(38, "no file locks here")
        output, launched = self.base / "shared" / "env", []
        with patch("nanolize.execution_backends._flock", no_locks), \
                patch.object(te, "_launch", lambda *call: launched.append(call)), \
                self.assertRaisesRegex(ValueError, "has no file locks .*choose an output_dir on a filesystem with file locks"):
            te.prepare_test_environment(self.root, output, [], allow_execution=True, wait=0)
        self.assertEqual((launched, list((self.base / "shared").iterdir())), ([], []))  # no worker, nothing left

    def test_requirements_are_added_to_an_environment_and_every_step_is_recorded(self):
        output = self.base / "env"
        created = self.prepare(output, [], timeout=300)
        self.assertEqual(created["status"], "ready", created)
        # An environment that an earlier nanolize created: its receipt has none of the new fields, and no record beside it.
        old = {key: value for key, value in created.items()
               if key not in ("id", "additions", "indexes", "time_limit_seconds", "installation_duration_seconds", "accelerators")}
        old["steps"] = [{key: value for key, value in step.items() if key != "round"} for step in old["steps"]]
        (output / te.RECEIPT).write_text(json.dumps(old))
        (output / te.STATUS).unlink()
        self.assertEqual(te.prepare_test_environment(self.root, output, mode="status"), old)
        # What a wheel of a CUDA build leaves in the environment, as an installer would have put it there.
        site = next((output / "lib").glob("python*/site-packages"))
        (site / "torch-2.5.1+cu124.dist-info").mkdir()
        (site / "torch-2.5.1+cu124.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: torch\nVersion: 2.5.1+cu124\n")
        arguments = dict(mode="add", index_url="https://download.example/whl/cu124",
                         extra_index_urls=["https://pypi.org/simple", "https://download.example/whl/cu124"])
        installer, probes = Installer(), []
        visible = te._visible_modules
        with patch.object(te, "_visible_modules", lambda *call: probes.append(call) or visible(*call)), \
                patch.object(te, "MAX_ADDITIONS", 10):
            added = self.prepare(output, [" torch==2.5.1 ", "numpy"], installer, **arguments)
            again = self.prepare(output, [" torch==2.5.1 ", "numpy"], installer, **arguments)
            self.assertEqual(again, added)
            self.assertEqual((len(installer.calls), len(probes)), (1, 1))  # one install, and the isolation check after it
            self.assertEqual(installer.calls[0]["argv"][3:], [
                "install", "--progress-bar", "off", "--index-url", "https://download.example/whl/cu124",
                "--extra-index-url", "https://pypi.org/simple", "--extra-index-url", "https://download.example/whl/cu124",
                "torch==2.5.1", "numpy"])
            self.assertEqual(installer.calls[0]["argv"][0], created["python"])
            self.assertEqual((added["status"], added["additions"], added["requirements"], added["created_at"]),
                             ("ready", 1, ["torch==2.5.1", "numpy"], created["created_at"]), added)
            self.assertNotEqual(added["id"], created["id"])
            self.assertIn("updated_at", added)
            self.assertEqual(added["time_limit_seconds"], te.DEFAULT_TIMEOUT)  # an old receipt names no limit of its own
            self.assertEqual([(step["name"], step.get("round")) for step in added["steps"]],
                             [("create_venv", None), ("add_requirements", 1)])
            step = added["steps"][1]
            self.assertEqual((step["requirements"], step["index"]["index_url"], step["index"]["extra_index_urls"]),
                             (["torch==2.5.1", "numpy"], arguments["index_url"], arguments["extra_index_urls"]))
            self.assertEqual(added["indexes"][:2], ["https://download.example/whl/cu124", "https://pypi.org/simple"])
            self.assertEqual(added["accelerators"]["frameworks"], [
                {"framework": "torch", "distribution": "torch", "version": "2.5.1+cu124", "cuda_tag": "cu124",
                 "cuda_tag_source": "version"}])
            lock = Path(added["lock_path"]).read_text()
            self.assertTrue(lock.startswith("# Package indexes a caller named"), lock)
            self.assertEqual([line for line in lock.splitlines() if line.startswith("-")],
                             ["--extra-index-url https://download.example/whl/cu124", "--extra-index-url https://pypi.org/simple"])
            self.assertIn("torch==2.5.1+cu124", lock)
            self.assertEqual(added["lock_sha256"], __import__("hashlib").sha256(lock.encode()).hexdigest())
            self.assertEqual(added["isolation"]["importable_outside_checkout"], [])
            # A dependency that brings the target project in: found after the addition, and removed.
            leaked = {"demo_pkg": "/env/site-packages/demo_pkg/__init__.py"}
            with patch.object(te, "_visible_modules", return_value=leaked):
                brought = self.prepare(output, ["brings-demo"], installer, mode="add")
            self.assertEqual((brought["status"], brought["reason"], brought["additions"]),
                             ("failed", "target_importable_in_environment", 2))
            self.assertEqual([step["name"] for step in brought["steps"] if step.get("round") == 2],
                             ["add_requirements", "remove_target_project"])
            self.assertEqual(installer.calls[-1]["argv"][3:], ["uninstall", "-y", "demo-pkg"])
            # pip refuses an addition (a name no index has): the environment is failed with what pip printed,
            # and the corrected addition makes it ready again; the failed one added nothing to what it was built from.
            refusing = Installer("failed", lines=["ERROR: No matching distribution found for nump"])
            mistyped = dict(mode="add", index_url="https://typo.exampel/simple")
            failed = self.prepare(output, ["nump"], refusing, **mistyped)
            self.assertEqual((failed["status"], failed["reason"], failed["log_tail"][-1]),
                             ("failed", "add_requirements_failed", "ERROR: No matching distribution found for nump"))
            self.assertEqual(self.prepare(output, ["nump"], refusing, **mistyped), failed)  # the same call: the same addition
            self.assertEqual(len(refusing.calls), 1)
            slow = Installer(seconds=4000.0)
            mended = self.prepare(output, ["scipy"], slow, mode="add", timeout=120)
            self.assertEqual((mended["status"], mended["additions"]), ("ready", 4), mended)
            self.assertEqual(mended["requirements"], ["torch==2.5.1", "numpy", "brings-demo", "scipy"])
            self.assertEqual([step["status"] for step in mended["steps"]], ["passed"] * 4 + ["failed", "passed"])
            # pip resolved the addition together with what the earlier rounds installed (never the name of the
            # addition that failed), so a pin of an earlier round holds; the step names what this round asked.
            self.assertEqual(slow.calls[0]["argv"][3:], ["install", "--progress-bar", "off",
                                                         "torch==2.5.1", "numpy", "brings-demo", "scipy"])
            self.assertEqual(mended["steps"][-1]["requirements"], ["scipy"])
            # The receipt names the index of the step that failed with that step; the lock file, which a
            # reinstallation reads, names the indexes of steps that passed (before: the mistyped host too).
            self.assertIn("https://typo.exampel/simple", mended["indexes"])
            self.assertEqual([line for line in Path(mended["lock_path"]).read_text().splitlines() if line.startswith("-")],
                             ["--extra-index-url https://download.example/whl/cu124", "--extra-index-url https://pypi.org/simple"])
            # An addition gets what is left of the environment's time, or its own limit when that is less ...
            self.assertLessEqual(slow.calls[0]["remaining"], 120)
            self.assertGreater(slow.calls[0]["remaining"], 60)
            self.assertGreater(mended["installation_duration_seconds"], 4000)
            # ... and an environment that has used its time takes no more.
            with self.assertRaisesRegex(ValueError, "has used the 3600 seconds"):
                self.prepare(output, ["pandas"], mode="add")
        self.assertEqual(json.loads((output / te.RECEIPT).read_text()), mended)

    def test_an_environment_takes_three_additions_and_none_after_an_installation_that_was_cut_off(self):
        output = self.base / "env"
        self.assertEqual(self.prepare(output, [], timeout=300)["status"], "ready")
        refusals = [
            (dict(requirements=[]), "at least one requirement"),
            (dict(requirements=["pytest"], python=sys.executable), "an addition uses the environment's"),
            (dict(requirements=["demo-pkg"]), "target_project_itself"),
            (dict(requirements=["--index-url=https://x.example/simple"]), "pip_option"),
            (dict(requirements=["pytest"], index_url="https://user:secret@x.example/simple"), "credentials_in_url"),
        ]
        for arguments, said in refusals:
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, said):
                self.prepare(output, mode="add", **arguments)
        other = self.base / "other-repo"
        (other / "pkg").mkdir(parents=True)
        (other / "pkg" / "__init__.py").write_text("")
        with patch.object(te, "_launch", in_process), self.assertRaisesRegex(ValueError, "another repository"):
            te.prepare_test_environment(other, output, ["pytest"], allow_execution=True, mode="add")
        with self.assertRaisesRegex(ValueError, "needs an environment"):
            self.prepare(self.base / "absent", ["pytest"], mode="add")
        self.assertFalse((self.base / "absent").exists())  # a refusal makes nothing
        self.assertEqual(json.loads((output / te.STATUS).read_text())["round"], 0)  # and claimed no addition
        # An environment with little of its time left takes no addition: the installer would be cut off, and an
        # environment in which that happened takes none and stays failed. Before, an addition was accepted with
        # 91 of 3,600 seconds left, and the hour's environment was gone when pip was killed.
        with patch.object(te, "MIN_ADDITION_SECONDS", 10 ** 6), \
                self.assertRaisesRegex(ValueError, r"has \d+ seconds left of the 300 .* too few for an addition"):
            self.prepare(output, ["late"], mode="add")
        self.assertEqual(json.loads((output / te.STATUS).read_text())["round"], 0)
        installer = Installer()
        for number, name in enumerate(("one", "two", "three"), 1):
            added = self.prepare(output, [name], installer, mode="add")
            self.assertEqual((added["status"], added["additions"]), ("ready", number), added)
        self.assertLessEqual(installer.calls[-1]["remaining"], 300)  # the limit the environment was created with
        # What the installer of a round was given is in its step (and, while it runs, in the answer).
        given = added["steps"][-1]["allowed_seconds"]
        self.assertTrue(te.MIN_ADDITION_SECONDS <= given < 300 and abs(given - installer.calls[-1]["remaining"]) < 30, added["steps"][-1])
        self.assertEqual(json.loads((output / te.STATUS).read_text())["allowed_seconds"], given)
        with self.assertRaisesRegex(ValueError, "has had its 3 additions"):
            self.prepare(output, ["four"], installer, mode="add")
        self.assertEqual(len(installer.calls), 3)
        # An installer that was killed at its limit may have stopped anywhere: no addition after it.
        with patch.object(te, "MAX_ADDITIONS", 10):
            cut = self.prepare(output, ["four"], Installer("timed_out"), mode="add")
            self.assertEqual((cut["status"], cut["reason"]), ("failed", "add_requirements_timed_out"))
            with self.assertRaisesRegex(ValueError, "was cut off"):
                self.prepare(output, ["five"], installer, mode="add")
        self.assertEqual(len(installer.calls), 3)

    def test_an_environment_whose_creation_installed_nothing_takes_no_addition(self):
        # pip resolves all it is asked for before it installs any of it: one mistyped name, and the environment
        # holds none of the requirements. Before, an addition then installed its own names alone, and the
        # receipt said "ready" and listed numpy and pytest as what the environment was built from.
        output = self.base / "env"
        created = self.prepare(output, ["numpy", "pytest", "reqests"], Installer("failed"), timeout=300)
        self.assertEqual((created["status"], created["reason"]), ("failed", "install_requirements_failed"))
        installer = Installer()
        with self.assertRaisesRegex(ValueError, "installed none of its requirements .* a new directory with the corrected list"):
            self.prepare(output, ["requests"], installer, mode="add")
        self.assertEqual(installer.calls, [])
        told = te.prepare_test_environment(self.root, output, mode="status")
        self.assertEqual((told["status"], told["additions"], told["requirements"]), ("failed", 0, ["numpy", "pytest", "reqests"]))
        # A receipt that was changed on disk gives pip no option: what an addition repeats is checked again.
        steps = [{"name": "create_venv", "round": 0, "status": "passed"}]
        receipt = {**told, "status": "ready", "steps": steps, "requirements": ["numpy>=2", "--pre", "../wheel", "demo-pkg", 7]}
        (output / te.RECEIPT).write_text(json.dumps({key: value for key, value in receipt.items() if key != "log_tail"}))
        added = self.prepare(output, ["oldlib", "numpy>=2"], installer, mode="add")
        self.assertEqual(installer.calls[0]["argv"][3:], ["install", "--progress-bar", "off", "numpy>=2", "oldlib"])
        self.assertEqual(added["status"], "ready", added)

    def test_the_receipt_names_installed_frameworks_with_the_cuda_build_each_states(self):
        runtime = ["nvidia-cuda-runtime-cu12==12.4.127; platform_system == 'Linux'", "nvidia-cudnn-cu12==9.1.0.70", "filelock"]
        installed = {
            "torch": {"version": "2.5.1", "requires": runtime},  # a wheel from PyPI: the build is in what it requires
            "nvidia-cuda-runtime-cu12": {"version": "12.4.127", "requires": []},
            "tensorflow-cpu": {"version": "2.18.0", "requires": []},
            "jax": {"version": "0.4.35", "requires": ["jaxlib"]},
            "jaxlib": {"version": "0.4.20+cuda12.cudnn89", "requires": []},
            "jax-cuda12-plugin": {"version": "0.4.35", "requires": []},
            "cupy-cuda12x": {"version": "13.3.0", "requires": []},
            "torchvision": {"version": "0.20.1+cu124", "requires": []},  # no framework of its own
        }

        def entry(framework, distribution, tag, source):
            return {"framework": framework, "distribution": distribution, "version": installed[distribution]["version"],
                    "cuda_tag": tag, "cuda_tag_source": source}
        self.assertEqual(te._accelerator_block(installed), {
            "status": "read", "device_probed": False, "cuda_distribution_count": 1,
            "cuda_distributions": ["nvidia-cuda-runtime-cu12==12.4.127"],
            "frameworks": [entry("cupy", "cupy-cuda12x", "cuda12x", "distribution_name"), entry("jax", "jax", None, None),
                           entry("jax", "jax-cuda12-plugin", "cuda12", "distribution_name"),
                           entry("jax", "jaxlib", "cuda12.cudnn89", "version"),
                           entry("tensorflow", "tensorflow-cpu", "cpu", "distribution_name"),
                           entry("torch", "torch", "cu12", "requirements")]})

        def torch(version, requires=(), **beside):
            found = te._accelerator_block({"torch": {"version": version, "requires": list(requires)}, **beside})["frameworks"]
            return found[0]["cuda_tag"], found[0]["cuda_tag_source"]
        self.assertEqual(torch("2.5.1+cu124", runtime), ("cu124", "version"))
        self.assertEqual(torch("2.5.1+cpu"), ("cpu", "version"))
        # The build this machine once got without a word: a wheel without a tag whose CUDA libraries are not there.
        self.assertEqual(torch("2.5.1", runtime), (None, None))
        self.assertEqual(torch("2.5.1"), (None, None))
        self.assertEqual(torch("2.5.1+computecanada"), (None, None))  # a local version that states no build
        # A wheel's metadata lists the CUDA libraries of every platform it is built for. One that another
        # package installed here counted for torch although its marker gives it to another machine: on
        # aarch64 "cu12" was read for a build without CUDA.
        marked = ["nvidia-cudnn-cu12==9.1.0.70; platform_system == 'Linux' and platform_machine == \"x86_64\"",
                  "nvidia-cublas-cu12; sys_platform == 'win32' or sys_platform == 'darwin'"]
        beside = {"torch": {"version": "2.5.1", "requires": marked},
                  **{name: {"version": "1", "requires": []} for name in ("nvidia-cudnn-cu12", "nvidia-cublas-cu12")}}

        def on(machine):
            here = {"platform_machine": machine, "platform_system": "Linux", "sys_platform": "linux"}
            return te._accelerator_block(beside, here)["frameworks"][0]["cuda_tag"]
        self.assertEqual((on("aarch64"), on("x86_64")), (None, "cu12"))
        self.assertEqual(te._accelerator_block(beside)["frameworks"][0]["cuda_tag"], "cu12")  # the platform is not known
        # An interpreter that cannot be asked fails no preparation.
        with patch.object(te, "_capture", side_effect=RuntimeError("no importlib.metadata")):
            self.assertEqual(te._accelerators("python", ".", {})["status"], "unread")
        with patch.object(te, "_capture", return_value=json.dumps({"torch": {"version": "2.5.1"}})):  # no such answer
            self.assertEqual(te._accelerators("python", ".", {})["status"], "unread")
        # The environment's own interpreter says which machine and system the markers are read for.
        told = json.loads(te._capture([sys.executable, "-I", "-c", te._METADATA_PROBE, "pip\\Z"], ".", dict(os.environ)))
        self.assertEqual(sorted(told), ["distributions", "platform"])
        self.assertEqual(sorted(told["platform"]), ["platform_machine", "platform_system", "sys_platform"])
        self.assertEqual(te._accelerators(None, ".", {})["status"], "unread")  # no venv was made


if __name__ == "__main__":
    unittest.main()
