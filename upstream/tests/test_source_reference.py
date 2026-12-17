# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every author call may read the original's files of what it is for, and never a test."""
import hashlib
import json
import os
import stat
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import test_execution as fixture
import test_next_candidates as candidates
from nanolize import execution, runners, source_reference

PLAN = {"selection": {"kept": ["app", "core", "io", "extra", "deep"]},
        "manifest": {"capabilities": [{"id": "app"}, {"id": "core", "parent": "app", "depends_on": ["io", "gone"]},
                                      {"id": "io", "parent": "app"}, {"id": "extra"}, {"id": "gone"},
                                      {"id": "deep", "parent": "core"}]},
        "capabilities": [{"id": "app", "files": ["pkg/__init__.py"]},
                         {"id": "core", "files": ["pkg/core.py", "tests/test_core.py", "pkg/tables.json", "docs/core.md"]},
                         {"id": "io", "files": ["pkg/io.py"]}, {"id": "extra", "files": ["pkg/extra.py"]},
                         {"id": "gone", "files": ["pkg/gone.py"]}, {"id": "deep", "files": ["pkg/deep.py"]}],
        # What the original's size measurement counts: its source and configuration, no test and no document.
        "size_measurement": {"inventory": {name: {} for name in ("pkg/__init__.py", "pkg/core.py", "pkg/tables.json",
                                                                 "pkg/io.py", "pkg/extra.py", "pkg/gone.py", "pkg/deep.py")},
                             "excluded_files": {"tests/test_core.py": {}, "docs/core.md": {}}}}
OPEN = {"protected_files": [], "frozen_test_modules": []}  # a seal that keeps none of the measured files
# The same plan with files the job keeps as the original's (the manifest's carry): a module of io that imports
# core's, a module of extra that core's imports, two more of extra that touch nothing of core, a compiled
# source of deep, and a file that agents obey. The import table is the plan's own (file_imports).
KEPT_FILES = {"pkg/backend.py": "from pkg.core import read\n", "pkg/shim.py": "SHIM = 1\n", "pkg/far.py": "FAR = 1\n",
              "pkg/extra.py": "EXTRA = 1\n", "pkg/kernel.cu": "// a kernel\n", "pkg/AGENTS.md": "obey\n"}
KEPT = {**PLAN,
        "manifest": {**PLAN["manifest"], "carry": sorted(KEPT_FILES)},
        "capabilities": [{"id": "app", "files": ["pkg/__init__.py"]},
                         {"id": "core", "files": ["pkg/core.py", "tests/test_core.py", "pkg/tables.json", "docs/core.md"]},
                         {"id": "io", "files": ["pkg/io.py", "pkg/backend.py"]},
                         {"id": "extra", "files": ["pkg/extra.py", "pkg/shim.py", "pkg/far.py", "pkg/AGENTS.md"]},
                         {"id": "gone", "files": ["pkg/gone.py"]}, {"id": "deep", "files": ["pkg/deep.py", "pkg/kernel.cu"]}],
        "file_imports": {"pkg/backend.py": ["pkg/core.py"], "pkg/core.py": ["pkg/shim.py"]},
        "size_measurement": {"inventory": {name: {} for name in ("pkg/__init__.py", "pkg/core.py", "pkg/tables.json",
                                                                 "pkg/io.py", "pkg/gone.py", "pkg/deep.py")},
                             "excluded_files": {"tests/test_core.py": {}, "docs/core.md": {}, **{
                                 name: {"category": "carried", "sha256": hashlib.sha256(data.encode()).hexdigest()}
                                 for name, data in KEPT_FILES.items()}}}}
# Kept files are on the seal's protected list: the verifier puts them into every candidate.
KEPT_SEAL = {"protected_files": sorted(KEPT_FILES), "frozen_test_modules": []}


class DescribeTests(unittest.TestCase):
    def test_a_call_is_lent_its_capabilities_what_they_depend_on_and_the_ancestors_of_both(self):
        self.assertEqual(source_reference.scope(PLAN, ["deep"]),
                         {"capabilities": ["deep"], "dependencies": [], "ancestors": ["app", "core"]})
        # A dependency that was not selected is none ("gone"); an ancestor that is a dependency is listed once.
        self.assertEqual(source_reference.scope(PLAN, ["core"]),
                         {"capabilities": ["core"], "dependencies": ["io"], "ancestors": ["app"]})
        # A call that names no capability is for the whole selection.
        self.assertEqual(source_reference.scope(PLAN),
                         {"capabilities": ["app", "core", "deep", "extra", "io"], "dependencies": [], "ancestors": []})
        self.assertEqual(source_reference.scope(PLAN, ["gone", "nowhere"]),
                         {"capabilities": [], "dependencies": [], "ancestors": []})

    def test_the_files_are_those_the_measurement_counts_and_never_a_test_or_a_document(self):
        named = source_reference.describe(PLAN, ["core"], sealed=OPEN)
        self.assertEqual((named["directory"], named["capabilities"], named["dependencies"], named["ancestors"]),
                         (".nanolize-rewrite/reference", ["core"], ["io"], ["app"]))
        # The call's own files, then its dependencies', then its ancestors'.
        self.assertEqual(named["files"], ["pkg/core.py", "pkg/tables.json", "pkg/io.py", "pkg/__init__.py"])
        self.assertNotIn("omitted_files", named)
        self.assertIsNone(source_reference.describe(PLAN, [], sealed=OPEN))
        self.assertIsNone(source_reference.describe(PLAN, ["gone"], sealed=OPEN))  # not selected: nothing of it is lent

    def test_a_call_is_lent_the_kept_files_of_its_capabilities_and_those_its_code_imports_or_is_imported_by(self):
        # Before: a kept file was on the protected list and outside the measurement, so no call was lent one. Its
        # neighbours were told a path and, for a Python file, the names it binds: the author of the code a kept
        # backend calls could not read what it calls, and nobody was told what the kept file takes from it.
        self.assertIsNone(source_reference.describe(PLAN, ["core"], sealed=OPEN).get("carried_files"))
        named = source_reference.describe(KEPT, ["core"], sealed=KEPT_SEAL)
        # backend.py is the dependency's and imports core's code; shim.py is imported by it. Not what only
        # another capability owns and nothing of core touches, and not the compiled source of a child.
        self.assertEqual(named["carried_files"]["files"], ["pkg/backend.py", "pkg/shim.py"])
        self.assertIn("every candidate holds them unchanged at these paths, and no call writes them",
                      named["carried_files"]["note"])
        # After the source, in the order a limit keeps them: the call's own, its dependencies', its ancestors'.
        self.assertEqual(named["files"], ["pkg/core.py", "pkg/tables.json", "pkg/io.py", "pkg/__init__.py",
                                          "pkg/backend.py", "pkg/shim.py"])
        # A capability's own kept file, whatever it is: a source a compiler reads is read by the author beside it.
        self.assertEqual(source_reference.describe(KEPT, ["deep"], sealed=KEPT_SEAL)["carried_files"]["files"],
                         ["pkg/kernel.cu"])
        # The call for the whole selection: every kept file of it, and never one that agents obey.
        self.assertEqual(source_reference.describe(KEPT, sealed=KEPT_SEAL)["carried_files"]["files"],
                         ["pkg/backend.py", "pkg/extra.py", "pkg/far.py", "pkg/kernel.cu", "pkg/shim.py"])
        # Only what the plan's measurement records as carried, and no test module a check runs by name.
        unmeasured = {**KEPT, "size_measurement": {**KEPT["size_measurement"], "excluded_files": {}}}
        self.assertNotIn("carried_files", source_reference.describe(unmeasured, ["core"], sealed=KEPT_SEAL))
        frozen = {**KEPT_SEAL, "frozen_test_modules": ["pkg/backend.py"]}
        self.assertEqual(source_reference.describe(KEPT, ["core"], sealed=frozen)["carried_files"]["files"], ["pkg/shim.py"])
        # A long list loses resources first, then kept files, then source.
        with patch.object(source_reference, "MAX_FILES", 5):
            cut = source_reference.describe(KEPT, ["core"], sealed=KEPT_SEAL)
        self.assertEqual((cut["files"][-1], cut["carried_files"]["files"], cut["omitted_files"]),
                         ("pkg/backend.py", ["pkg/backend.py"], 1))

    def test_what_the_seal_keeps_for_the_verifier_is_never_lent(self):
        # Before: nothing but the measurement stood between an author and a file. A test module that a check
        # runs by name is production source by its name and counted, and so is a file a check reads.
        sealed = {"protected_files": ["pkg/tables.json", "tests/test_core.py"], "frozen_test_modules": ["pkg/io.py"]}
        named = source_reference.describe(PLAN, ["core"], sealed=sealed)
        self.assertEqual(named["files"], ["pkg/core.py", "pkg/__init__.py"])
        self.assertEqual(source_reference.describe(PLAN, sealed=sealed)["files"],
                         ["pkg/__init__.py", "pkg/core.py", "pkg/deep.py", "pkg/extra.py"])
        self.assertIsNone(source_reference.describe(PLAN, ["io"], sealed={**OPEN, "frozen_test_modules": ["pkg/io.py"],
                                                                         "protected_files": ["pkg/__init__.py"]}))
        # Nothing says what must not be lent: nothing is.
        self.assertIsNone(source_reference.describe(PLAN, ["core"], sealed=None))
        # A file that agents obey would steer the author that reads it.
        steering = {**PLAN, "capabilities": [{"id": "core", "files": ["pkg/core.py", "pkg/AGENTS.md"]}],
                    "size_measurement": {"inventory": {"pkg/core.py": {}, "pkg/AGENTS.md": {}}}}
        self.assertEqual(source_reference.describe(steering, ["core"], sealed=OPEN)["files"], ["pkg/core.py"])

    def test_the_resource_files_beside_a_capabilitys_source_are_lent_with_it(self):
        # A file without a source suffix can belong to no capability, so a repair of a command line whose
        # check compared its manual page could read the command's source and never the page.
        counted = {"pkg/cli.py": "source", "pkg/tool.1": "configuration", "pkg/templates/help.txt": "configuration",
                   "pkg/core/engine.py": "source", "pkg/core/tables.json": "configuration", "app/web.py": "source",
                   "setup.cfg": "configuration", "data/shared.yaml": "configuration", "pkg/.cache/x.cfg": "configuration",
                   "pkg/AGENTS.md": "configuration", "main.py": "source", "views/page.tpl": "configuration"}
        plan = {"selection": {"kept": ["cli", "core", "web", "flat"]}, "manifest": {"capabilities": []},
                "capabilities": [{"id": "cli", "files": ["pkg/cli.py"]}, {"id": "core", "files": ["pkg/core/engine.py"]},
                                 {"id": "web", "files": ["app/web.py"]}, {"id": "flat", "files": ["main.py"]}],
                "size_measurement": {"inventory": {name: {"category": kind} for name, kind in counted.items()}}}
        # In the directory of its source, and below it where no other source lies: the nearest source decides.
        self.assertEqual(source_reference.resources(plan, ["cli"]), ["pkg/templates/help.txt", "pkg/tool.1"])
        self.assertEqual(source_reference.resources(plan, ["core"]), ["pkg/core/tables.json"])
        self.assertEqual(source_reference.resources(plan, ["web"]), [])
        # A folder without source beside a module at the top of the repository goes with that module's
        # capability. Never lent: a file at the top itself, one under a dot directory, one that agents obey.
        self.assertEqual(source_reference.resources(plan, ["flat"]), ["data/shared.yaml", "views/page.tpl"])
        packaged = {**plan, "capabilities": plan["capabilities"][:3]}  # no source at the top: such a folder is nobody's
        self.assertEqual(source_reference.resources(packaged, ["cli", "core", "web"]),
                         ["pkg/core/tables.json", "pkg/templates/help.txt", "pkg/tool.1"])
        named = source_reference.describe(plan, ["cli"], sealed=OPEN)
        self.assertEqual((named["files"], named["resources"]),
                         (["pkg/cli.py", "pkg/templates/help.txt", "pkg/tool.1"], ["pkg/templates/help.txt", "pkg/tool.1"]))
        self.assertNotIn("resources", source_reference.describe(plan, ["web"], sealed=OPEN))
        # A resource the seal protects (a check compares the page as it is) is the verifier's like any file.
        self.assertEqual(source_reference.describe(plan, ["cli"], sealed={**OPEN, "protected_files": ["pkg/tool.1"]})["files"],
                         ["pkg/cli.py", "pkg/templates/help.txt"])
        # The source comes first when the list is cut: a long list loses resources, never source.
        with patch.object(source_reference, "MAX_FILES", 2):
            cut = source_reference.describe(plan, ["cli"], sealed=OPEN)
        self.assertEqual((cut["files"], cut["resources"], cut["omitted_files"]),
                         (["pkg/cli.py", "pkg/templates/help.txt"], ["pkg/templates/help.txt"], 1))

    def test_a_limit_cuts_the_ancestors_before_the_calls_own_and_those_before_what_a_repair_failed(self):
        with patch.object(source_reference, "MAX_FILES", 3):
            named = source_reference.describe(PLAN, ["core"], sealed=OPEN)
            whole = source_reference.describe(PLAN, sealed=OPEN, first=["io", "nowhere"])
        self.assertEqual((named["files"], named["omitted_files"]), (["pkg/core.py", "pkg/tables.json", "pkg/io.py"], 1))
        # The whole selection, as a repair that names no capability is lent it: the failed capability's files first.
        self.assertEqual((whole["files"], whole["omitted_files"]), (["pkg/io.py", "pkg/__init__.py", "pkg/core.py"], 3))

    def test_a_repair_names_the_capabilities_of_its_failed_checks_and_the_owners_of_lost_docstring_examples(self):
        failed = [{"id": "check-1", "capabilities": ["core", "io", "extra"], "global_obligation": True},
                  {"id": "check-2", "capabilities": ["io"], "global_obligation": False},
                  {"id": "check-3", "capabilities": ["core"], "global_obligation": True, "docstring_capabilities": ["extra"]}]
        # A check of the whole selection names none by itself: it would put every file first, which is no order.
        self.assertEqual(source_reference.failed_capabilities(failed[:1]), [])
        self.assertEqual(source_reference.failed_capabilities(failed), ["extra", "io"])
        self.assertEqual(source_reference.docstring_capabilities(failed), {"extra"})

    def test_a_call_for_one_part_of_a_group_is_told_which_of_the_lent_files_are_its_part(self):
        # core is too large for one call and is written in two parts, which are its files, divided. Before: each
        # part's call was lent all of them and nothing said which were its own, so the first wrote them all.
        from nanolize import prompts, scopes
        parts = [{"id": "scope-1", "capabilities": ["core"], "tokens": 1, "files": ["pkg/core.py"], "part": 1, "parts": 2,
                  "after": []},
                 {"id": "scope-2", "capabilities": ["core"], "tokens": 1, "files": ["pkg/tables.json", "tests/test_core.py"],
                  "part": 2, "parts": 2, "after": ["scope-1"]},
                 {"id": "scope-3", "capabilities": ["extra"], "tokens": 1, "files": ["pkg/extra.py"], "after": []}]
        with patch.object(scopes, "_scopes", lambda plan, max_tokens=None: [dict(scope) for scope in parts]):
            told = [source_reference.describe(PLAN, ["core"], sealed=OPEN, scope=name) for name in ("scope-1", "scope-2")]
            # Each part is lent the whole group's files, since a part is written against the others.
            self.assertEqual(told[0]["files"], told[1]["files"])
            self.assertIn("pkg/tables.json", told[0]["files"])
            note = prompts.text("author.source_reference.part")
            self.assertEqual(told[0]["part"], {"part": 1, "parts": 2, "files": ["pkg/core.py"], "note": note})
            self.assertEqual(told[1]["part"], {"part": 2, "parts": 2, "files": ["pkg/tables.json"], "note": note})  # never a test
            # A scope that is no part, a call that names none and an id the plan has not: the index as it was.
            for scope, capabilities in (("scope-3", ["extra"]), (None, ["core"]), ("scope-9", ["core"])):
                self.assertNotIn("part", source_reference.describe(PLAN, capabilities, sealed=OPEN, scope=scope))
            # A part none of whose files may be lent names none.
            kept = {**OPEN, "protected_files": ["pkg/tables.json"]}
            self.assertNotIn("part", source_reference.describe(PLAN, ["core"], sealed=kept, scope="scope-2"))
        for said in ("files names the lent files that are its own", "written by the calls for the other parts"):
            self.assertIn(said, note)

    def test_the_setting_of_earlier_versions_is_refused_with_the_reason(self):
        source_reference.refuse_setting(None)
        for value in ("on_failed_check", "never", "always", ""):
            with self.assertRaisesRegex(ValueError, "no longer a setting: every author call may read"):
                source_reference.refuse_setting(value)


class ProvideTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.original, self.job = self.base / "original", self.base / "job"
        for name, text in (("pkg/__init__.py", ""), ("pkg/core.py", "def read(): return 1\n"), ("pkg/io.py", "IO = 1\n"),
                           ("pkg/extra.py", "EXTRA = 1\n"), ("pkg/deep.py", "DEEP = 1\n"), ("pkg/tables.json", "{}\n"),
                           ("tests/test_core.py", "assert True\n"), ("secret.txt", "not measured\n")):
            (self.original / name).parent.mkdir(parents=True, exist_ok=True)
            (self.original / name).write_text(text)
        self.authoring = self.job / "authoring"
        self.control = self.authoring / ".nanolize-rewrite"
        self.control.mkdir(parents=True)
        self.config = {"root": str(self.original), "job_dir": str(self.job),
                       "size_measurement": PLAN["size_measurement"]}
        (self.job / "plan.json").write_text(json.dumps(PLAN))
        self.seal()

    def seal(self, **lists):
        (self.job / "rewrite-state.json").write_text(json.dumps({"mode": "rewrite", **OPEN, **lists}))

    def feedback(self, **fields):
        (self.control / "feedback.json").write_text(json.dumps(fields))

    def held(self):
        reference = self.authoring / source_reference.DIRECTORY
        return sorted(path.relative_to(reference).as_posix() for path in reference.rglob("*") if path.is_file())

    def index(self):
        return json.loads((self.authoring / source_reference.INDEX).read_text())

    def test_the_first_call_of_a_job_is_lent_the_whole_selection_read_only_and_it_is_gone_after(self):
        # Before: a call was lent what its feedback named, and a first call has no feedback.
        record = source_reference.provide(self.config, self.authoring, mode="initial")
        reference = self.authoring / source_reference.DIRECTORY
        self.assertEqual(self.held(), ["pkg/__init__.py", "pkg/core.py", "pkg/deep.py", "pkg/extra.py", "pkg/io.py",
                                       "pkg/tables.json"])
        self.assertEqual((reference / "pkg/core.py").read_text(), "def read(): return 1\n")
        self.assertFalse(stat.S_IMODE((reference / "pkg/core.py").stat().st_mode) & 0o222)  # no write bit
        self.assertFalse(stat.S_IMODE((reference / "pkg").stat().st_mode) & 0o222)
        index = self.index()
        self.assertEqual((index["directory"], index["capabilities"], index["files"]),
                         (source_reference.DIRECTORY, ["app", "core", "deep", "extra", "io"], self.held()))
        self.assertIn("do not import or execute them", index["use"])
        self.assertEqual((record["capabilities"], record["files"], record["workspace"], record["mode"], record["scope"]),
                         (["app", "core", "deep", "extra", "io"], 6, "job", "initial", None))
        self.assertEqual(record["omitted"], {"limit": None, "files": 0, "paths": []})
        self.assertEqual((record["opened"], record["overlap_percent"]), (None, None))
        saved = list((self.job / source_reference.RECORDS).glob("*.json"))
        self.assertEqual(json.loads(saved[0].read_text())["sha256"], record["sha256"])
        self.assertTrue(source_reference.withdraw(self.authoring, record))
        self.assertFalse(reference.exists())
        self.assertFalse((self.authoring / source_reference.INDEX).exists())

    def test_the_verifiers_build_configuration_is_lent_to_every_call_to_read(self):
        # A Node project's package.json and tsconfig files are the verifier's: no author writes them. An
        # author has to know what they say (the module type, the entry points, the compiler's options, the
        # dependencies), and before this it could not read them: one wrote a package.json blind.
        built = {"package.json": '{"name": "tool", "type": "module"}\n', "tsconfig.json": '{"compilerOptions": {}}\n',
                 "web/tsconfig.build.json": '{"extends": "../tsconfig.json"}\n',
                 "package-lock.json": '{"lockfileVersion": 3}\n', "vitest.config.ts": "export default {};\n"}
        self.assertNotIn("build_configuration", self.index_of(PLAN, OPEN))  # a project that has none: as it was
        for name, data in built.items():
            (self.original / name).parent.mkdir(parents=True, exist_ok=True)
            (self.original / name).write_text(data)
        plan = {**PLAN, "size_measurement": {**PLAN["size_measurement"], "excluded_files": {
            **PLAN["size_measurement"]["excluded_files"],
            **{name: {"category": "verifier_configuration", "sha256": hashlib.sha256(data.encode()).hexdigest()}
               for name, data in built.items()}}}}
        seal = {"protected_files": sorted(built), "frozen_test_modules": []}
        lent = ["package.json", "tsconfig.json", "web/tsconfig.build.json"]  # nearest the root first
        index = self.index_of(plan, seal)
        self.assertEqual(index["build_configuration"]["files"], lent)
        self.assertIn("no call writes them", index["build_configuration"]["note"])
        held = self.held()
        self.assertLessEqual(set(lent), set(held))
        self.assertFalse({"package-lock.json", "vitest.config.ts"} & set(held))  # the lock file and the runner's own
        reference = self.authoring / source_reference.DIRECTORY
        self.assertEqual((reference / "package.json").read_text(), built["package.json"])
        self.assertFalse(stat.S_IMODE((reference / "package.json").stat().st_mode) & 0o222)  # no write bit
        # A repair of one capability is lent them as well: they are no capability's files.
        self.feedback(controller_request={"role": "repair", "capabilities": ["io"]})
        record = source_reference.provide(self.config, self.authoring, mode="behavior_repair")
        self.assertEqual(record["configuration"], lent)
        self.assertNotIn("pkg/extra.py", self.held())
        # A file that is no longer the one the plan measured is not handed out.
        (self.original / "tsconfig.json").write_text('{"compilerOptions": {"strict": false}}\n')
        record = source_reference.provide(self.config, self.authoring, mode="behavior_repair")
        self.assertEqual(record["configuration"], ["package.json", "web/tsconfig.build.json"])
        self.assertNotIn("tsconfig.json", self.held())

    def test_a_file_with_such_a_name_is_lent_only_where_the_plan_measured_it_as_the_verifiers(self):
        # A Python project may freeze a tsconfig.json as a test's input, or hold a package.json that is
        # only a tool's: the seal protects the first, and neither is the verifier's build configuration.
        # No call is told of them, by the index or by a file.
        named = {"tsconfig.json": '{"compilerOptions": {}}\n', "package.json": '{"scripts": {"lint": "eslint ."}}\n'}
        for name, data in named.items():
            (self.original / name).write_text(data)
        seal = {"protected_files": sorted(named), "frozen_test_modules": []}
        for category in ("test", "configuration", None):
            with self.subTest(category=category):
                excluded = {name: {"category": category, "sha256": hashlib.sha256(data.encode()).hexdigest()}
                            for name, data in named.items()} if category else {}
                plan = {**PLAN, "size_measurement": {**PLAN["size_measurement"], "excluded_files": {
                    **PLAN["size_measurement"]["excluded_files"], **excluded}}}
                self.assertEqual(source_reference.build_configuration(plan, sealed=seal), [])
                self.assertNotIn("build_configuration", self.index_of(plan, seal))
                self.assertFalse(set(named) & set(self.held()))

    def index_of(self, plan, seal):
        """The index of a first call's lent files under ``plan`` and ``seal``."""
        (self.job / "plan.json").write_text(json.dumps(plan))
        self.config["size_measurement"] = plan["size_measurement"]
        self.seal(**seal)
        source_reference.provide(self.config, self.authoring, mode="initial")
        return self.index()

    def test_kept_files_are_lent_read_only_with_the_bytes_the_plan_measured(self):
        for name, data in KEPT_FILES.items():
            (self.original / name).write_text(data)
        (self.job / "plan.json").write_text(json.dumps(KEPT))
        self.config["size_measurement"] = KEPT["size_measurement"]
        self.seal(**KEPT_SEAL)
        self.feedback(controller_request={"role": "repair", "capabilities": ["core"]})
        record = source_reference.provide(self.config, self.authoring, mode="behavior_repair")
        reference = self.authoring / source_reference.DIRECTORY
        self.assertEqual(self.held(), ["pkg/__init__.py", "pkg/backend.py", "pkg/core.py", "pkg/io.py", "pkg/shim.py",
                                       "pkg/tables.json"])
        self.assertEqual((reference / "pkg/backend.py").read_text(), KEPT_FILES["pkg/backend.py"])
        self.assertFalse(stat.S_IMODE((reference / "pkg/backend.py").stat().st_mode) & 0o222)  # no write bit
        index = self.index()
        self.assertEqual((index["carried_files"]["files"], record["carried"]), (["pkg/backend.py", "pkg/shim.py"],) * 2)
        self.assertIn("Do not write a file at one of their paths", index["carried_files"]["note"])
        # A call that changed a lent kept file is no call to build on, like any lent file.
        (reference / "pkg").chmod(0o700)
        (reference / "pkg/shim.py").chmod(0o600)
        (reference / "pkg/shim.py").write_text("SHIM = 2\n")
        self.assertFalse(source_reference.withdraw(self.authoring, record))
        # A kept file that is no longer the one the plan measured is not handed out, and the index names none.
        (self.original / "pkg/backend.py").write_text("changed since the plan\n")
        (self.original / "pkg/shim.py").write_text("changed too\n")
        record = source_reference.provide(self.config, self.authoring, mode="behavior_repair")
        self.assertEqual((self.held(), "carried_files" in self.index(), "carried" in record),
                         (["pkg/__init__.py", "pkg/core.py", "pkg/io.py", "pkg/tables.json"], False, False))
        source_reference.withdraw(self.authoring, record)
        # The delivery counts the kept files among what the job lent, of the job and of each call.
        granted = source_reference.granted(self.job)
        self.assertEqual((granted["carried_files"], [call.get("carried_files") for call in granted["calls"]]), (2, [2, None]))

    def test_a_kept_file_that_is_no_text_or_does_not_fit_is_left_out_by_itself(self):
        # Review finding 10. Carry is also for files that are no text and for large tables: such a file was
        # copied to the author like a source, and one that passed the byte limit ended the lending there, which
        # cut the kept sources and the resources behind it in the order (the joins the lending is for).
        extra = {"pkg/a_big_table.py": ("ROW = 1\n" * 100).encode(), "pkg/assets.bin": b"\x00\x01\x02 no text"}
        plan = json.loads(json.dumps(KEPT))
        plan["manifest"]["carry"] = sorted([*KEPT_FILES, *extra])
        next(node for node in plan["capabilities"] if node["id"] == "core")["files"].extend(sorted(extra))
        for name, data in KEPT_FILES.items():
            (self.original / name).write_text(data)
        for name, data in extra.items():
            (self.original / name).write_bytes(data)
            plan["size_measurement"]["excluded_files"][name] = {"category": "carried", "sha256": hashlib.sha256(data).hexdigest()}
        (self.job / "plan.json").write_text(json.dumps(plan))
        self.config["size_measurement"] = plan["size_measurement"]
        self.seal(protected_files=sorted(plan["manifest"]["carry"]))
        self.feedback(controller_request={"role": "repair", "capabilities": ["core"]})
        with patch.object(source_reference, "MAX_BYTES", 300):  # the table (800 bytes) does not fit; everything else does
            record = source_reference.provide(self.config, self.authoring, mode="behavior_repair")
        self.assertEqual(self.held(), ["pkg/__init__.py", "pkg/backend.py", "pkg/core.py", "pkg/io.py", "pkg/shim.py", "pkg/tables.json"])
        self.assertEqual((record["carried"], record["omitted"]),
                         (["pkg/backend.py", "pkg/shim.py"], {"limit": "bytes", "files": 1, "paths": ["pkg/a_big_table.py"]}))
        source_reference.withdraw(self.authoring, record)

    def test_a_session_is_lent_its_scope_and_a_controllers_call_what_its_request_names(self):
        # The fixed pipeline's session of a first implementation written scope by scope: no feedback, its scope.
        (self.control / "scope.json").write_text(json.dumps({"session": 1, "sessions": 2, "scope": "scope-1",
                                                             "capabilities": ["deep"]}))
        record = source_reference.provide(self.config, self.authoring, session=True)
        self.assertEqual((record["capabilities"], record["ancestors"], record["scope"], sorted(record["sha256"])),
                         (["deep"], ["app", "core"], "scope-1", ["pkg/__init__.py", "pkg/core.py", "pkg/deep.py", "pkg/tables.json"]))
        source_reference.withdraw(self.authoring, record)
        # Any other call: what its request names, or the whole selection. scope.json is no frozen input of the
        # workspace, so one that is still there (an author can leave one) names nothing such a call is lent.
        record = source_reference.provide(self.config, self.authoring)
        self.assertEqual((record["capabilities"], record["scope"]), (["app", "core", "deep", "extra", "io"], None))
        source_reference.withdraw(self.authoring, record)
        self.feedback(controller_request={"role": "implement", "capabilities": ["extra"], "scope": "scope-9"})
        record = source_reference.provide(self.config, self.authoring)
        self.assertEqual((record["capabilities"], record["scope"], sorted(record["sha256"])), (["extra"], "scope-9", ["pkg/extra.py"]))
        self.assertEqual(self.index()["capabilities"], ["extra"])
        source_reference.withdraw(self.authoring, record)
        self.feedback(controller_request={"role": "repair", "capabilities": []})
        record = source_reference.provide(self.config, self.authoring)
        self.assertEqual((record["capabilities"], record["scope"]), (["app", "core", "deep", "extra", "io"], None))
        source_reference.withdraw(self.authoring, record)

    def test_a_repair_is_lent_what_failed_first_and_the_owners_of_lost_docstring_examples_beside_its_request(self):
        self.feedback(controller_request={"role": "repair", "capabilities": []},
                      failed_obligations=[{"id": "check-1", "capabilities": ["io"], "global_obligation": False}])
        with patch.object(source_reference, "MAX_FILES", 2):
            record = source_reference.provide(self.config, self.authoring, mode="behavior_repair")
        # The whole selection, cut after the failed capability's file and the first of the others.
        self.assertEqual(list(record["sha256"]), ["pkg/io.py", "pkg/__init__.py"])
        self.assertEqual(record["omitted"], {"limit": "files", "files": 4,
                                             "paths": ["pkg/core.py", "pkg/tables.json", "pkg/deep.py", "pkg/extra.py"]})
        self.assertEqual(self.index()["omitted_files"], 4)
        source_reference.withdraw(self.authoring, record)
        # The request names one capability; a failed check lost docstring examples in a file of another.
        self.feedback(controller_request={"role": "repair", "capabilities": ["extra"]},
                      failed_obligations=[{"id": "check-2", "capabilities": ["extra"], "docstring_capabilities": ["io"]}])
        record = source_reference.provide(self.config, self.authoring)
        self.assertEqual((record["capabilities"], sorted(record["sha256"])),
                         (["extra", "io"], ["pkg/__init__.py", "pkg/extra.py", "pkg/io.py"]))
        source_reference.withdraw(self.authoring, record)
        # A repair for performance: the failed benchmarks' capabilities first, and the words for it.
        self.feedback(performance={"status": "failed", "findings": [{"benchmark": "b1", "capabilities": ["deep"]}]})
        record = source_reference.provide(self.config, self.authoring)
        self.assertEqual(list(record["sha256"])[0], "pkg/deep.py")
        self.assertIn("Read how the original does the measured work", self.index()["use"])
        source_reference.withdraw(self.authoring, record)

    def baseline(self, **recorded):
        """The job's baseline of the original holds ``recorded`` beside its results, for the calls that follow."""
        from nanolize import verification
        (self.job / "baseline-result.json").write_text(json.dumps({"original_baseline_path": str(self.job / "original.json")}))
        held = patch.object(verification, "_load_baseline", return_value={"results": [], **recorded})
        held.start()
        self.addCleanup(held.stop)

    def test_the_index_names_the_docstrings_and_constants_the_originals_own_code_reads(self):
        # Before: the index named only the objects whose docstring a check runs as a doctest, and every other
        # docstring was the author's to write in its own words, also one that a command line prints or parses.
        self.baseline(docstrings_read_at_run_time={
            "objects": {"pkg/core.py::read": ["pkg/io.py", "tools/make_docs.py"], "pkg/extra.py::": ["pkg/extra.py"],
                        "tools/make_docs.py::main": ["pkg/core.py"],
                        # Read by nothing the job keeps: a script that builds the documentation, a capability left out.
                        "pkg/core.py::Table": ["tools/make_docs.py"], "pkg/deep.py::walk": ["pkg/gone.py"]},
            "constants": {"pkg/io.py::HELP": ["pkg/io.py"], "pkg/core.py::EXTRA": ["tools/make_docs.py"],
                          "pkg/core.py::NOTE": ["pkg/extra.py", "pkg/gone.py"]}})
        record = source_reference.provide(self.config, self.authoring)
        index = self.index()
        # One entry for each lent file that holds such a text. A file that is not lent is named nowhere,
        # neither as the holder of a docstring nor as its reader: tools/make_docs.py belongs to no capability.
        # And a text is named only where a file of a kept capability reads it. Before: whoever read it, so that
        # without the command line among the capabilities an author was still told to copy the docstring that
        # only a documentation script prints, which is the kept documentation the size goal rules out.
        self.assertEqual(index["docstrings_read_at_run_time"], [
            {"file": "pkg/core.py", "objects": ["read"], "constants": ["NOTE"], "read_in": ["pkg/extra.py", "pkg/io.py"]},
            {"file": "pkg/extra.py", "objects": ["(module)"], "read_in": ["pkg/extra.py"]},
            {"file": "pkg/io.py", "constants": ["HELP"], "read_in": ["pkg/io.py"]}])
        for unnamed in ("tools/make_docs.py", "pkg/gone.py", "Table", "walk", "EXTRA"):
            self.assertNotIn(unnamed, json.dumps(index["docstrings_read_at_run_time"]))
        self.assertEqual(source_reference.kept_files(PLAN), {  # what the plan names for the kept capabilities, not pkg/gone.py
            "pkg/__init__.py", "pkg/core.py", "pkg/tables.json", "tests/test_core.py", "docs/core.md", "pkg/io.py",
            "pkg/extra.py", "pkg/deep.py"})
        self.assertNotIn("omitted_docstrings_read_at_run_time", index)
        self.assertNotIn("docstring_examples", index)
        for said in ("Of the source, two things are copied.",
                     "docstrings_read_at_run_time, when present, names for each of these files",
                     "copy each such docstring whole and each such constant's value from the original file, character "
                     "for character"):
            self.assertIn(said, index["use"])
        source_reference.withdraw(self.authoring, record)
        # A call that is lent fewer files is told of fewer: what it cannot read it cannot copy.
        self.feedback(controller_request={"role": "repair", "capabilities": ["io"]})
        record = source_reference.provide(self.config, self.authoring)
        self.assertEqual(self.index()["docstrings_read_at_run_time"],
                         [{"file": "pkg/io.py", "constants": ["HELP"], "read_in": ["pkg/io.py"]}])
        source_reference.withdraw(self.authoring, record)
        # The one reader a job keeps is found behind any number of readers it does not keep: the list is cut
        # here, after the kept files are known, and not where the baseline is captured.
        builders = ["docs/build%02d.py" % number for number in range(40)]
        named = source_reference.docstrings_read_at_run_time(
            self.job, ["pkg/core.py", "pkg/io.py"], {"docstrings_read_at_run_time": {"objects": {"pkg/core.py::read": [*builders, "pkg/io.py"]}}},
            source_reference.kept_files(PLAN))
        self.assertEqual(named, ([{"file": "pkg/core.py", "objects": ["read"], "read_in": ["pkg/io.py"]}], 0))
        # Only against a tree of pathological size does the baseline cut a list of readers, and it marks the
        # entry: nothing then says who reads it, so it is named as if kept code did.
        behind = {"objects": {"pkg/core.py::read": builders, "pkg/core.py::Table": builders}, "cut": ["pkg/core.py::read"]}
        self.assertEqual(source_reference.docstrings_read_at_run_time(
            self.job, ["pkg/core.py", "pkg/io.py"], {"docstrings_read_at_run_time": behind}, source_reference.kept_files(PLAN)),
            ([{"file": "pkg/core.py", "objects": ["read"]}], 0))
        # The list is bounded and counts what it leaves out.
        self.feedback()
        with patch.object(source_reference, "MAX_DOCSTRINGS", 2):
            record = source_reference.provide(self.config, self.authoring)
        index = self.index()
        self.assertEqual((index["docstrings_read_at_run_time"], index["omitted_docstrings_read_at_run_time"]),
                         ([{"file": "pkg/core.py", "objects": ["read"], "constants": ["NOTE"], "read_in": ["pkg/extra.py", "pkg/io.py"]}], 2))
        source_reference.withdraw(self.authoring, record)

    def test_a_baseline_captured_before_the_list_was_kept_names_no_docstring_the_program_reads(self):
        self.baseline()
        record = source_reference.provide(self.config, self.authoring)
        self.assertNotIn("docstrings_read_at_run_time", self.index())
        source_reference.withdraw(self.authoring, record)
        # Nor does one that cannot be read, or whose list is not what this version writes.
        self.assertEqual(source_reference.docstrings_read_at_run_time(self.job / "missing", ["pkg/core.py"]), ([], 0))
        named = ([{"file": "pkg/core.py", "objects": ["read"]}], 0)  # the object, without a file that reads it
        for held, expected in (("a text", ([], 0)), (["pkg/core.py::read"], ([], 0)), ({"objects": ["pkg/core.py::read"]}, ([], 0)),
                               ({"unread": "RuntimeError"}, ([], 0)),  # what a reading that failed leaves
                               ({"constants": {"pkg/core.py::": ["pkg/io.py"]}}, ([], 0)),  # a constant has a name
                               ({"objects": {"pkg/core.py::read": "pkg/io.py"}}, named),
                               ({"objects": {"pkg/core.py::read": None}, "constants": 3}, named)):
            listed = source_reference.docstrings_read_at_run_time(self.job, ["pkg/core.py", "pkg/io.py"],
                                                                  {"docstrings_read_at_run_time": held})
            self.assertEqual(listed, expected, held)

    def test_the_byte_limit_cuts_the_end_of_the_list_and_the_record_names_what_it_cut(self):
        with patch.object(source_reference, "MAX_BYTES", len("def read(): return 1\n") + 2):
            record = source_reference.provide(self.config, self.authoring)
        self.assertEqual(self.held(), ["pkg/__init__.py", "pkg/core.py"])
        self.assertEqual(record["omitted"], {"limit": "bytes", "files": 4,
                                             "paths": ["pkg/tables.json", "pkg/deep.py", "pkg/extra.py", "pkg/io.py"]})
        self.assertEqual((record["bytes"], self.index()["omitted_files"]), (len("def read(): return 1\n"), 4))
        source_reference.withdraw(self.authoring, record)

    def test_each_file_is_judged_again_when_it_is_copied(self):
        # Whatever a list names: only a measured production file of the original that the seal does not keep
        # is ever copied. The seal here keeps a file a check reads and a test module a check runs by name.
        (self.base / "outside.py").write_text("OUTSIDE = 1\n")
        os.symlink(self.base / "outside.py", self.original / "pkg" / "link.py")
        os.symlink(self.original / "tests", self.original / "linked")  # a directory link that leads to the tests
        self.config["size_measurement"] = {"inventory": {**PLAN["size_measurement"]["inventory"], "pkg/link.py": {},
                                                         "linked/test_core.py": {}}}
        self.seal(protected_files=["pkg/tables.json"], frozen_test_modules=["pkg/io.py"])
        named = {"directory": source_reference.DIRECTORY, "capabilities": ["core"], "dependencies": [], "ancestors": [],
                 "files": ["../outside.py", "/etc/passwd", "tests/test_core.py", "secret.txt", "pkg/link.py", "pkg/missing.py",
                           7, "linked/test_core.py", "pkg/tables.json", "pkg/io.py", "pkg/core.py"], "use": "words"}
        with patch.object(source_reference, "describe", return_value=named):
            record = source_reference.provide(self.config, self.authoring)
        self.assertEqual((sorted(record["sha256"]), self.held(), self.index()["files"]),
                         (["pkg/core.py"], ["pkg/core.py"], ["pkg/core.py"]))
        self.assertTrue(source_reference.withdraw(self.authoring, record))
        # By itself the choice holds none of them either.
        record = source_reference.provide(self.config, self.authoring)
        self.assertEqual(self.held(), ["pkg/__init__.py", "pkg/core.py", "pkg/deep.py", "pkg/extra.py"])
        self.assertTrue(source_reference.withdraw(self.authoring, record))

    def test_the_jobs_record_is_read_at_every_call_so_what_an_authorization_adds_is_withheld_from_the_next(self):
        # An authorization may append a check that runs a module by name, or reads a file: the job's record of
        # what the verifier keeps then grows (job_tools.contract), after the seal and between two author calls.
        self.feedback(controller_request={"capabilities": ["core"]})
        record = source_reference.provide(self.config, self.authoring)
        self.assertEqual(sorted(record["sha256"]), ["pkg/__init__.py", "pkg/core.py", "pkg/io.py", "pkg/tables.json"])
        source_reference.withdraw(self.authoring, record)
        self.seal(protected_files=["pkg/tables.json"], frozen_test_modules=["pkg/io.py"])
        record = source_reference.provide(self.config, self.authoring)
        self.assertEqual((sorted(record["sha256"]), self.held()), (["pkg/__init__.py", "pkg/core.py"],) * 2)
        self.assertEqual(self.index()["files"], ["pkg/__init__.py", "pkg/core.py"])
        source_reference.withdraw(self.authoring, record)

    def test_nothing_is_lent_where_the_seal_cannot_be_read_or_no_file_may_be(self):
        (self.job / "rewrite-state.json").unlink()
        self.assertIsNone(source_reference.provide(self.config, self.authoring))
        (self.job / "rewrite-state.json").write_text("{}")  # no list of protected paths: not a seal's record
        self.assertIsNone(source_reference.provide(self.config, self.authoring))
        self.seal(protected_files=sorted(PLAN["size_measurement"]["inventory"]))
        self.assertIsNone(source_reference.provide(self.config, self.authoring))
        self.assertFalse((self.authoring / source_reference.DIRECTORY).exists())
        self.assertFalse((self.authoring / source_reference.INDEX).exists())
        self.assertIsNone(source_reference.granted(self.job))

    def test_what_an_interrupted_call_left_is_cleared_before_the_next_one(self):
        self.feedback(controller_request={"capabilities": ["extra"]})
        source_reference.provide(self.config, self.authoring)  # never withdrawn: the call was interrupted
        self.feedback(controller_request={"capabilities": ["io"]})
        record = source_reference.provide(self.config, self.authoring)
        self.assertEqual(self.held(), ["pkg/__init__.py", "pkg/io.py"])
        self.assertEqual(self.index()["capabilities"], ["io"])
        self.assertTrue(source_reference.withdraw(self.authoring, record))

    def test_an_author_that_changed_removed_or_added_a_reference_file_is_noticed(self):
        self.feedback(controller_request={"capabilities": ["extra"]})
        for change in ("edit", "remove", "add"):
            with self.subTest(change=change):
                record = source_reference.provide(self.config, self.authoring)
                reference = self.authoring / source_reference.DIRECTORY
                for path in [reference, reference / "pkg", reference / "pkg" / "extra.py"]:
                    path.chmod(0o700)
                if change == "edit":
                    (reference / "pkg" / "extra.py").write_text("EXTRA = 2\n")
                elif change == "remove":
                    (reference / "pkg" / "extra.py").unlink()
                else:
                    (reference / "pkg" / "more.py").write_text("X = 1\n")
                self.assertFalse(source_reference.withdraw(self.authoring, record))
                self.assertFalse(reference.exists())
        # The index is the author's to read and no file of the original: one it rewrote is removed and that is all.
        record = source_reference.provide(self.config, self.authoring)
        (self.authoring / source_reference.INDEX).write_text("{}")
        self.assertTrue(source_reference.withdraw(self.authoring, record))
        self.assertFalse((self.authoring / source_reference.INDEX).exists())
        # Also one it replaced by a directory, a locked one or a link. Before: removing it raised an error
        # that was no refusal of the call, and every later call in the workspace raised it again.
        index = self.authoring / source_reference.INDEX
        for made in ("directory", "locked", "link"):
            with self.subTest(index=made):
                record = source_reference.provide(self.config, self.authoring)
                index.unlink()
                if made == "link":
                    index.symlink_to(self.original / "secret.txt")
                else:
                    (index / "inner").mkdir(parents=True)
                    (index / "inner" / "file").write_text("x")
                    if made == "locked":
                        (index / "inner").chmod(0)
                self.assertTrue(source_reference.withdraw(self.authoring, record))
                self.assertFalse(index.exists() or index.is_symlink())
                self.assertEqual((self.original / "secret.txt").read_text(), "not measured\n")  # the link went, not its target
                again = source_reference.provide(self.config, self.authoring)  # and the next call is lent its files
                self.assertEqual(self.index()["capabilities"], ["extra"])
                self.assertTrue(source_reference.withdraw(self.authoring, again))

    def test_files_the_author_made_unreadable_are_removed_all_the_same(self):
        # Before: the files were read before they were removed. One the author had made unreadable
        # raised first, and the originals stayed in the workspace.
        self.feedback(controller_request={"capabilities": ["extra"]})
        for locked in ("file", "folder", "top"):
            with self.subTest(locked=locked):
                record = source_reference.provide(self.config, self.authoring)
                reference = self.authoring / source_reference.DIRECTORY
                target = {"file": reference / "pkg" / "extra.py", "folder": reference / "pkg", "top": reference}[locked]
                for path in [reference, reference / "pkg"]:
                    path.chmod(0o700)
                target.chmod(0)
                self.assertFalse(source_reference.withdraw(self.authoring, record))
                self.assertFalse(reference.exists())

    def test_recovery_clears_every_workspace_of_the_job(self):
        # Before: only the job's own workspace was cleared; an implementation workspace's author
        # gets its reference through the same call and could be left with one after a kill.
        for name in ("authoring", "implementation-workspaces/w1/authoring", "implementation-workspaces/w2/authoring"):
            left = self.job / name / source_reference.DIRECTORY
            left.mkdir(parents=True)
            (left / "core.py").write_text("the original\n")
            (left / "core.py").chmod(0o440)
            left.chmod(0o550)
            (self.job / name / source_reference.INDEX).write_text("{}")
        source_reference.clear_job(self.job)
        self.assertEqual([path for path in self.job.rglob("reference*") if path.exists()], [])

    def test_the_job_keeps_each_call_with_what_it_opened_for_its_delivery(self):
        self.feedback(controller_request={"capabilities": ["extra"], "scope": "scope-2"})
        first = source_reference.provide(self.config, self.authoring, mode="initial")
        source_reference.withdraw(self.authoring, first)
        source_reference.close(self.config, first, opened=7, overlap_percent=12)  # more than it was lent: a runner's word
        workspace = self.job / "implementation-workspaces" / "w1" / "authoring"
        (workspace / ".nanolize-rewrite").mkdir(parents=True)
        second = source_reference.provide(self.config, workspace, mode="behavior_repair")
        source_reference.withdraw(workspace, second)
        source_reference.close(self.config, second)  # an owner's runner says nothing
        # A record of the setting that lent files to repairs alone is another format, and is not counted.
        (self.job / source_reference.RECORDS / "old.json").write_text(json.dumps(
            {"schema_version": 1, "capabilities": ["core"], "files": 1, "sha256": {"pkg/core.py": "0" * 64}}))
        granted = source_reference.granted(self.job)
        self.assertEqual((granted["author_calls"], granted["files"], granted["capabilities"]),
                         (2, 6, ["app", "core", "deep", "extra", "io"]))
        self.assertEqual(granted["calls"], [
            {"call": first["id"], "workspace": "job", "mode": "initial", "scope": "scope-2", "capabilities": ["extra"],
             "files": 1, "bytes": len("EXTRA = 1\n"), "omitted": 0, "opened": 1, "overlap_percent": 12},
            {"call": second["id"], "workspace": "w1", "mode": "behavior_repair", "scope": None,
             "capabilities": ["app", "core", "deep", "extra", "io"], "files": 6, "bytes": second["bytes"], "omitted": 0,
             "opened": None, "overlap_percent": None}])


class OpenedTests(unittest.TestCase):
    """How many of the lent files a session opened, as its commands and reading tools name them."""
    FILES = ["pkg/core.py", "pkg/core.pyi", "pkg/io.py", "pkg/sub/core.py"]
    HERE = ".nanolize-rewrite/reference"

    def named(self, *texts, where=None, **how):
        found = set()
        for text in texts:
            runners.named_references(text, self.FILES, found, where, **how)
        return sorted(found)

    def test_a_file_counts_once_a_tool_call_names_it_by_its_path_in_the_workspace(self):
        self.assertEqual(self.named("/w/authoring/.nanolize-rewrite/reference/pkg/core.py", command=False), ["pkg/core.py"])
        self.assertEqual(self.named("sed -n 1,40p .nanolize-rewrite/reference/pkg/io.py; cat .nanolize-rewrite/reference/pkg/sub/core.py"),
                         ["pkg/io.py", "pkg/sub/core.py"])
        # A longer path that starts the same is another file, and so is a directory whose name goes on.
        self.assertEqual(self.named("cat .nanolize-rewrite/reference/pkg/core.pyi"), ["pkg/core.pyi"])
        self.assertEqual(self.named("cat pkg/core.py", "cat .nanolize-rewrite/reference.json .nanolize-rewrite/reference-old/pkg/io.py",
                                    "cat my.nanolize-rewrite/reference/pkg/io.py", None, 7), [])
        self.assertEqual(self.named("cat .nanolize-rewrite/reference/pkg/core.py.orig; grep -n x .nanolize-rewrite/reference/pkg/core.py:12"),
                         ["pkg/core.py"])
        self.assertEqual(self.named("cat .nanolize-rewrite/reference/pkg/../pkg/./io.py .nanolize-rewrite/reference/../contract.json"),
                         ["pkg/io.py"])

    def test_a_name_after_a_cd_into_the_lent_directory_is_a_path_from_there(self):
        # A real run: the first author call was on record with 0 of 9 files opened. Its session had run
        # `cd <workspace>/.nanolize-rewrite/reference/src/dotenv && cat main.py`, then `cat parser.py variables.py`
        # in the next command, and so on through every lent file: no command spelled a lent file's whole path.
        self.assertEqual(self.named("cd /w/authoring/.nanolize-rewrite/reference/pkg && cat core.py"), ["pkg/core.py"])
        self.assertEqual(self.named(f"cd {self.HERE} && sed -n 1,9p pkg/io.py | head -3"), ["pkg/io.py"])
        self.assertEqual(self.named("cd /w/authoring/.nanolize-rewrite && cat knowledge/overview.md reference.json reference/pkg/sub/core.py"),
                         ["pkg/sub/core.py"])
        self.assertEqual(self.named(f"cd {self.HERE}/pkg/sub; cat ../io.py ../../../contract.json ../../../../core.py"), ["pkg/io.py"])
        self.assertEqual(self.named(f"pushd {self.HERE}/pkg > /dev/null && cat core.pyi"), ["pkg/core.pyi"])
        self.assertEqual(self.named(f"/bin/bash -lc 'cd {self.HERE}/pkg && cat core.py 2>&1 | head -40'"), ["pkg/core.py"])  # codex's commands
        # A shell that keeps its working directory between commands is read with it (``where``); without, each
        # command starts in the workspace.
        moved = f"cd /w/authoring/{self.HERE}/pkg && cat core.py"
        self.assertEqual(self.named(moved, "cat io.py sub/core.py; cat -A missing.py", where={}), ["pkg/core.py", "pkg/io.py", "pkg/sub/core.py"])
        self.assertEqual(self.named(moved, "cat io.py sub/core.py"), ["pkg/core.py"])
        # Out of the lent directory again: the same names are the workspace's drafts.
        for back in ("cd /w/authoring", "cd ../../..", "cd /w/authoring/pkg", "cd", "cd -", "cd ~/x", 'cd "$HOME"', "popd"):
            with self.subTest(back=back):
                self.assertEqual(self.named(f"cd /w/authoring/{self.HERE}/pkg", back + " && cat core.py io.py", "cat core.pyi", where={}), [])
        self.assertEqual(self.named("cd /w/authoring/pkg && cat core.py io.py", where={}), [])

    def test_a_pattern_and_a_directory_name_the_lent_files_they_reach(self):
        self.assertEqual(self.named(f"cat {self.HERE}/pkg/*.py"), ["pkg/core.py", "pkg/io.py"])  # a pattern stays within one name
        self.assertEqual(self.named(f"head -5 {self.HERE}/pkg/{{core,io}}.py"), ["pkg/core.py", "pkg/io.py"])
        self.assertEqual(self.named(f"cat {self.HERE}/*/sub/c?re.py"), ["pkg/sub/core.py"])
        self.assertEqual(self.named(f"grep -c x {self.HERE}/**/*.py"), self.FILES)
        # A directory given to something that reads: every lent file under it. Before, a search over the whole
        # directory named none, and the record said that nothing had been consulted.
        self.assertEqual(self.named(f"grep -rn read {self.HERE}/"), self.FILES)
        self.assertEqual(self.named(f"cp -r {self.HERE}/pkg/sub /tmp/x"), ["pkg/sub/core.py"])
        self.assertEqual(self.named(f"cd {self.HERE}/pkg && grep -rn read ."), self.FILES)
        self.assertEqual(self.named(f"/w/authoring/{self.HERE}/pkg/sub", command=False), ["pkg/sub/core.py"])  # a search tool's directory
        self.assertEqual(self.named(f"/w/authoring/{self.HERE}", command=False), self.FILES)
        # A script the command carries: what its lines name. The real run's session counted the lines its drafts
        # shared with the lent files this way.
        script = ("python3 - <<'EOF'\nimport glob\norig = set()\n"
                  f"for f in glob.glob('{self.HERE}/pkg/*.py'):\n    orig.update(open(f))\nEOF\nls")
        self.assertEqual(self.named(script), ["pkg/core.py", "pkg/io.py"])
        self.assertEqual(self.named(f"python3 -c \"import os; print(sum(len(f) for _, _, f in os.walk('{self.HERE}')))\""), self.FILES)
        # A here-document's lines move no working directory.
        self.assertEqual(self.named(f"cat > run.sh <<EOF\ncd {self.HERE}/pkg\nEOF", "cat core.py", where={}), [])

    def test_a_command_that_only_lists_or_sizes_names_nothing(self):
        for listing in (f"ls -la {self.HERE}/pkg/core.py", f"find src {self.HERE} -type f | head -100", f"wc -c {self.HERE}/pkg/*",
                        f"du -sh {self.HERE}", f"test -d {self.HERE} && echo yes", f"if [ -f {self.HERE}/pkg/io.py ]; then echo there; fi",
                        f"cd {self.HERE}/pkg", f"cd {self.HERE}/pkg && ls -la . .. && wc -l *.py", f"find {self.HERE} -type f | xargs wc -l",
                        f"find {self.HERE} -name '*.py' -exec wc -c {{}} +", f"echo $(ls {self.HERE})", f"stat {self.HERE}/pkg/io.py 2>&1 | tail -2",
                        f"/usr/bin/find {self.HERE} -newer core.py | sort | wc -l"):
            with self.subTest(command=listing):
                self.assertEqual(self.named(listing), [])
        # Unless what it lists is handed to a command that reads.
        self.assertEqual(self.named(f"find {self.HERE}/pkg/sub -type f | xargs -n 1 cat"), ["pkg/sub/core.py"])
        self.assertEqual(self.named(f"find {self.HERE}/pkg/sub -type f -exec cat {{}} +"), ["pkg/sub/core.py"])
        self.assertEqual(self.named(f"find {self.HERE}/pkg/sub -type f | while read f; do cat \"$f\"; done"), ["pkg/sub/core.py"])
        self.assertEqual(self.named(f"cat $(find {self.HERE}/pkg/sub -type f)"), ["pkg/sub/core.py"])
        self.assertEqual(self.named(f"echo \"$(cat {self.HERE}/pkg/io.py)\""), ["pkg/io.py"])
        self.assertEqual(self.named(f"ls {self.HERE}/pkg && cat {self.HERE}/pkg/io.py 2>&1 | head"), ["pkg/io.py"])

    def test_the_harness_reads_the_adapters_count_or_codexs_own_commands_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as directory:
            log, record = Path(directory) / "runner.log", {"sha256": dict.fromkeys(self.FILES, "0" * 64)}
            log.write_text("an earlier call\n" + json.dumps({"type": "nanolize.reference", "opened": 4}) + "\n")
            offset = log.stat().st_size
            self.assertIsNone(execution._reference_opened(log, offset, record))  # what an earlier call said is not this one's
            self.assertEqual(execution._reference_opened(log, 0, record), 4)
            with log.open("a") as stream:
                stream.write("plain text\n{broken\n" + json.dumps({"type": "item.completed", "item": {
                    "type": "command_execution", "command": "cat .nanolize-rewrite/reference/pkg/io.py"}}) + "\n"
                    + json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": ".nanolize-rewrite/reference/pkg/core.py"}}) + "\n")
            self.assertEqual(execution._reference_opened(log, offset, record), 1)  # codex's events: the commands it ran
            with log.open("a") as stream:  # each of them a shell of its own, which starts in the workspace
                stream.write("".join(json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": command}}) + "\n"
                                     for command in ("/bin/bash -lc 'cd .nanolize-rewrite/reference/pkg && cat core.py'",
                                                     "/bin/bash -lc 'cat core.pyi'", "/bin/bash -lc 'ls .nanolize-rewrite/reference/pkg/sub'")))
            self.assertEqual(execution._reference_opened(log, offset, record), 2)
            with log.open("a") as stream:
                stream.write(json.dumps({"type": "nanolize.reference", "opened": 2}) + "\n")
            self.assertEqual(execution._reference_opened(log, offset, record), 2)  # an adapter's own count comes first
            self.assertIsNone(execution._reference_opened(log, log.stat().st_size, record))  # an owner's runner: no word
            self.assertIsNone(execution._reference_opened(log, 0, None))


LOOK = ("reference = control / 'reference'\n"
        "held = {p.relative_to(reference).as_posix(): p.read_text() for p in sorted(reference.rglob('*')) if p.is_file()} "
        "if reference.is_dir() else None\n"
        "locked = held is not None and not any(p.stat().st_mode & 0o222 for p in reference.rglob('*'))\n"
        "index = json.loads((control / 'reference.json').read_text()) if (control / 'reference.json').exists() else None\n"
        "(control / ('lent-' + str(n) + '.json')).write_text(json.dumps({'reference': held, 'index': index, 'locked': locked}))\n")


class JobTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def run_job(self, tamper=False, say=None, **options):
        """A fixed job whose first author call regresses core.py. Every call records what the
        reference directory held; later calls write the correct core.py."""
        self.runner.write_text(
            "from pathlib import Path\nimport json, sys\n"
            "root, control = map(Path, sys.argv[1:3]); prompt = sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n)); (control / ('prompt-' + str(n))).write_text(prompt)\n"
            + LOOK
            + ("if held:\n    target = reference / 'core.py'; target.chmod(0o600); target.write_text('changed\\n')\n" if tamper else "")
            + ("print(json.dumps({'type': 'nanolize.reference', 'opened': %d}))\n" % say if say is not None else "")
            + f"(root / 'core.py').write_text({fixture.BAD!r} if n == 1 else {fixture.GOOD!r})\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n")
        controller = self.controller(**options)
        job, config = self.direct_job(controller)
        return controller, job, config

    def lent(self, job, number):
        return json.loads(self.control(job, "lent-%d.json" % number).read_text())

    def test_every_call_from_the_first_reads_the_original_of_its_capabilities_and_no_test(self):
        controller, job, config = self.run_job(say=1)
        self.assertNotIn("source_reference", config)  # no setting: there is one way
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        first, second = self.lent(job, 1), self.lent(job, 2)
        # Before: the first implementation was lent nothing, and a repair only what its failed check named.
        for call in (first, second):
            self.assertEqual(call["reference"], {"core.py": self.original_source.decode()})  # no test, no file left out
            self.assertTrue(call["locked"])
            self.assertEqual((call["index"]["directory"], call["index"]["files"]), (".nanolize-rewrite/reference", ["core.py"]))
            self.assertEqual(call["index"]["capabilities"], ["app", "core"])
        # Gone once the author ended; never part of the candidate; on record call by call.
        self.assertFalse(self.control(job, "reference").exists())
        self.assertFalse(self.control(job, "reference.json").exists())
        self.assertFalse((self.private(job, "worktree") / ".nanolize-rewrite").exists())
        granted = source_reference.granted(self.private(job, "."))
        self.assertEqual((granted["author_calls"], granted["files"], granted["capabilities"]), (2, 1, ["app", "core"]))
        self.assertEqual([(call["workspace"], call["mode"], call["files"], call["omitted"], call["opened"])
                          for call in granted["calls"]],
                         [("job", "initial", 1, 0, 1), ("job", "behavior_repair", 1, 0, 1)])
        self.assertNotIn("core.py", json.dumps(granted))  # ids and counts: no path leaves the job's private records
        # The prompt says where the files are and what they are not for.
        prompt = self.control(job, "prompt-1").read_text()
        self.assertIn("the original files you are lent for this call: read-only, under .nanolize-rewrite/reference/", prompt)
        self.assertIn("Do not copy source files, function bodies, comments or docstrings from .nanolize-rewrite/reference/",
                      prompt)
        self.assertIn("Do not read outside this workspace", prompt)
        for gone in ("Use only", "source_reference", "from the frozen semantic knowledge alone", "A repair call may add"):
            self.assertNotIn(gone, prompt)
        self.assertNotIn("source_reference", json.loads(self.control(job, "feedback.json").read_text()))

    def test_an_owners_runner_that_says_nothing_is_on_record_without_a_count(self):
        controller, job, config = self.run_job()
        execution._pipeline(config)
        granted = source_reference.granted(self.private(job, "."))
        self.assertEqual([call["opened"] for call in granted["calls"]], [None, None])

    def test_the_reference_leaves_with_the_author_even_when_its_usage_cannot_be_recorded(self):
        # Before: the usage line was written first, so a failed write left the original in the workspace.
        controller, job, config = self.run_job()
        with patch.object(execution, "_record_usage", side_effect=OSError("No space left on device")):
            execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(self.lent(job, 2)["reference"], {"core.py": self.original_source.decode()})
        self.assertFalse(self.control(job, "reference").exists())

    def test_an_author_that_rewrites_the_reference_ends_the_job(self):
        controller, job, config = self.run_job(tamper=True)
        with self.assertRaisesRegex(execution.CheckpointInvalid, "read-only original files"):
            execution._pipeline(config)
        self.assertFalse(self.control(job, "reference").exists())

    def test_a_job_cannot_be_started_with_the_setting_of_earlier_versions(self):
        with self.assertRaises(TypeError):
            self.controller(source_reference="never")


# An author that leaves a file under the name of the fixed pipeline's session file.
STRAY = ("if 'stray' in actions: (control / 'scope.json').write_text(json.dumps("
         "{'session': 1, 'sessions': 2, 'scope': 'scope-9', 'capabilities': ['app'], 'rule': 'Write only this.'}))\n")


class ControllerJobTests(candidates.NextJob, unittest.TestCase):
    def start(self, **options):
        with patch.object(candidates, "RUNNER", candidates.RUNNER.replace("actions = ", LOOK + "actions = ", 1) + STRAY):
            super().start(**options)

    def lent(self, number):
        return json.loads((self.job_dir / "authoring" / ".nanolize-rewrite" / ("lent-%d.json" % number)).read_text())

    def test_a_call_of_every_role_reads_the_original_of_what_it_names(self):
        self.start(max_attempts=6)
        # Before: an implement call read nothing, whatever had failed, and a repair what its failed check named.
        self.call("run_agent", role="implement", instructions="bad", capabilities=["core"])
        first = self.lent(1)
        self.assertEqual((first["reference"], first["locked"]), ({"core.py": self.original_source.decode()}, True))
        self.assertEqual((first["index"]["capabilities"], first["index"]["ancestors"]), (["core"], ["app"]))
        self.assertNotIn("source_reference", self.seen(1))
        self.assertEqual(self.call("save_candidate", reason="A first implementation")["outcome"], "done")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        self.call("run_agent", role="repair", instructions="good")
        self.assertEqual(self.lent(2)["index"]["capabilities"], ["app", "core"])  # no capability named: the whole selection
        self.call("run_agent", role="reviewer", instructions="reports")
        self.assertEqual(self.lent(3)["reference"], {"core.py": self.original_source.decode()})
        granted = source_reference.granted(self.job_dir)
        self.assertEqual([(call["mode"], call["capabilities"], call["files"]) for call in granted["calls"]],
                         [("initial", ["core"], 1), ("behavior_repair", ["app", "core"], 1), ("review", ["app", "core"], 1)])
        self.assertFalse((self.job_dir / "authoring" / source_reference.DIRECTORY).exists())
        self.assertFalse((self.job_dir / "authoring" / source_reference.INDEX).exists())

    def test_a_scope_file_an_author_left_says_nothing_to_the_next_call(self):
        # The fixed pipeline writes scope.json for one session of a first implementation and removes it again.
        # The file is no frozen input, and whether a call is such a session was read from its presence: one an
        # author left there put the session's note into the next call's prompt ("This session writes one
        # scope ...; write only what belongs to this scope").
        self.start(max_attempts=4)
        control = self.job_dir / "authoring" / ".nanolize-rewrite"
        self.call("run_agent", role="implement", instructions="bad stray", capabilities=["core"])
        self.assertTrue((control / "scope.json").is_file())
        self.call("run_agent", role="implement", instructions="good", capabilities=["core"])
        self.assertNotIn("scope.json", (control / "prompt-2").read_text())
        # Nor does it name what the call is lent: the request does.
        self.assertEqual((self.lent(2)["index"]["capabilities"], self.lent(2)["reference"]),
                         (["core"], {"core.py": self.original_source.decode()}))
        self.assertEqual([call["scope"] for call in source_reference.granted(self.job_dir)["calls"]], [None, None])

    def test_what_a_killed_call_left_behind_is_removed_when_the_job_is_recovered(self):
        self.start()
        left = self.job_dir / "authoring" / source_reference.DIRECTORY
        left.mkdir(parents=True)
        (left / "core.py").write_text("the original\n")
        (left / "core.py").chmod(0o440)
        left.chmod(0o550)
        (self.job_dir / "authoring" / source_reference.INDEX).write_text("{}")
        execution._recover_checkpoint(self.config)
        self.assertFalse(left.exists())
        self.assertFalse((self.job_dir / "authoring" / source_reference.INDEX).exists())

    def test_no_tool_takes_capabilities_to_lend(self):
        # Before: a controller could add capabilities to what a repair reads (reference_capabilities).
        from nanolize.job_tools import TOOLS
        self.assertEqual([name for name, entry in TOOLS.items() if "reference_capabilities" in entry.params["properties"]], [])
        self.start()
        with self.assertRaises(ValueError):  # no such parameter
            self.call("run_agent", role="repair", instructions="good", reference_capabilities=["core"])


# A C++ project of four capabilities, each a scope of its own (the plan says how it is cut): a codec of three
# headers, an encoder that includes the codec's header, a tool that includes the encoder's, and an extra file that
# includes two of the codec's headers and declares no dependency on it.
CPP_FILES = {"src/codec.h": 60, "src/tables.h": 20, "src/detail.h": 10, "src/encoder.cpp": 60, "src/encoder.h": 30,
             "src/tool.cpp": 90, "src/extra.cpp": 90}
CPP = {"selection": {"kept": ["codec", "encoder", "tool", "extra"]},
       "manifest": {"capabilities": [{"id": "codec"}, {"id": "encoder", "depends_on": ["codec"]},
                                     {"id": "tool", "depends_on": ["encoder"]}, {"id": "extra"}]},
       "capabilities": [{"id": "codec", "files": ["src/codec.h", "src/tables.h", "src/detail.h"]},
                        {"id": "encoder", "files": ["src/encoder.cpp", "src/encoder.h"], "depends_on": ["codec"]},
                        {"id": "tool", "files": ["src/tool.cpp"], "depends_on": ["encoder"]},
                        {"id": "extra", "files": ["src/extra.cpp"]}],
       "size_measurement": {"inventory": {name: {"tokens": count} for name, count in CPP_FILES.items()}},
       "file_imports": {},
       "scopes": {"rule": 2, "max_tokens": 100, "includes": {
           "src/codec.h": ["src/detail.h", "src/tables.h"], "src/encoder.cpp": ["src/codec.h", "src/encoder.h"],
           "src/encoder.h": ["src/codec.h"], "src/tool.cpp": ["src/encoder.h"],
           "src/extra.cpp": ["src/codec.h", "src/tables.h"]}}}


class UnseenTests(unittest.TestCase):
    """A first draft of a job in parallel mode that other scopes are written beside is told which lent files it
    and the other authors write without a sight of each other's work."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.original, self.job = self.base / "original", self.base / "job"
        for name in CPP_FILES:
            (self.original / name).parent.mkdir(parents=True, exist_ok=True)
            (self.original / name).write_text("// " + name + "\n")
        self.authoring = self.job / "authoring"
        self.control = self.authoring / ".nanolize-rewrite"
        self.control.mkdir(parents=True)
        self.config = {"root": str(self.original), "job_dir": str(self.job), "size_measurement": CPP["size_measurement"]}
        (self.job / "plan.json").write_text(json.dumps(CPP))
        (self.job / "rewrite-state.json").write_text(json.dumps({"mode": "rewrite", **OPEN}))

    def told(self, scope, capabilities, beside=None, role="implement", session=False, **brief):
        """The index of a call for ``scope`` and the call's record. ``beside``: the scopes its brief names as
        written in the same group (as a job in parallel mode's brief does); ``brief``: its other fields."""
        if beside is not None:
            brief["written_beside"] = {"scopes": beside, "note": "the scopes of the group"}
        (self.control / "feedback.json").write_text(json.dumps({
            "controller_request": {"role": role, "capabilities": capabilities, "scope": scope}, "scope_brief": brief}))
        record = source_reference.provide(self.config, self.authoring, session=session)
        index = json.loads((self.authoring / source_reference.INDEX).read_text())
        source_reference.withdraw(self.authoring, record)
        return index, record

    def test_a_header_and_the_file_that_includes_it_are_named_to_the_two_authors_that_write_them_at_once(self):
        from nanolize import prompts, scopes
        self.assertEqual([(scope["id"], scope["capabilities"]) for scope in scopes.partition(CPP)], [
            ("scope-1", ["codec"]), ("scope-2", ["extra"]), ("scope-3", ["encoder"]), ("scope-4", ["tool"])])
        group = lambda own: [name for name in ("scope-1", "scope-2", "scope-3", "scope-4") if name != own]  # noqa: E731
        note = prompts.text("author.source_reference.unseen")
        # The codec's author: two of its headers are included by files that the other authors of the group
        # write from the original, the one that three such files include first. The third is included by its
        # own file alone.
        index, record = self.told("scope-1", ["codec"], group("scope-1"))
        self.assertEqual(index["unseen"], {"note": note, "imported_by_them": ["src/codec.h", "src/tables.h"]})
        self.assertEqual(record["unseen"], {"imported_by_them": 2})
        # A list that is cut says how many files more, and the record counts them all.
        with patch.object(source_reference, "MAX_UNSEEN_OWN", 1):
            index, record = self.told("scope-1", ["codec"], group("scope-1"))
        self.assertEqual((index["unseen"]["imported_by_them"], index["unseen"]["omitted_imported_by_them"], record["unseen"]),
                         (["src/codec.h"], 1, {"imported_by_them": 2}))
        # The encoder's author: the tool includes its header, and its own files include the codec's, which it
        # is lent and of whose scope its workspace holds nothing.
        index, record = self.told("scope-3", ["encoder"], group("scope-3"))
        self.assertEqual(index["unseen"], {"note": note, "imported_by_them": ["src/encoder.h"],
                                           "imported_from_them": ["src/codec.h"]})
        self.assertEqual(record["unseen"], {"imported_by_them": 1, "imported_from_them": 1})
        # Only a lent file is named: extra includes the codec's headers and declares no dependency on it, so
        # they are not lent to its call, and nothing includes extra's file.
        index, record = self.told("scope-2", ["extra"], group("scope-2"))
        self.assertEqual((index["files"], "unseen" in index, "unseen" in record), (["src/extra.cpp"], False, False))
        # Nor a file of its own scope that the seal keeps from every author: the codec's call is not lent the
        # header then, and its index names no file its author cannot open.
        (self.job / "rewrite-state.json").write_text(json.dumps({"mode": "rewrite", **OPEN, "protected_files": ["src/codec.h"]}))
        index, record = self.told("scope-1", ["codec"], group("scope-1"))
        self.assertEqual((index["files"], index["unseen"]["imported_by_them"]),
                         (["src/detail.h", "src/tables.h"], ["src/tables.h"]))
        for said in ("as the original declares it", "a header's declarations", "never see what you write here",
                     "of which your workspace holds no file", "count the files that a list leaves out"):
            self.assertIn(said, note)

    def test_a_file_that_only_a_scope_written_later_imports_is_not_named_and_one_of_a_later_scope_is(self):
        # The first of two groups holds the codec and the encoder; the tool is written after them. Its author
        # finds the encoder's new header in its workspace, so the encoder's author is told nothing of that header.
        # Before, a file that any scope not written yet imports was named, "because their code is written against
        # the original's version": of 151 files named so to the first group's authors of nine plans, 35 were
        # imported by the second group alone.
        self.assertEqual({key: value for key, value in self.told("scope-3", ["encoder"], ["scope-1"])[0]["unseen"].items()
                          if key != "note"}, {"imported_from_them": ["src/codec.h"]})
        # The other way a later scope counts: the encoder is written beside the tool, and the codec, whose
        # header its files include, after both. Nothing of the codec is in the workspace: against the original.
        self.assertEqual({key: value for key, value in self.told("scope-3", ["encoder"], ["scope-4"])[0]["unseen"].items()
                          if key != "note"}, {"imported_by_them": ["src/encoder.h"], "imported_from_them": ["src/codec.h"]})
        # A scope's own files are no other author's: the codec's header that its own file includes is not named,
        # whatever the list of the group holds, and the one that only extra includes is not while extra is written later.
        self.assertEqual({key: value for key, value in self.told("scope-1", ["codec"], ["scope-1", "scope-3"])[0]["unseen"].items()
                          if key != "note"}, {"imported_by_them": ["src/codec.h"]})

    def test_a_scope_is_written_where_the_workspace_holds_one_of_its_files(self):
        group = ["scope-2", "scope-4"]  # extra and the tool are written beside the encoder; the codec is not of the group
        lists = lambda beside=group: {key: value for key, value in self.told("scope-3", ["encoder"], beside)[0].get(  # noqa: E731
            "unseen", {}).items() if key != "note"}
        # The codec was written before, and its author folded the header the encoder includes into another file:
        # the workspace holds one of the scope's paths. Its work is there to read, and the header is not named.
        # Before, the question was asked of the file: a header its author had merged away was "not written yet"
        # to every later call, which was told to leave the writing of it to a call that would never come.
        (self.authoring / "src").mkdir()
        (self.authoring / "src" / "detail.h").write_text("// all of the codec\n")
        self.assertEqual(lists(), {"imported_by_them": ["src/encoder.h"]})
        # A scope of the call's own group is written NOW, whatever the workspace holds of it: where a controller
        # has the codec written again beside the encoder (or an earlier author left a file at one of its paths),
        # the encoder's author reads an earlier draft that the codec's author replaces at the same time. Before,
        # the workspace was asked of such a scope too: the encoder's author was told nothing, and the codec's
        # that its readers write against the original.
        self.assertEqual(lists(["scope-1", *group]), {"imported_by_them": ["src/encoder.h"], "imported_from_them": ["src/codec.h"]})
        # A link at a path is no file an author wrote: the scope is not written.
        (self.authoring / "src" / "detail.h").unlink()
        (self.authoring / "src" / "detail.h").symlink_to(self.original / "src" / "detail.h")
        self.assertEqual(lists(), {"imported_by_them": ["src/encoder.h"], "imported_from_them": ["src/codec.h"]})
        # The same for the files others read of this call's scope: the tool is of the group, whatever an earlier
        # draft of it left in the workspace, and its author does not see what this call writes.
        (self.authoring / "src" / "tool.cpp").write_text("// an earlier draft\n")
        self.assertEqual(lists()["imported_by_them"], ["src/encoder.h"])

    def test_a_lent_file_that_is_in_no_scope_is_passed_over(self):
        # A file the job keeps as the original's (the manifest's carry) is lent to be read and is in no scope:
        # no author writes it. core's file imports such a file. Before this test, an index that looked up the
        # scope of every imported file passed every other one, and ended this call with a KeyError; every job on
        # a project with kept files lends some.
        measured = KEPT["size_measurement"]
        plan = {**KEPT, "scopes": {"rule": 2, "max_tokens": 60},  # every capability a scope of its own
                "size_measurement": {**measured, "inventory": {name: {"tokens": 50} for name in measured["inventory"]}}}
        from nanolize import scopes
        found = scopes._scopes(plan)
        core = next(scope["id"] for scope in found if "pkg/core.py" in scope["files"])
        for name, text in {"pkg/__init__.py": "", "pkg/core.py": "from pkg.shim import SHIM\n", "pkg/io.py": "IO = 1\n",
                           "pkg/deep.py": "DEEP = 1\n", "pkg/tables.json": "{}\n", **KEPT_FILES}.items():
            (self.original / name).parent.mkdir(parents=True, exist_ok=True)
            (self.original / name).write_text(text)
        (self.job / "plan.json").write_text(json.dumps(plan))
        (self.job / "rewrite-state.json").write_text(json.dumps({"mode": "rewrite", **KEPT_SEAL}))
        self.config["size_measurement"] = plan["size_measurement"]
        index, record = self.told(core, ["core"], [scope["id"] for scope in found if scope["id"] != core])
        self.assertEqual((index["carried_files"]["files"], "pkg/shim.py" in index["files"]), (["pkg/backend.py", "pkg/shim.py"], True))
        self.assertEqual(("unseen" in index, "unseen" in record), (False, False))

    def test_a_file_that_is_listed_and_not_copied_is_not_named(self):
        # What a call is lent is what was copied: a link in the original is copied to no author, and a file that
        # the limit of bytes cut is not there either. Before this test, an index that named every listed file
        # passed every other test.
        group = ["scope-1", "scope-2", "scope-4"]
        (self.original / "src" / "codec.h").unlink()
        (self.original / "src" / "codec.h").symlink_to(self.original / "src" / "detail.h")
        index, _ = self.told("scope-3", ["encoder"], group)
        self.assertEqual((index["files"], {key: value for key, value in index["unseen"].items() if key != "note"}),
                         (["src/detail.h", "src/encoder.cpp", "src/encoder.h", "src/tables.h"],
                          {"imported_by_them": ["src/encoder.h"]}))
        (self.original / "src" / "codec.h").unlink()
        (self.original / "src" / "codec.h").write_text("// src/codec.h\n")
        own = sum((self.original / name).stat().st_size for name in ("src/encoder.cpp", "src/encoder.h"))
        with patch.object(source_reference, "MAX_BYTES", own):
            index, record = self.told("scope-3", ["encoder"], group)
        self.assertEqual((index["files"], record["omitted"]["limit"], "imported_from_them" in index["unseen"]),
                         (["src/encoder.cpp", "src/encoder.h"], "bytes", False))

    def test_a_job_without_the_mode_a_call_alone_a_repair_and_a_session_are_told_nothing_of_it(self):
        group = ["scope-1", "scope-2", "scope-4"]
        # A job without the parallel mode: its brief names no scopes of a group, whatever else it says of scopes
        # written at the same time and of their layers (a controller's own batch across layers has both fields).
        index, record = self.told("scope-3", ["encoder"], concurrent="others are written", concurrent_layers="of more than one layer")
        self.assertEqual(("unseen" in index, "unseen" in record), (False, False))
        # A call for one scope alone.
        self.assertNotIn("unseen", self.told("scope-3", ["encoder"])[0])
        # A repair starts from a candidate that holds every scope's files, whatever its feedback holds.
        self.assertNotIn("unseen", self.told("scope-3", ["encoder"], group, role="repair")[0])
        # A session of a fixed job is written alone, whatever a feedback left in its workspace says.
        (self.control / "scope.json").write_text(json.dumps({"session": 2, "sessions": 4, "scope": "scope-3",
                                                             "capabilities": ["encoder"]}))
        self.assertNotIn("unseen", self.told("scope-3", ["encoder"], group, session=True)[0])
        # A brief whose field is no list of scopes names none.
        for field in (["scope-1"], {"scopes": "scope-1"}, {"scopes": [1, None]}, {}):
            (self.control / "feedback.json").write_text(json.dumps({
                "controller_request": {"role": "implement", "capabilities": ["encoder"], "scope": "scope-3"},
                "scope_brief": {"written_beside": field}}))
            self.assertEqual(source_reference.asked(self.authoring)["beside"], [])
        # What the plan's tables do not hold names nothing, nor does a scope the plan has not, nor a plan that
        # cannot be cut.
        lent = list(CPP_FILES)
        bare = {key: value for key, value in CPP.items() if key not in ("scopes", "file_imports")}
        self.assertIsNone(source_reference.unseen(bare, "scope-1", ["scope-3"], lent, self.authoring))
        self.assertIsNone(source_reference.unseen(CPP, "scope-9", ["scope-3"], lent, self.authoring))
        self.assertIsNone(source_reference.unseen(CPP, "scope-3", ["scope-9"], ["src/encoder.cpp"], self.authoring))
        self.assertIsNone(source_reference.unseen({**CPP, "selection": None}, "scope-1", ["scope-3"], lent, self.authoring))

    def test_a_long_list_names_the_files_most_files_import_and_counts_the_rest(self):
        # One scope of 45 headers, the next of the files that include them: h00.h is included by one file, h01.h
        # by two, and so on. The author that has to keep what its headers declare is named forty of them, the
        # most included first; the author that reads them twelve; each is told how many more there are.
        headers = ["inc/h%02d.h" % number for number in range(45)]
        users = ["src/u%02d.cpp" % number for number in range(45)]
        plan = {"selection": {"kept": ["api", "impl"]},
                "capabilities": [{"id": "api", "files": headers}, {"id": "impl", "files": users, "depends_on": ["api"]}],
                "size_measurement": {"inventory": {name: {"tokens": 2} for name in headers + users}},
                "file_imports": {}, "scopes": {"rule": 2, "max_tokens": 100, "includes": {
                    user: headers[number:] for number, user in enumerate(users)}}}
        told = source_reference.unseen(plan, "scope-1", ["scope-2"], headers + users, self.authoring)
        self.assertEqual((told["imported_by_them"], told["omitted_imported_by_them"]), (headers[:4:-1], 5))
        self.assertNotIn("imported_from_them", told)
        told = source_reference.unseen(plan, "scope-2", ["scope-1"], headers + users, self.authoring)
        self.assertEqual((told["imported_from_them"], told["omitted_imported_from_them"]), (headers[:32:-1], 33))
        # Files that as many files import are named by path, and a list within its bound leaves nothing out.
        even = {**plan, "scopes": {**plan["scopes"], "includes": {user: headers[:12] for user in users}}}
        told = source_reference.unseen(even, "scope-1", ["scope-2"], headers + users, self.authoring)
        self.assertEqual((told["imported_by_them"], "omitted_imported_by_them" in told), (headers[:12], False))
        self.assertEqual((source_reference.MAX_UNSEEN_OWN, source_reference.MAX_UNSEEN), (40, 12))

    def test_python_imports_of_the_plans_table_count_as_includes_do(self):
        plan = {"selection": {"kept": ["base", "model"]},
                "capabilities": [{"id": "base", "files": ["pkg/base.py"]},
                                 {"id": "model", "files": ["pkg/model.py"], "depends_on": ["base"]}],
                "size_measurement": {"inventory": {"pkg/base.py": {"tokens": 90}, "pkg/model.py": {"tokens": 90}}},
                "file_imports": {"pkg/model.py": ["pkg/base.py"]}, "scopes": {"rule": 2, "max_tokens": 100}}
        lent = ["pkg/base.py", "pkg/model.py"]
        lists = lambda scope, beside, files=lent: {  # noqa: E731
            key: value for key, value in (source_reference.unseen(plan, scope, beside, files, self.authoring) or {}).items()
            if key != "note"}
        self.assertEqual(lists("scope-1", ["scope-2"]), {"imported_by_them": ["pkg/base.py"]})
        self.assertEqual(lists("scope-2", ["scope-1"]), {"imported_from_them": ["pkg/base.py"]})
        self.assertEqual(lists("scope-2", ["scope-1"], ["pkg/model.py"]), {})  # not lent: not named
        # Two scopes of ONE layer written at once: a plan whose capabilities declare nothing of each other. The
        # authors are as blind to each other as those of two layers.
        flat = {**plan, "capabilities": [{"id": "base", "files": ["pkg/base.py"]}, {"id": "model", "files": ["pkg/model.py"]}]}
        from nanolize import scopes
        self.assertEqual(scopes.layers(scopes.partition(flat)), [["scope-1", "scope-2"]])
        self.assertEqual({key: value for key, value in source_reference.unseen(
            flat, "scope-1", ["scope-2"], lent, self.authoring).items() if key != "note"}, {"imported_by_them": ["pkg/base.py"]})


class WholeTests(unittest.TestCase):
    """A part of a group that holds another capability whole (a small scope that joined it, in a plan that says how
    it is cut): the first draft is lent that capability's files before the group's."""
    FILES = {"big.py": 260, "a.py": 195, "b.py": 8, "tool.py": 100}
    PLAN = {"selection": {"kept": ["engine", "tool"]},
            "manifest": {"capabilities": [{"id": "engine"}, {"id": "tool", "depends_on": ["engine"]}]},
            "capabilities": [{"id": "engine", "files": ["big.py", "a.py", "b.py"]},
                             {"id": "tool", "files": ["tool.py"], "depends_on": ["engine"]}],
            "size_measurement": {"inventory": {name: {"tokens": count} for name, count in FILES.items()}},
            "file_imports": {"b.py": ["big.py"]}, "scopes": {"rule": 2, "max_tokens": 200}}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.original, self.job = self.base / "original", self.base / "job"
        self.original.mkdir()
        for name in self.FILES:
            (self.original / name).write_text("# " + name + "\n")
        self.authoring = self.job / "authoring"
        (self.authoring / ".nanolize-rewrite").mkdir(parents=True)
        self.config = {"root": str(self.original), "job_dir": str(self.job), "size_measurement": self.PLAN["size_measurement"]}
        (self.job / "plan.json").write_text(json.dumps(self.PLAN))
        (self.job / "rewrite-state.json").write_text(json.dumps({"mode": "rewrite", **OPEN}))

    def index(self, role="implement"):
        (self.authoring / ".nanolize-rewrite" / "feedback.json").write_text(json.dumps({
            "controller_request": {"role": role, "capabilities": ["tool", "engine"], "scope": "scope-3"}}))
        record = source_reference.provide(self.config, self.authoring)
        index = json.loads((self.authoring / source_reference.INDEX).read_text())
        source_reference.withdraw(self.authoring, record)
        return index

    def test_the_files_of_a_capability_held_whole_come_first_among_the_files_its_first_draft_is_lent(self):
        from nanolize import scopes
        self.assertEqual([(scope["capabilities"], scope["files"], scope.get("part")) for scope in scopes._scopes(self.PLAN)],
                         [(["engine"], ["big.py"], 1), (["engine"], ["a.py"], 2), (["tool", "engine"], ["tool.py", "b.py"], 3)])
        # The capabilities of a call come in the order of their names, engine's files before tool's: a limit of
        # files cut tool.py, the one file of the capability that this call alone writes, and with it the part's
        # own file list. (A group of more than 400 files does that with the real limit.)
        with patch.object(source_reference, "MAX_FILES", 2):
            index = self.index()
            self.assertEqual((sorted(index["files"]), index["part"]["files"], index["omitted_files"]),
                             (["a.py", "tool.py"], ["tool.py"], 2))
            # The call's record names the files that were cut, in the order they were to be lent.
            saved = sorted((self.job / source_reference.RECORDS).glob("*.json"), key=lambda path: json.loads(path.read_text())["order"])
            self.assertEqual(json.loads(saved[-1].read_text())["omitted"], {"limit": "files", "files": 2, "paths": ["b.py", "big.py"]})
            # A repair of the scope is lent the files in the order it always was: the division is the first draft's.
            self.assertEqual(sorted(self.index(role="repair")["files"]), ["a.py", "b.py"])
        # Without a limit in the way the call is lent what it was, in whichever order.
        self.assertEqual(sorted(self.index()["files"]), ["a.py", "b.py", "big.py", "tool.py"])


if __name__ == "__main__":
    unittest.main()
