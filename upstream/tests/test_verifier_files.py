# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The test-runner, build and lock files of an ecosystem a tree declares are the verifier's: every
candidate holds the original's, an author's own is left out, and they count on neither side of the
size comparison. A tree that does not declare the ecosystem is read as it always was."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from nanolize import code_size, repository, rewrite, verification
from nanolize.capabilities import source_inventory

IDENT = ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "-c", "commit.gpgsign=false"]
PACKAGE = json.dumps({"name": "tool", "type": "module", "scripts": {"test": "vitest run"},
                      "devDependencies": {"vitest": "^3.0.0"}}, indent=2) + "\n"
NODE = {"package.json": PACKAGE, "package-lock.json": json.dumps({"name": "tool", "lockfileVersion": 3, "packages": {}}),
        "tsconfig.json": '{"compilerOptions": {"strict": true}}\n', "tsconfig.build.json": '{"extends": "./tsconfig.json"}\n',
        "vitest.config.ts": "export default { test: { include: ['src/**/*.test.ts'] } };\n",
        "src/index.ts": "export const answer = (): number => 42;\n",
        "src/index.test.ts": "import { answer } from './index';\n", "README.md": "# tool\n"}
PYTHON = {"pyproject.toml": '[project]\nname = "tool"\n', "pytest.ini": "[pytest]\naddopts = -q\n",
          "pkg/core.py": "def f():\n    return 1\n", "tests/test_core.py": "def test_f():\n    assert True\n",
          # Files with a Node name in a project that declares no Node package: nothing of Node's holds for them.
          "tsconfig.json": '{"compilerOptions": {}}\n', "vitest.config.ts": "export default {};\n"}
OWNED = ["package-lock.json", "package.json", "tsconfig.build.json", "tsconfig.json", "vitest.config.ts"]


class Trees(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()

    def tree(self, name, files):
        root = self.base / name
        self.write(root, files)
        for arguments in (["init", "-q", "-b", "main"], ["add", "--all"], ["commit", "-qm", "Base"]):
            subprocess.run(["git", *IDENT, *arguments], cwd=root, check=True, capture_output=True)
        return root

    def write(self, root, files):
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        return root


class NamesTests(unittest.TestCase):
    def test_a_file_is_the_verifiers_by_its_name_in_a_tree_that_declares_its_ecosystem(self):
        node = verification.declared_ecosystems(NODE)
        self.assertEqual(node, frozenset({"node"}))
        self.assertEqual(verification.declared_ecosystems(PYTHON), frozenset({"python"}))
        # A manifest below the root declares too; one below a directory that is never inspected does not.
        self.assertEqual(verification.declared_ecosystems(["web/package.json", "web/src/app.ts", "pkg/core.py"]),
                         frozenset({"node"}))
        self.assertEqual(verification.declared_ecosystems(["node_modules/x/package.json", "node_modules/x/index.js",
                                                           "vendor/y/package.json", "vendor/y/index.js"]), frozenset())
        # A manifest without source of its ecosystem declares nothing: a Python project whose package.json
        # only holds a tool's scripts is read as it always was (its scripts are frozen, the rest is its author's).
        self.assertEqual(verification.declared_ecosystems(["package.json", "pyproject.toml", "pkg/core.py"]),
                         frozenset({"python"}))
        self.assertEqual(verification.declared_ecosystems(["package.json", "types/index.d.ts"]), frozenset())
        for name in (*OWNED, "packages/web/tsconfig.json", "yarn.lock", "pnpm-lock.yaml", "bun.lockb", "vite.config.mts",
                     "jsconfig.json", ".npmrc"):
            with self.subTest(name):
                self.assertTrue(verification.verifier_file(name, node))
                self.assertFalse(verification.verifier_file(name))  # no word of it where nothing declares Node
                self.assertFalse(verification.verifier_file(name, frozenset({"python"})))
        for name in ("src/index.ts", "README.md", "config.json", "src/vitest.ts"):
            self.assertFalse(verification.verifier_file(name, node), name)
        # Of the verifier's files an author is lent the manifest and the compiler's configuration to read,
        # and nothing else: no lock file, no test runner's own configuration, and nothing of Python's.
        from nanolize import ecosystems
        self.assertEqual([ecosystems.lent_to_authors(name) for name in (
            "package.json", "web/tsconfig.build.json", "jsconfig.json", "package-lock.json", "vitest.config.ts",
            "vite.config.ts", ".npmrc", "pytest.ini", "pyproject.toml")], ["node"] * 3 + [None] * 6)
        # A dedicated pytest file is the verifier's wherever it lies, as it always was.
        for declared in ((), node, frozenset({"python"})):
            self.assertTrue(verification.verifier_file("sub/pytest.ini", declared))

    def test_the_lock_files_of_bun_and_a_tool_versions_file_are_dependency_files(self):
        self.assertEqual([repository.classify(name) for name in ("bun.lock", "bun.lockb", ".tool-versions",
                                                                 "web/bun.lock", "package-lock.json", "notes.lock")],
                         ["dependency"] * 5 + ["other"])


class NodeTreeTests(Trees):
    def setUp(self):
        super().setUp()
        self.root = self.tree("node", NODE)
        self.snapshot = repository.collect_snapshot(self.root)

    def test_the_configuration_is_no_production_source_and_counts_nothing(self):
        # Before: vitest.config.ts was production source that a capability had to own and an author to
        # rewrite, and the lock file's tokens were counted as configuration against the source's.
        self.assertEqual(sorted(source_inventory(self.root)), ["src/index.ts"])
        measured = code_size.measure_code_size(self.root, snapshot=self.snapshot)
        self.assertEqual(sorted(measured["inventory"]), ["src/index.ts"])
        self.assertEqual({name: entry["category"] for name, entry in measured["excluded_files"].items()},
                         {**dict.fromkeys(OWNED, "verifier_configuration"), "README.md": "documentation",
                          "src/index.test.ts": "test"})
        self.assertEqual((measured["configuration_tokens"], measured["total_tokens"]), (0, measured["source_tokens"]))
        code_size.validate_measurement(measured, snapshot=self.snapshot)
        # A candidate that holds them unchanged counts none of them either.
        candidate = code_size.measure_code_size(self.root, snapshot=self.snapshot, original=measured)
        self.assertEqual(candidate["total_tokens"], measured["total_tokens"])

    def test_the_seal_holds_them_as_the_originals(self):
        protected = rewrite.protected_files(self.root, None, source_inventory(self.root), original={
            "snapshot": self.snapshot, "checks": [], "verification_inputs": {}})
        self.assertLessEqual(set(OWNED), set(protected))
        self.assertNotIn("src/index.ts", protected)

    def test_integration_keeps_the_originals_and_leaves_an_authors_own_out(self):
        drafts = self.write(self.base / "drafts", {
            "src/index.ts": "export const answer = () => 42;\n",
            "package.json": json.dumps({"name": "mine", "scripts": {"test": "true"}}),
            "tsconfig.json": '{"compilerOptions": {"strict": false}}\n',
            "vite.config.ts": "export default {};\n",  # a name the original does not have
            "packages/extra/tsconfig.json": "{}\n"})
        # With no protected path given: what the tree declares is integration's own to hold.
        integrated = rewrite.integrate(drafts, self.root, set())
        self.assertLessEqual({"package.json", "tsconfig.json", "vite.config.ts", "packages/extra/tsconfig.json"},
                             set(integrated["ignored_generated_files"]))
        for name in OWNED:
            self.assertEqual((self.root / name).read_text(), NODE[name], name)
        self.assertFalse((self.root / "vite.config.ts").exists())
        self.assertFalse((self.root / "packages").exists())
        self.assertEqual((self.root / "src" / "index.ts").read_text(), "export const answer = () => 42;\n")

    def test_a_changed_file_is_a_changed_setting_of_the_checks(self):
        recorded = verification.test_runner_config(self.root, self.snapshot)
        self.assertEqual(sorted(recorded["files"]), OWNED)
        (self.root / "tsconfig.json").write_text('{"compilerOptions": {"strict": false}}\n')
        (self.root / "vite.config.ts").write_text("export default {};\n")  # one that was not there
        observed = verification.test_runner_config(self.root, self.snapshot)
        issues = verification.runner_config_issues(recorded, [observed])
        self.assertEqual([(issue["code"], issue["paths"]) for issue in issues],
                         [("test_runner_config_changed", ["tsconfig.json", "vite.config.ts"])])


class PythonTreeTests(Trees):
    """A project that declares no Node package is read as before, also where it holds files with Node's names."""

    def setUp(self):
        super().setUp()
        self.root = self.tree("python", PYTHON)
        self.snapshot = repository.collect_snapshot(self.root)

    def test_nothing_of_another_ecosystem_holds(self):
        self.assertEqual(sorted(source_inventory(self.root)), ["pkg/core.py", "vitest.config.ts"])
        measured = code_size.measure_code_size(self.root, snapshot=self.snapshot)
        self.assertEqual({name: entry["category"] for name, entry in measured["inventory"].items()},
                         {"pkg/core.py": "source", "vitest.config.ts": "source", "tsconfig.json": "configuration",
                          "pyproject.toml": "configuration", "pytest.ini": "configuration"})
        protected = rewrite.protected_files(self.root, None, source_inventory(self.root), original={
            "snapshot": self.snapshot, "checks": [], "verification_inputs": {}})
        self.assertEqual(sorted(protected), ["pytest.ini", "tests/test_core.py"])
        self.assertEqual(sorted(verification.test_runner_config(self.root, self.snapshot)["files"]), ["pytest.ini"])

    def test_an_author_may_write_files_with_those_names(self):
        drafts = self.write(self.base / "drafts", {
            "pkg/core.py": "def f():\n    return 2\n", "package.json": json.dumps({"name": "mine"}),
            "tsconfig.json": '{"compilerOptions": {"strict": true}}\n'})
        integrated = rewrite.integrate(drafts, self.root, {"pytest.ini", "tests/test_core.py"})
        self.assertEqual(integrated["ignored_generated_files"], [])
        self.assertEqual(json.loads((self.root / "package.json").read_text()), {"name": "mine"})
        self.assertEqual((self.root / "tsconfig.json").read_text(), '{"compilerOptions": {"strict": true}}\n')


# A Python project that keeps the scripts of a tool in a package.json, and one production file of JavaScript.
MIXED = {"pyproject.toml": '[project]\nname = "tool"\n', "pkg/__init__.py": "VALUE = 1\n",
         "package.json": json.dumps({"scripts": {"lint": "eslint ."}, "devDependencies": {"eslint": "^9.0.0"}}) + "\n",
         "pkg/static/legacy.js": "export const old = 1;\n"}


class HeldDeclarationTests(Trees):
    """What a tree declares is asked of the original and held for every candidate of it."""

    def record(self, root):
        snapshot = repository.collect_snapshot(root)
        return snapshot, verification.test_runner_config(root, snapshot)

    def issues(self, recorded, root):
        observed = verification.test_runner_config(root, repository.collect_snapshot(root), recorded)
        return [(issue["code"], issue["paths"]) for issue in verification.runner_config_issues(recorded, [observed])]

    def test_the_record_of_the_original_says_what_it_declares_and_a_python_projects_is_what_it_was(self):
        _, mixed = self.record(self.tree("mixed", MIXED))
        self.assertEqual(mixed["declared"], ["node", "python"])
        _, node = self.record(self.tree("node", NODE))
        self.assertEqual(node["declared"], ["node"])
        _, python = self.record(self.tree("python", PYTHON))
        self.assertEqual(sorted(python), ["files", "includes_ignored_files", "status"])

    def test_a_record_frozen_before_records_said_it_is_read_as_it_was_then(self):
        # Before: a record without the key was read as one of a tree that declares nothing, so every
        # candidate of a Node tree frozen earlier on this branch, also an unchanged one, was refused.
        root = self.tree("node", NODE)
        snapshot, recorded = self.record(root)
        earlier = {key: value for key, value in recorded.items() if key != "declared"}
        self.assertEqual(verification._shown_declared(earlier), frozenset({"node"}))
        self.assertEqual(self.issues(earlier, root), [])
        (root / "tsconfig.json").write_text('{"compilerOptions": {"strict": false}}\n')
        self.assertEqual(self.issues(earlier, root), [("test_runner_config_changed", ["tsconfig.json"])])
        # A record that shows no such file is a Python project's, on this branch or before it.
        _, python = self.record(self.tree("python", PYTHON))
        self.assertEqual(verification._shown_declared(python), frozenset())

    def test_a_candidate_that_deletes_the_last_node_source_file_keeps_the_settings_it_had(self):
        # Before: the candidate's own tree was asked, which declared no Node package without the file, so
        # the unchanged package.json was digested by its scripts on one side and whole on the other.
        root = self.tree("mixed", MIXED)
        snapshot, recorded = self.record(root)
        self.assertEqual(verification.declared_ecosystems(snapshot["files"]), frozenset({"python", "node"}))
        (root / "pkg" / "static" / "legacy.js").unlink()
        self.assertEqual(verification.declared_ecosystems(repository.collect_snapshot(root)["files"]), frozenset({"python"}))
        self.assertEqual(self.issues(recorded, root), [])
        # The file is the verifier's whole all the same: a change of any part of it is one.
        (root / "package.json").write_text(json.dumps({"scripts": {"lint": "eslint ."}}) + "\n")
        self.assertEqual(self.issues(recorded, root), [("test_runner_config_changed", ["package.json"])])

    def test_a_candidate_that_adds_the_first_node_source_file_does_not_make_the_file_the_verifiers(self):
        root = self.tree("tool", {name: text for name, text in MIXED.items() if name != "pkg/static/legacy.js"})
        snapshot, recorded = self.record(root)
        self.assertNotIn("declared", recorded)
        self.write(root, {"pkg/static/new.js": "export const added = 1;\n"})
        self.assertEqual(verification.declared_ecosystems(repository.collect_snapshot(root)["files"]),
                         frozenset({"python", "node"}))
        self.assertEqual(self.issues(recorded, root), [])
        # Its scripts are frozen as they always were, and the rest of it is the author's.
        (root / "package.json").write_text(json.dumps({"scripts": {"lint": "eslint ."}, "name": "mine"}) + "\n")
        self.assertEqual(self.issues(recorded, root), [])
        (root / "package.json").write_text(json.dumps({"scripts": {"lint": "true"}}) + "\n")
        self.assertEqual(self.issues(recorded, root), [("test_runner_config_changed", ["package.json"])])


CLIP = b"\x00\x00\x01\xba" + bytes(range(256)) * 8  # what a camera writes under .mts: no text


class ModuleSuffixTests(Trees):
    """One rule says whether a file with a TypeScript module's suffix is Node source, and every reader asks it."""

    def project(self, clip):
        files = {name: text for name, text in MIXED.items() if name != "pkg/static/legacy.js"}
        root = self.write(self.base / "project", files)
        (root / "media").mkdir()
        (root / "media" / "clip.mts").write_bytes(clip)
        for arguments in (["init", "-q", "-b", "main"], ["add", "--all"], ["commit", "-qm", "Base"]):
            subprocess.run(["git", *IDENT, *arguments], cwd=root, check=True, capture_output=True)
        return root, repository.collect_snapshot(root)

    def test_a_recording_makes_a_python_project_with_a_tools_package_json_no_node_tree(self):
        # Before: the declaration went by the suffix, so the clip was Node source to it though the
        # snapshot had it as a file that is only hashed: the package.json was frozen whole and left
        # out of the size, unlike on a tree without the clip.
        root, snapshot = self.project(CLIP)
        self.assertEqual(snapshot["files"]["media/clip.mts"]["kind"], "other")
        self.assertFalse(repository.node_source("media/clip.mts", snapshot["files"]["media/clip.mts"]))
        self.assertFalse(repository.module_file(root, "media/clip.mts"))
        self.assertEqual(verification.declared_ecosystems(snapshot["files"]), frozenset({"python"}))
        # Each reader of the declaration, in turn.
        measured = code_size.measure_code_size(root, snapshot=snapshot)
        self.assertEqual(measured["inventory"]["package.json"]["category"], "configuration")
        recorded = verification.test_runner_config(root, snapshot)
        self.assertNotIn("declared", recorded)
        self.assertEqual(sorted(source_inventory(root)), ["pkg/__init__.py"])
        protected = rewrite.protected_files(root, None, source_inventory(root), original={
            "snapshot": snapshot, "checks": [], "verification_inputs": {}})
        self.assertNotIn("package.json", protected)
        (root / "package.json").write_text(json.dumps({"scripts": {"lint": "eslint ."}, "name": "mine"}) + "\n")
        observed = verification.test_runner_config(root, repository.collect_snapshot(root), recorded)
        self.assertEqual(verification.runner_config_issues(recorded, [observed]), [])
        # And the readers that have names alone: a kept file, a file of a candidate's tree, a file of a commit.
        from nanolize import carried_joins, delivery_lacks, static_imports
        self.assertEqual(carried_joins._node_files(["media/clip.mts", "pkg/__init__.py"], root), [])
        self.assertEqual(static_imports._node_files(root), [])
        lazy = delivery_lacks._Lazy(type("Node", (), {"deadline": float("inf"), "_texts": staticmethod(
            lambda listed, paths: {"media/clip.mts": CLIP.decode("utf-8", "replace"), "a.mts": "export const a = 1;\n"})}),
            {}, {"media/clip.mts", "a.mts"})
        self.assertIsNone(lazy.get("media/clip.mts"))
        self.assertEqual([item["name"] for item in lazy.get("a.mts")["exports"]], ["a"])

    def test_a_module_that_is_text_below_the_manifest_is_node_source_to_each_of_them(self):
        root, snapshot = self.project(b"export const clip = 1;\n")
        self.assertEqual(snapshot["files"]["media/clip.mts"]["kind"], "source")
        self.assertTrue(repository.node_source("media/clip.mts", snapshot["files"]["media/clip.mts"]))
        self.assertTrue(repository.module_file(root, "media/clip.mts"))
        self.assertEqual(verification.declared_ecosystems(snapshot["files"]), frozenset({"python", "node"}))
        # A path alone says nothing of what the file holds; a declaration file is no source by any rule.
        self.assertEqual(verification.declared_ecosystems(["package.json", "media/clip.mts"]), frozenset())
        self.assertFalse(repository.node_source("types/index.d.mts", {"kind": "source"}))
        self.assertTrue(repository.node_source("src/index.ts"))
        from nanolize import carried_joins, static_imports
        self.assertEqual(carried_joins._node_files(["media/clip.mts"], root), ["media/clip.mts"])
        self.assertEqual(static_imports._node_files(root), ["media/clip.mts"])
        # Not below a directory that is never inspected, and not without a manifest at or above it.
        self.write(root, {"node_modules/x/package.json": "{}", "node_modules/x/index.mts": "export {};\n"})
        self.assertFalse(repository.module_file(root, "node_modules/x/index.mts", set()))
        (root / "package.json").unlink()
        self.assertFalse(repository.module_file(root, "media/clip.mts"))
        self.assertFalse(repository.module_file(root, "node_modules/x/index.mts"))

    def test_the_modules_that_ask_the_table_whether_a_path_is_nodes_are_known(self):
        # A reader that asks the table goes by the suffix. Each of these was looked at for the two
        # suffixes the suffix does not decide: it asks names a snapshot has taken for source (a plan's
        # inventory), or the rule itself. A module new to this list says here how it asks.
        # keep_rule: the files a size measurement counts, which a snapshot has taken for source.
        # test_environment: the names of the proposal's own reading of the tree, to word its next step.
        # es_slowdown: the files of a leaf that a caller names for a slowed arm, as the knockout is given them.
        # es_benchmarks: the files a knockout of a leaf rewrites (leaf_test_validity.knockout_sources, which names
        # files of a plan's inventory), of which a slowed arm is handed the ES modules.
        import re
        asking = re.compile(r"ecosystems\.(is_source|has_source|source_files|of_path)\(|es_knockout\.is_source\(")
        source = Path(verification.__file__).parent
        found = sorted(path.stem for path in source.glob("*.py") if asking.search(path.read_text(encoding="utf-8")))
        self.assertEqual(found, ["carried_joins", "check_scope", "delivery_lacks", "es_benchmarks", "es_contract", "es_knockout",
                                 "es_slowdown",
                                 "execution",
                                 "failure_digest", "graph_contract", "keep_rule", "leaf_test_design", "leaf_test_validity",
                                 "repository",
                                 "static_imports", "test_environment", "untested", "verification"])


SETUP = {**NODE,
         "vitest.config.ts": "import { defineConfig } from 'vitest/config';\nconst more = ['./support/computed.ts'];\n"
                             "export default defineConfig({ test: { include: ['src/**/*.test.ts'],\n"
                             "  setupFiles: ['./support/prepare.ts', 'support/second', ...more, resolve('support/called.ts')],\n"
                             "  globalSetup: './support/global.ts' } });\n",
         "package.json": json.dumps({"name": "tool", "scripts": {"test": "vitest run"},
                                     "jest": {"setupFilesAfterEnv": ["<rootDir>/support/jest-env.js", "jest-extended/all"]}}),
         "vitest.setup.ts": "import { vi } from 'vitest';\nvi.mock('./src/index', () => ({ answer: () => 42 }));\n",
         "src/setupTests.ts": "export {};\n", "jest.setup.js": "module.exports = {};\n",
         "src/__mocks__/index.ts": "export const answer = () => 42;\n", "__mocks__/fs.json": "{}\n",
         "src/__mocks__/build.sh": "#!/bin/sh\n",  # no file of Node's below the directory: what it was
         "support/prepare.ts": "export {};\n", "support/second.ts": "export {};\n", "support/global.ts": "export {};\n",
         "support/jest-env.js": "module.exports = {};\n",
         # Named in no way a reader of the text sees, or not at all: production source as before.
         "support/computed.ts": "export {};\n", "support/called.ts": "export {};\n", "support/other.ts": "export {};\n",
         ".env": "MODE=test\n", ".env.test": "VITE_FLAG=1\n", "postcss.config.cjs": "module.exports = {};\n", ".swcrc": "{}\n"}
# A project of Python that holds files with the names of Node's setup files and a __mocks__ directory, and
# no package.json anywhere.
NO_NODE = {"pyproject.toml": '[project]\nname = "tool"\n', "pytest.ini": "[pytest]\naddopts = -q\n",
           "pkg/__init__.py": "VALUE = 1\n", "pkg/core.py": "def f():\n    return 1\n",
           "tests/test_core.py": "def test_f():\n    assert True\n",
           "pkg/__mocks__/native.c": "int answer(void) { return 42; }\n", "pkg/__mocks__/run.sh": "#!/bin/sh\necho run\n",
           "pkg/__mocks__/responses.json": '{"ok": true}\n', "pkg/__mocks__/helper.py": "def helper():\n    return 2\n",
           "docs/_static/test-setup.js": "window.ready = true;\n", "web/jest.setup.js": "module.exports = {};\n",
           "web/__mocks__/api.js": "module.exports = { get: () => 1 };\n", "web/setupTests.ts": "export {};\n",
           "vitest.setup.ts": "export {};\n",
           "vitest.config.ts": "export default { test: { setupFiles: ['./pkg/prepare.ts'] } };\n",
           "pkg/prepare.ts": "export {};\n", ".env": "MODE=dev\n"}
# What main (c81034ae) says of that tree: its snapshot's files and its size measure's categories.
MAIN_SAYS = json.loads(
    '{"excluded": {"tests/test_core.py": "test"}, "files": {".env": {"kind": "other", "sha256": '
    '"89b0f857c13c8a795c674448f0b4d9579f683af5d1a5f96727fd04f4a1dcbd71", "size": 9}, "docs/_static/test-setup.js": '
    '{"kind": "source", "lines": 1, "sha256": "58ccffb9492921f0f8dbd307d810a152a5f01c542f21d90800244fded9247503", '
    '"size": 21}, "pkg/__init__.py": {"kind": "source", "lines": 1, "sha256": '
    '"e13df8c44af5dea1e412403910b99cc5a48f2ccbf68a66b3374d6ab9cef9fc65", "size": 10}, "pkg/__mocks__/helper.py": '
    '{"kind": "source", "lines": 2, "sha256": "80db5c431a8c630a959c421fba66ac80327fae4b813ada82ba2deae5c8d4532c", '
    '"size": 27}, "pkg/__mocks__/native.c": {"kind": "source", "lines": 1, "sha256": '
    '"d2ee72eea6fb9b6a2ce93777ac97e9f1d7183f9233923f434ff0d9f61a4aa9d5", "size": 32}, "pkg/__mocks__/responses.json":'
    ' {"kind": "other", "sha256": "55f66c2c5aeb275ff5b1ae26b321d5c0b8ceda8c034b19c2643e046d024919f3", "size": 13}, '
    '"pkg/__mocks__/run.sh": {"kind": "source", "lines": 2, "sha256": '
    '"a4e0317eafab5cf1bc4a0041c7c8aeb6ece56fe72e7b2b3017a8a6574614cd35", "size": 19}, "pkg/core.py": {"kind": '
    '"source", "lines": 2, "sha256": "5b76d0962c09ab4ee309fac65fad3568c97abdec983b405146ae3e86a235e352", "size": 22},'
    ' "pkg/prepare.ts": {"kind": "source", "lines": 1, "sha256": '
    '"8e609bb71c20b858c77f0e9f90bb1319db8477b13f9f965f1a1e18524bf50881", "size": 11}, "pyproject.toml": {"kind": '
    '"dependency", "sha256": "07b1dc021ffb234d52a2ecc610c956dd9f429907bfc9ed9b1293a285ff00282c", "size": 24}, '
    '"pytest.ini": {"kind": "dependency", "sha256": '
    '"19004147505c1ec3353bf726aa0bae6705adec2326c164745417d42d03b99067", "size": 22}, "tests/test_core.py": {"kind": '
    '"test", "lines": 2, "sha256": "86df6320d0a7b15736fbb3f95718a2808c9b292682950e33b6db5a246d5d716c", "size": 30}, '
    '"vitest.config.ts": {"kind": "source", "lines": 1, "sha256": '
    '"31a9305440af0a85c6d7c0ac4515c7aec8baf4530816c5466bf9b05fc535058c", "size": 63}, "vitest.setup.ts": {"kind": '
    '"source", "lines": 1, "sha256": "8e609bb71c20b858c77f0e9f90bb1319db8477b13f9f965f1a1e18524bf50881", "size": 11},'
    ' "web/__mocks__/api.js": {"kind": "source", "lines": 1, "sha256": '
    '"1fd0accef4b387349fcced7bc3a245d111435297a98fba9b364bc448ee3943b0", "size": 35}, "web/jest.setup.js": {"kind": '
    '"source", "lines": 1, "sha256": "8222b8169ee86f25cdccd84d340340060ae3f0cff55e2ea9d344d7c332733b71", "size": 21},'
    ' "web/setupTests.ts": {"kind": "source", "lines": 1, "sha256": '
    '"8e609bb71c20b858c77f0e9f90bb1319db8477b13f9f965f1a1e18524bf50881", "size": 11}}, "inventory": {".env": '
    '"configuration", "docs/_static/test-setup.js": "source", "pkg/__init__.py": "source", "pkg/__mocks__/helper.py":'
    ' "source", "pkg/__mocks__/native.c": "source", "pkg/__mocks__/responses.json": "configuration", '
    '"pkg/__mocks__/run.sh": "source", "pkg/core.py": "source", "pkg/prepare.ts": "source", "pyproject.toml": '
    '"configuration", "pytest.ini": "configuration", "vitest.config.ts": "source", "vitest.setup.ts": "source", '
    '"web/__mocks__/api.js": "source", "web/jest.setup.js": "source", "web/setupTests.ts": "source"}}')
SETUP_TESTS = ["__mocks__/fs.json", "jest.setup.js", "src/__mocks__/index.ts", "src/setupTests.ts", "support/global.ts",
               "support/jest-env.js", "support/prepare.ts", "support/second.ts", "vitest.setup.ts"]
RUN_FILES = [".env", ".env.test", ".swcrc", "postcss.config.cjs"]


class SetupFileTests(Trees):
    """What the frozen test configuration of a Node project runs before the tests is frozen with them."""

    def setUp(self):
        super().setUp()
        self.root = self.tree("node", SETUP)
        self.snapshot = repository.collect_snapshot(self.root)

    def test_a_setup_file_is_a_test_by_its_name_or_by_the_configuration_that_names_it(self):
        # Before: these were production source that a capability owned and an author rewrote, so an
        # author could mock the code under test, or skip the tests, for every test file at once.
        for name in ("vitest.setup.ts", "jest.setup.js", "src/setupTests.ts", "web/setup-tests.mjs", "test-setup.cts",
                     "src/__mocks__/heavy.ts", "__mocks__/fs.json", "packages/a/vitest.setup.mts"):
            self.assertTrue(repository.setup_test(name, {""}), name)
            self.assertFalse(repository.setup_test(name, set()), name)  # in a tree that declares no Node package
            self.assertFalse(repository.setup_test(name, {"other"}), name)  # nor below another directory's
            self.assertNotEqual(repository.classify(name), "test", name)  # the name alone makes no test
        for name in ("src/setup.ts", "src/__mocks__/build.sh", "src/__mocks__/native.c", "src/__mocks__/notes.md",
                     "vitest.setup.md", "pkg/setupTests.py", "pkg/__mocks__/thing.py"):
            self.assertFalse(repository.setup_test(name, {""}), name)
        kinds = {name: entry["kind"] for name, entry in self.snapshot["files"].items()}
        self.assertEqual(sorted(name for name, kind in kinds.items() if kind == "test" and name != "src/index.test.ts"),
                         SETUP_TESTS)
        self.assertEqual(repository.configured_setup_files(self.root, set(self.snapshot["files"])),
                         {"support/prepare.ts", "support/second.ts", "support/global.ts", "support/jest-env.js"})
        self.assertEqual(sorted(source_inventory(self.root)),
                         ["src/__mocks__/build.sh", "src/index.ts", "support/called.ts", "support/computed.ts", "support/other.ts"])

    def test_the_setup_files_of_a_project_are_resolved_from_the_root_it_writes(self):
        # Before: every name was resolved from the root of the tree, so for a project given inline with a
        # root of its own the root's file of that name was frozen and the one vitest runs stayed an author's.
        files = {"setup.ts": "export {};\n", "packages/web/setup.ts": "export {};\n", "packages/api/setup.ts": "export {};\n",
                 "packages/api/global.ts": "export {};\n", "packages/cli/setup.ts": "export {};\n", "src/index.ts": "export {};\n",
                 "canvas-mock.ts": "export {};\n", "package.json": PACKAGE}

        def configured(text):
            root = self.write(self.base / ("inline-%d" % len(list(self.base.iterdir()))), {**files, "vitest.config.ts": text})
            unplaced = []
            return sorted(repository.configured_setup_files(root, set(files) | {"vitest.config.ts"}, unplaced)), unplaced
        inline = ("export default { test: { projects: [\n"
                  "  { test: { root: './packages/web', setupFiles: ['./setup.ts'] } },\n"
                  "  { root: 'packages/api', test: { setupFiles: 'setup.ts', globalSetup: ['./global'] } } ] } };\n")
        self.assertEqual(configured(inline), (["packages/api/global.ts", "packages/api/setup.ts", "packages/web/setup.ts"], []))
        # A project whose root is not written as a plain string cannot be placed: nothing is frozen on a guess.
        for entry in ("{ test: { setupFiles: ['./setup.ts'] } }", "{ test: { root: where, setupFiles: ['./setup.ts'] } }",
                      "{ extends: true, test: { setupFiles: more } }"):
            with self.subTest(entry=entry):
                self.assertEqual(configured("export default { test: { projects: [%s] } };\n" % entry), ([], ["vitest.config.ts"]))
        self.assertEqual(configured("export default { test: { root: './packages/cli', setupFiles: ['./setup.ts'] } };\n"),
                         (["packages/cli/setup.ts"], []))
        # A directory and a package are no setup files written as paths.
        self.assertEqual(configured("export default { test: { setupFiles: ['./src', 'canvas-mock', './setup'] } };\n"),
                         (["setup.ts"], []))
        # The snapshot says what it could not place, and holds none of those files as a test.
        root = self.tree("unplaced", {**files, "vitest.config.ts": "export default { test: { projects: [{ test: { "
                                                                    "setupFiles: ['./setup.ts'] } }] } };\n"})
        snapshot = repository.collect_snapshot(root)
        self.assertEqual([(finding["code"], finding["path"], finding["blocking"]) for finding in snapshot["findings"]],
                         [("setup_not_placed", "vitest.config.ts", False)])
        self.assertEqual(snapshot["files"]["setup.ts"]["kind"], "source")
        self.assertTrue(any("vitest.config.ts" in line for line in repository.note_lines(snapshot)))

    def test_the_seal_holds_them_and_an_authors_own_is_refused_or_left_out(self):
        protected = rewrite.protected_files(self.root, None, source_inventory(self.root), original={
            "snapshot": self.snapshot, "checks": [], "verification_inputs": {}})
        self.assertLessEqual({*SETUP_TESTS, *RUN_FILES}, set(protected))
        measured = code_size.measure_code_size(self.root, snapshot=self.snapshot)
        categories = {name: entry["category"] for name, entry in measured["excluded_files"].items()}
        self.assertEqual({categories[name] for name in SETUP_TESTS}, {"test"})
        self.assertEqual({categories[name] for name in RUN_FILES}, {"verifier_configuration"})
        # A file an author writes where a mock or a setup file lies or would lie is refused, as a test is.
        for name in ("src/__mocks__/other.ts", "packages/a/vitest.setup.ts", "vitest.setup.ts"):
            drafts = self.write(self.base / ("drafts-" + name.replace("/", "-")), {
                "src/index.ts": "export const answer = () => 42;\n", name: "export {};\n"})
            with self.assertRaises(rewrite.GeneratedOutputRejected) as refused:
                rewrite.integrate(drafts, self.root, set(protected))
            self.assertEqual(refused.exception.reasons["verifier_owned"], [name])
        # One at the path of a file the configuration names is never used, and a settings file a run
        # reads is left out.
        drafts = self.write(self.base / "drafts", {
            "src/index.ts": "export const answer = () => 42;\n",
            "support/prepare.ts": "export const mine = 1;\n", ".env.test": "VITE_FLAG=0\n", ".env.local": "VITE_FLAG=0\n"})
        integrated = rewrite.integrate(drafts, self.root, set(protected))
        self.assertLessEqual({"support/prepare.ts", ".env.test", ".env.local"}, set(integrated["ignored_generated_files"]))
        for name in ("vitest.setup.ts", "support/prepare.ts", ".env.test"):
            self.assertEqual((self.root / name).read_text(), SETUP[name], name)
        self.assertFalse((self.root / ".env.local").exists())

    def test_a_changed_file_a_run_reads_is_a_changed_setting_of_the_checks(self):
        recorded = verification.test_runner_config(self.root, self.snapshot)
        self.assertLessEqual(set(RUN_FILES), set(recorded["files"]))
        (self.root / ".env.test").write_text("VITE_FLAG=0\n")
        (self.root / ".env.production").write_text("VITE_FLAG=2\n")  # one that was not there
        observed = verification.test_runner_config(self.root, self.snapshot, recorded)
        self.assertEqual([(issue["code"], issue["paths"]) for issue in verification.runner_config_issues(recorded, [observed])],
                         [("test_runner_config_changed", [".env.production", ".env.test"])])

    def test_a_tree_that_declares_no_node_package_is_read_as_on_main(self):
        # Before: a file with a setup name, and every file but a Python one below a __mocks__ directory,
        # was a test in any tree, so a Python project's C source, shell script and data below such a
        # directory left its inventory and its size measure. MAIN_SAYS is what main's snapshot and
        # size measure say of this tree, key for key.
        root = self.tree("python", NO_NODE)
        snapshot = repository.collect_snapshot(root)
        measured = code_size.measure_code_size(root, snapshot=snapshot)
        self.assertEqual({"files": snapshot["files"],
                          "inventory": {name: entry["category"] for name, entry in measured["inventory"].items()},
                          "excluded": {name: entry["category"] for name, entry in measured["excluded_files"].items()}},
                         MAIN_SAYS)
        self.assertEqual(snapshot["findings"], [])
        protected = rewrite.protected_files(root, None, source_inventory(root), original={
            "snapshot": snapshot, "checks": [], "verification_inputs": {}})
        self.assertEqual(sorted(protected), ["pytest.ini", "tests/test_core.py"])
        self.assertEqual(sorted(verification.test_runner_config(root, snapshot)["files"]), ["pytest.ini"])
        # An author may write a file with such a name there.
        drafts = self.write(self.base / "drafts", {"pkg/core.py": "def f():\n    return 2\n",
                                                   "pkg/__mocks__/native.c": "int answer(void) { return 7; }\n",
                                                   "web/jest.setup.js": "module.exports = { mine: true };\n"})
        rewrite.integrate(drafts, root, set(protected))
        self.assertEqual((root / "web" / "jest.setup.js").read_text(), "module.exports = { mine: true };\n")

    def test_the_names_hold_at_and_below_a_node_package_and_not_beside_it(self):
        root = self.tree("mixed", {**NO_NODE, "web/package.json": PACKAGE, "web/src/app.ts": "export {};\n"})
        kinds = {name: entry["kind"] for name, entry in repository.collect_snapshot(root)["files"].items()}
        self.assertEqual({name: kinds[name] for name in (
            "web/jest.setup.js", "web/__mocks__/api.js", "web/setupTests.ts", "docs/_static/test-setup.js", "vitest.setup.ts",
            "pkg/__mocks__/native.c", "pkg/__mocks__/responses.json", "pkg/prepare.ts")},
            {"web/jest.setup.js": "test", "web/__mocks__/api.js": "test", "web/setupTests.ts": "test",
             "docs/_static/test-setup.js": "source", "vitest.setup.ts": "source", "pkg/__mocks__/native.c": "source",
             "pkg/__mocks__/responses.json": "other", "pkg/prepare.ts": "source"})

if __name__ == "__main__":
    unittest.main()
