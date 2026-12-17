# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The table of ecosystems (ecosystems: what an ecosystem is, as data) and the questions asked of it.

The entry python has to say what the code does for Python today: it is held against the constants
of the modules that still decide it. Nothing here reads a tree but the one test of a root's files.
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from nanolize import ecosystems, execution, repository, runtime_guard, verification


class TableTests(unittest.TestCase):
    def test_the_table_names_python_and_node_and_every_entry_has_every_field(self):
        self.assertEqual(ecosystems.names(), ("python", "node", "go"))
        for name in ecosystems.names():
            entry = ecosystems.get(name)
            self.assertEqual(entry.name, name)
            self.assertTrue(entry.source_suffixes and entry.manifests and entry.failure_reader)
            self.assertEqual(set(entry.designed_test), {"runner", "directory", "name", "pattern", "argv", "report"})
        with self.assertRaises(KeyError):
            ecosystems.get("cobol")

    def test_the_python_entry_says_what_the_code_does_for_python_today(self):
        python = ecosystems.get(ecosystems.PYTHON)
        # The verifier's files and sections: verification's own tables, without the one row that is Node's.
        self.assertEqual(set(python.verifier_files), set(verification.TEST_RUNNER_FILES))
        owned = {name: tuple(sections) for name, sections in verification.OWNED_SECTIONS.items() if name != "package.json"}
        self.assertEqual(dict(python.verifier_sections), owned)
        # The command for one designed test file: the form a refused Submit gives its owner.
        form = json.loads(execution.TEMPLATE_FORM)["test_template"]["argv"]
        self.assertEqual([word.replace("{python}", "python") for word in python.designed_test["argv"]], form)
        self.assertEqual(python.source_suffixes, (".py",))
        self.assertEqual(python.dependency_directories, ())  # its environment lies outside the tree
        self.assertTrue(python.designed_name("test_adds_two.py"))
        self.assertFalse(python.designed_name("adds.test.ts"))
        self.assertFalse(python.designed_name("Test_adds.py"))

    def test_what_the_table_names_is_what_the_inventory_already_takes_it_for(self):
        for name in ecosystems.names():
            entry = ecosystems.get(name)
            # A manifest, a lock file and a version file are dependency files to a snapshot (the lock
            # files of bun and .tool-versions were ahead of it until they were added).
            for file in (*entry.manifests, *entry.lock_files, *entry.version_files):
                if "*" not in file:
                    self.assertEqual(repository.classify(file), "dependency", file)
            # What an install leaves in the tree is a directory no snapshot reads.
            for directory in entry.dependency_directories:
                self.assertIn(directory, repository.SKIP_DIRS)
            # A file named as a test of the ecosystem is a test to a snapshot.
            for pattern in entry.test_names:
                file = "pkg/" + pattern.replace("*", "thing" if pattern.count("*") == 1 else "ts", 1).replace("*", "ts")
                self.assertEqual(repository.classify(file), "test", file)
        # Source of an ecosystem is production source by its suffix, but for the two suffixes a snapshot
        # takes for source only in a tree that declares a Node package (repository.MODULE_SUFFIXES: .mts is
        # a camera's video too).
        every = {suffix for name in ecosystems.names() for suffix in ecosystems.get(name).source_suffixes}
        self.assertEqual(every - repository.SOURCE_SUFFIXES, repository.MODULE_SUFFIXES)
        self.assertIn(".pyi", repository.SOURCE_SUFFIXES)

    def test_go_says_what_its_files_are_and_leaves_the_form_of_a_designed_test_out(self):
        # An ecosystem a job designs no tests for and knocks nothing out of: its entry says which files are
        # its source, its tests and the verifier's, so that a Go module's go.mod is in every candidate and
        # its source is no "other" language. Nothing is named as a designed test of it.
        go = ecosystems.get("go")
        self.assertEqual((go.designs, go.knockouts, go.dependency_directories), (False, False, ()))
        self.assertEqual((ecosystems.of_path("uuid.go"), ecosystems.of_files(["uuid.go", "node.go", "doc.md"])), ("go", "go"))
        self.assertTrue(ecosystems.is_test_name("uuid_test.go"))
        self.assertEqual(ecosystems.declared(["go.mod", "README.md"]), ("go",))
        for name in ("go.mod", "go.sum", "go.work", "sub/go.mod"):
            self.assertEqual(ecosystems.verifier_owner(name), "go", name)
        self.assertEqual(ecosystems.interpreter_of("/opt/go/bin/go"), "go")
        self.assertFalse(ecosystems.knockable(["uuid.go"]) or ecosystems.designable(["uuid.go"]))
        for name in ("uuid_test.go", "adds_two.test.ts", "test_adds_two.py", ""):
            self.assertFalse(go.designed_name(name), name)
        self.assertEqual(set(go.designed_test), {"runner", "directory", "name", "pattern", "argv", "report"})
        # Only an entry that designs nothing may leave the form out.
        tables = copy.deepcopy(ecosystems.TABLES)
        tables["ecosystems"]["node"]["designed_test"] = None
        with self.assertRaisesRegex(ValueError, "designed_test"):
            ecosystems._load(tables)

    def test_node_names_its_files(self):
        node = ecosystems.get(ecosystems.NODE)
        self.assertEqual(node.dependency_directories, ("node_modules",))
        self.assertEqual(node.manifests, ("package.json",))
        self.assertIn("package-lock.json", node.lock_files)
        self.assertEqual(node.failure_reader, "vitest")
        self.assertTrue(node.designed_name("adds_two.test.ts"))
        self.assertFalse(node.designed_name("test_adds_two.py"))
        self.assertIn("{test_file}", node.designed_test["argv"])
        self.assertTrue(any("{junit_path}" in word for word in node.designed_test["argv"]))

    def test_a_table_that_is_not_in_its_form_is_refused(self):
        good = copy.deepcopy(ecosystems.TABLES)
        ecosystems._load(good)

        def changed(change):
            tables = copy.deepcopy(good)
            change(tables["ecosystems"])
            return tables
        for change in (
                lambda entries: entries["node"].pop("lock_files"),                               # a field is missing
                lambda entries: entries["node"].update(color="blue"),                            # a field too many
                lambda entries: entries["node"]["source_suffixes"].append(".py"),                 # another's suffix
                lambda entries: entries["node"]["source_suffixes"].append("ts"),                  # no dot
                lambda entries: entries["node"]["source_suffixes"].append(".TS"),                 # not lower case
                lambda entries: entries["node"]["manifests"].append("package.json"),              # named twice
                lambda entries: entries["node"]["designed_test"].update(argv=["node", "{test_file}"]),  # no report
                lambda entries: entries["node"]["designed_test"].update(pattern="("),             # no pattern
                lambda entries: entries.update(mixed=entries.pop("node")),                        # a reserved name
                lambda entries: entries["node"]["source_suffixes"].append(". ts"),                # a space in a suffix
                lambda entries: entries["node"]["designed_test"].update(runner=5),                # no word
                # Another form of a designed test is a whole form, of another runner, beside a first one.
                lambda entries: entries["node"]["designed_alternatives"][0].pop("report"),
                lambda entries: entries["node"]["designed_alternatives"][0].update(runner="vitest"),
                lambda entries: entries["node"].update(designed_alternatives={"runner": "jest"}),
                lambda entries: entries["go"].update(designed_alternatives=[dict(entries["node"]["designed_test"])]),
                lambda entries: entries["node"]["designed_test"].update(directory=["x"]),
                lambda entries: entries["node"]["designed_test"].update(directory="tests/designed"),  # not the leaf's
                lambda entries: entries["node"]["designed_test"].update(name="x.test.ts"),        # no stem
                lambda entries: entries["node"]["designed_test"].update(name="{stem}.spec.ts"),   # not its own pattern's
                lambda entries: entries["node"]["dependency_directories"].append("../x"),         # a path, not a name
                lambda entries: entries["node"]["dependency_directories"].append("a/b"),
                lambda entries: entries["node"]["verifier_files"].append("pytest.ini"),           # another's file
                lambda entries: entries["node"]["verifier_files"].append("pyproject.toml"),       # another's sections
                lambda entries: entries["node"]["interpreters"].append("node("),                  # no pattern
                lambda entries: entries["node"].update(knockouts="yes"),                          # no true or false
                lambda entries: entries["node"].update(designs=1),
        ):
            with self.assertRaises(ValueError):
                ecosystems._load(changed(change))
        with self.assertRaises(ValueError):
            ecosystems._load({"ecosystems": {}})
        # A key that stands twice in one object is refused when the file is read, not merged in silence.
        with self.assertRaisesRegex(ValueError, "twice"):
            json.loads('{"ecosystems": {"node": {}, "node": {}}}', object_pairs_hook=ecosystems._once)


class QuestionTests(unittest.TestCase):
    def test_a_file_is_of_the_ecosystem_whose_suffix_it_has(self):
        for path, expected in (("pkg/core.py", "python"), ("pkg/core.pyi", "python"), ("src/a.ts", "node"),
                               ("src/App.TSX", "node"), ("scripts/run.mjs", "node"), ("lib/x.cjs", "node"),
                               ("src/lib.mts", "node"), ("types/index.d.ts", "node"), ("native/k.rs", None),
                               ("README.md", None), ("package.json", None), (".ts", None), ("Makefile", None)):
            self.assertEqual(ecosystems.of_path(path), expected, path)

    def test_a_declaration_is_no_source(self):
        self.assertTrue(ecosystems.is_declaration("types/index.d.ts"))
        self.assertTrue(ecosystems.is_declaration("scripts/a.d.mts"))
        self.assertTrue(ecosystems.is_declaration("pkg/core.pyi"))
        self.assertFalse(ecosystems.is_declaration("src/a.ts"))
        self.assertFalse(ecosystems.is_source("types/index.d.ts", "node"))
        self.assertTrue(ecosystems.is_source("src/a.ts", "node"))
        self.assertFalse(ecosystems.is_source("src/a.ts", "python"))
        self.assertTrue(ecosystems.is_source("pkg/core.py", "python"))
        self.assertFalse(ecosystems.is_source("pkg/core.pyi", "python"))

    def test_whether_a_file_is_source_is_asked_as_the_code_asks_it_today(self):
        # Every reader tests endswith(".py"): a suffix in another letter case is no Python source to any of
        # them, so it is none here, while a snapshot (and of_path) reads the suffix in any case.
        for name in ("pkg/core.py", "X.PY", "pkg/Core.Py", "a.pyc", "py", ".py", "dir.py/readme"):
            self.assertEqual(ecosystems.is_source(name, "python"), name.endswith(".py") and name != ".py", name)
        self.assertFalse(ecosystems.has_python(["X.PY"]))
        self.assertEqual(ecosystems.of_path("X.PY"), "python")
        self.assertEqual(ecosystems.of_files(["X.PY"]), "other")  # source to a snapshot, read by no reader
        self.assertFalse(ecosystems.is_source("src/A.TS", "node"))

    def test_the_ecosystem_of_a_capabilitys_files(self):
        cases = (
            (["pkg/a.py", "pkg/b.py", "pkg/data.json"], "python"),
            (["src/a.ts", "src/b.mjs", "src/types.d.ts"], "node"),
            (["native/k.rs", "native/k.h"], "other"),
            (["src/a.ts", "scripts/gen.py"], "mixed"),
            (["src/a.ts", "native/k.rs"], "node"),          # source of no ecosystem beside one's leaves it that one's
            (["ui/Button.tsx", "ui/Button.css", "ui/build.sh"], "node"),
            (["pkg/a.py", "pkg/kernel.c", "pkg/run.sh"], "python"),
            (["ui/Button.css", "ui/build.sh"], "other"),
            (["src/a.ts", "scripts/gen.py", "native/k.rs"], "mixed"),
            (["docs/a.md", "data/table.json"], None),
            (["types/index.d.ts", "pkg/core.pyi"], None),   # declarations alone are no source
            ([], None),
        )
        for files, expected in cases:
            self.assertEqual(ecosystems.of_files(files), expected, files)
            self.assertEqual(ecosystems.of_capability({"id": "x", "files": files}), expected, files)
        self.assertEqual(ecosystems.of_capability({"id": "parent"}), None)
        self.assertEqual(ecosystems.found_in(["src/a.ts", "scripts/gen.py", "native/k.rs"]),
                         frozenset({"node", "python", "other"}))

    def test_whether_a_capability_has_python_source_at_all(self):
        self.assertTrue(ecosystems.has_python(["src/a.ts", "scripts/gen.py"]))
        self.assertFalse(ecosystems.has_python(["src/a.ts", "src/b.mjs"]))
        self.assertFalse(ecosystems.has_python(["pkg/core.pyi"]))
        self.assertFalse(ecosystems.has_python([]))
        self.assertEqual(ecosystems.source_files(["src/a.ts", "scripts/gen.py", "src/b.d.ts", "x.py"], "python"),
                         ["scripts/gen.py", "x.py"])
        self.assertEqual(ecosystems.source_files(["src/a.ts", "scripts/gen.py", "src/b.d.ts"], "node"), ["src/a.ts"])
        self.assertTrue(ecosystems.has_source(["src/a.ts"], "node"))

    def test_which_source_a_knockout_can_rewrite(self):
        self.assertTrue(ecosystems.get("python").knockouts)
        self.assertTrue(ecosystems.get("node").knockouts)  # its functions are made to throw (es_knockout)
        self.assertTrue(ecosystems.knockable(["src/a.ts", "scripts/gen.py"]))
        self.assertTrue(ecosystems.knockable(["src/a.ts", "native/k.rs"]))
        self.assertFalse(ecosystems.knockable(["src/a.d.ts", "native/k.rs", "pkg/core.pyi", "X.PY"]))
        self.assertFalse(ecosystems.knockable([]))

    def test_which_source_a_job_designs_tests_for(self):
        self.assertTrue(ecosystems.get("python").designs)
        self.assertTrue(ecosystems.get("node").designs)  # a job designs vitest files (leaf_test_design)
        self.assertTrue(ecosystems.designable(["src/a.ts", "scripts/gen.py"]))
        self.assertTrue(ecosystems.designable(["src/a.ts", "native/k.rs", "pkg/core.pyi"]))
        self.assertFalse(ecosystems.designable(["src/a.d.ts", "native/k.rs", "pkg/core.pyi"]))

    def test_a_test_file_by_its_name(self):
        self.assertTrue(ecosystems.is_test_name("src/a.test.ts"))
        self.assertTrue(ecosystems.is_test_name("src/a.spec.mjs", "node"))
        self.assertTrue(ecosystems.is_test_name("pkg/test_core.py"))
        self.assertTrue(ecosystems.is_test_name("pkg/conftest.py", "python"))
        self.assertFalse(ecosystems.is_test_name("src/a.ts"))
        self.assertFalse(ecosystems.is_test_name("pkg/test_core.py", "node"))
        self.assertFalse(ecosystems.is_test_name("notes/a.test.md"))

    def test_the_ecosystems_a_root_declares(self):
        self.assertEqual(ecosystems.declared(["package.json", "README.md"]), ("node",))
        self.assertEqual(ecosystems.declared(["pyproject.toml", "package.json"]), ("python", "node"))
        self.assertEqual(ecosystems.declared(["requirements-dev.txt"]), ("python",))
        self.assertEqual(ecosystems.declared(["Cargo.toml", "README.md"]), ())
        with tempfile.TemporaryDirectory(prefix="nanolize-ecosystems-") as directory:
            root = Path(directory)
            (root / "package.json").write_text("{}")
            (root / "pyproject.toml").mkdir()  # a directory of a manifest's name declares nothing
            self.assertEqual(ecosystems.declared_at(root), ("node",))

    def test_what_an_install_leaves_and_what_pins_it(self):
        self.assertEqual(ecosystems.dependency_directories(), ("node_modules",))
        self.assertEqual(ecosystems.dependency_directories(["python"]), ())
        self.assertEqual(ecosystems.dependency_directories(["node", "other", "mixed"]), ("node_modules",))
        self.assertEqual(ecosystems.lock_files(["node"]), ("package-lock.json", "npm-shrinkwrap.json", "yarn.lock",
                                                           "pnpm-lock.yaml", "bun.lock", "bun.lockb"))
        self.assertIn("uv.lock", ecosystems.lock_files())
        self.assertEqual(ecosystems.version_files(["node"]), (".nvmrc", ".node-version", ".tool-versions"))
        self.assertEqual(ecosystems.version_files(), (".python-version", ".tool-versions", ".nvmrc", ".node-version"))
        # One name is one ecosystem, not its letters.
        self.assertEqual(ecosystems.lock_files("node"), ecosystems.lock_files(["node"]))
        self.assertEqual(ecosystems.dependency_directories("node"), ("node_modules",))
        self.assertEqual(ecosystems.dependency_directories("python"), ())

    def test_the_files_that_are_the_verifiers(self):
        for path, expected in (("package.json", "node"), ("packages/core/package.json", "node"),
                               ("tsconfig.json", "node"), ("tsconfig.build.json", "node"),
                               ("vitest.config.ts", "node"), ("vitest.workspace.mjs", "node"),
                               ("package-lock.json", "node"), (".npmrc", "node"), ("pytest.ini", "python"),
                               # Vitest reads its settings from the bundler's file where it has none of its own.
                               ("vite.config.ts", "node"), ("web/vite.config.mjs", "node"),
                               ("tsconfig-base.json", "node"), ("tsconfig_node.json", "node"), ("jsconfig.json", "node"),
                               ("bun.lockb", "node"), ("bun.lock", "node"), (".mocharc.cjs", "node"),
                               ("babel.config.js", "node"), (".babelrc", "node"), (".babelrc.json", "node"),
                               ("pyproject.toml", None), ("src/config.ts", None), ("tsconfig.md", None),
                               ("vite.ts", None), ("tsconfig.json.bak", None)):
            self.assertEqual(ecosystems.verifier_owner(path), expected, path)
        self.assertEqual(ecosystems.verifier_sections("pyproject.toml"), ("pytest", "tox"))
        self.assertEqual(ecosystems.verifier_sections("sub/setup.cfg")[:2], ("pytest", "tool:pytest"))
        self.assertEqual(ecosystems.verifier_sections("package.json"), ())  # whole, not by section

    def test_the_program_that_starts_a_command(self):
        for word, expected in (("python", "python"), ("/env/bin/python3.11", "python"), ("pypy3", "python"),
                               ("python.exe", "python"), ("node", "node"), ("/opt/node/bin/node", "node"),
                               ("nodejs", "node"), ("NODE.EXE", "node"), ("node20", None),
                               ("npm", None), ("pytest", None), ("nodemon", None), ("sh", None)):
            self.assertEqual(ecosystems.interpreter_of(word), expected, word)
        # A Python interpreter is what the code takes for one today (runtime_guard.is_python_check), word for word.
        for word in ("python", "Python3", "PYTHON", "python3.EXE", "python3.11", "/usr/bin/python3.12", "pypy", "pypy3",
                     "PyPy3", "pypy3.10", "python.3", "python3.", "pythonw", "python-config", "py", "ipython", "python3 ",
                     "xpython", "pypy.exe", "python3.11.exe.exe", ""):
            today = runtime_guard.is_python_check({"argv": [word]}) if word else False
            self.assertEqual(ecosystems.interpreter_of(word) == "python", today, repr(word))
        for word, expected in (("npm", "node"), ("npx", "node"), ("/usr/bin/pnpm", "node"), ("yarn", "node"),
                               ("bun", "node"), ("bunx", "node"),
                               ("tox", "python"), ("node", None), ("make", None)):
            self.assertEqual(ecosystems.launcher_of(word), expected, word)


if __name__ == "__main__":
    unittest.main()
