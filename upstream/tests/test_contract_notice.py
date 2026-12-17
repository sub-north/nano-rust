# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A manifest that declares no external contract is noticed by plan and review, never refused.

Before: ``nanolize plan`` / ``nanolize review`` and the tools plan_capabilities /
start_execution_review took such a manifest without a word, although it holds its author to the
original's structure and the default is to convert it first. The notice stands beside the result:
on stderr for the commands, in a ``notice`` field for the tools. The plan, the plan file, the
review's saved receipt and every digest are what they were. It is said only where the conversion
can help: the original's measured source holds Python.

A graph-contract manifest is noticed the same way when selected external leaves state their
contract in words only and no retained check covers them: the test design gives the designer of
such a leaf no name a test may import and no program it may run.
"""
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

import test_graph_contract as fixture
from nanolize import capabilities, cli, graph_contract, knowledge, mcp_server
from nanolize.execution_server import execution_review_status, start_execution_review, stop_execution_review

NOTICE = graph_contract.NO_CONTRACT_NOTICE
GO = {"schema_version": 1, "name": "Server", "goal": "Serve.", "capabilities": [
    {"id": "core", "label": "Core", "required": True, "paths": ["server.go"]}], "checks": []}


class ContractNoticeTests(fixture.Project):
    def setUp(self):
        super().setUp()
        # The same legacy manifest with a check that needs no test runner, and a project without Python source.
        self.legacy = {**fixture.MANIFEST, "checks": [{
            "name": "reads", "argv": [sys.executable, "-B", "-c", "import pkg; print(pkg.read({'a': 1}, 'a'))"],
            "capabilities": ["core"], "compare": "output"}]}
        self.go = fixture.repository(self.base / "go", {"server.go": "package main\n\nfunc main() {}\n"})

    def written(self, name, manifest):
        path = self.base / name
        path.write_text(json.dumps(manifest))
        return path

    def command(self, *arguments):
        """One nanolize command: its exit code, what it printed and what it said on stderr."""
        printed, said = io.StringIO(), io.StringIO()
        with redirect_stdout(printed), redirect_stderr(said):
            code = cli.main([*map(str, arguments), "--json"])
        return code, printed.getvalue(), said.getvalue()

    def test_it_is_said_of_a_python_project_whose_manifest_declares_no_external_contract(self):
        legacy = capabilities.plan_capabilities(self.root, self.legacy)
        self.assertEqual(graph_contract.notice(legacy), NOTICE)
        for said in ("holds its author to the original's structure", "nanolize contract-propose", "propose_contract",
                     "fixes only the external contract", "Ignore this notice when the original's structure is to be kept"):
            self.assertIn(said, NOTICE)
        self.assertIsNone(graph_contract.notice(self.plan()))  # a graph-contract manifest
        # The conversion reads Python only: a project without Python source is told nothing.
        other = capabilities.plan_capabilities(self.go, GO)
        self.assertEqual((sorted(other["inventory"]), graph_contract.notice(other)), (["server.go"], None))
        mixed = {"manifest": other["manifest"], "inventory": {"server.go": {}, "tools/build.py": {}}}
        self.assertEqual(graph_contract.notice(mixed), NOTICE)
        self.assertIsNone(graph_contract.notice({**mixed, "inventory": {"server.go": {}, "kernel.pyx": {}}}))

    # What a host agent wrote for the package's metadata as the skill told it to: one sentence.
    WORDS = "The package's metadata names the distribution and gives its version."

    def worded(self, entries=None, checks=(), **fields):
        """The fixture's graph-contract manifest with one more leaf, identity: external with ``entries``
        (WORDS alone by default) unless ``fields`` say otherwise, and with ``checks`` mapped to it."""
        graph = copy.deepcopy(self.graph)
        graph["capabilities"].append({"id": "identity", "label": "Identity", "parent": "app",
                                      "interface": [self.WORDS] if entries is None else entries, **fields})
        graph["checks"] += [{"name": name, "argv": ["python", "-m", "pytest", "tests/test_core.py"],
                             "capabilities": ["identity"]} for name in checks]
        return graph

    def test_an_external_leaf_whose_contract_is_words_only_and_that_no_check_covers_is_named(self):
        # packaging: identity, benchmarks and docs each listed one sentence, as the skill asked for what
        # reading names does not find. The test design reads names in a fixed form only, their designers got
        # an empty list of names, and all three ended the job without a test. Nothing had said so before.
        plan = self.plan(self.worded())
        self.assertEqual((graph_contract.names(plan["manifest"], {"identity"}), graph_contract.words_only(plan)),
                         ([], ["identity"]))
        said = graph_contract.notice(plan)
        self.assertEqual(said, graph_contract.WORDS_ONLY_NOTICE % "identity")
        for words in ("state their contract in words only and no retained check covers them: identity.",
                      "`Public callable|class|name dotted.name`", "`Program path/to/file.py`",
                      "`Public name pkg.__version__`", "map a check to the capability", "make it internal",
                      "Ignore this notice",
                      # The form of each language: a design of vitest or Jest files reads the exports alone, and a
                      # host of a TypeScript project that was told the Python forms only had none to write for its leaf.
                      "a capability of Python source only through names written as `Public callable|class|name",
                      "a capability of TypeScript or JavaScript source only through exports written as "
                      "`Export name of path/to/file.ts`", "a `Program` entry of such a file lets no designed test in",
                      "in the form of its source", "`Export parse of src/index.ts`, with `default` for a default export"):
            self.assertIn(words, said)
        # The example is an entry the design reads, and the dotted form is none to a design of such files.
        exported = {"capabilities": [{"id": "cli", "interface": ["Export parse of src/index.ts"]}]}
        dotted = {"capabilities": [{"id": "cli", "interface": ["Public callable pkg.cli.main(argv)",
                                                               "Program src/cli.ts: the command pkg of the package"]}]}
        self.assertEqual((graph_contract.es_names(exported), graph_contract.es_names(dotted),
                          graph_contract.program_paths(dotted)), (["src/index.ts:parse"], [], []))
        # An entry in the form the test design reads, a program it may run, or a check: nothing is said.
        named = self.worded([self.WORDS, "Public name pkg.__version__"])
        program = self.worded([self.WORDS, "Program pkg/report.py: command-line options --width"])
        for manifest in (named, program, self.worded(checks=["identity tests"])):
            self.assertIsNone(graph_contract.notice(self.plan(manifest)))
        self.assertEqual(graph_contract.names(named, {"identity"}), ["pkg.__version__"])
        # A sentence that reads like the fixed form is none ("Public package"), and a program that is no
        # Python file is none a test can run.
        for entries in (["Public package pkg exposes __title__ and __version__"], ["Program bin/tool: --help"]):
            self.assertEqual(graph_contract.words_only(self.plan(self.worded(entries))), ["identity"])
        # Only what a job would design a test for: not an internal leaf, not one outside the selection.
        self.assertIsNone(graph_contract.notice(self.plan(self.worded([], surface="internal"))))
        self.assertIsNone(graph_contract.notice(self.plan(self.worded(), excluded=["identity"])))
        # Nor a project without Python source, whose leaves no Python name could state.
        other = capabilities.plan_capabilities(self.go, {**GO, "capabilities": [
            {**GO["capabilities"][0], "interface": ["The server answers on port 8080."]}]})
        self.assertEqual((graph_contract.enabled(other["manifest"]), graph_contract.notice(other)), (True, None))

    def test_a_leaf_of_compiled_source_is_named_unless_the_jobs_build_shell_builds_its_source(self):
        # The notice follows what the job's design does. A leaf of C, C++, Rust or Go source whose own source the
        # job's build shell builds gets test files of its own language, which enter through the project's headers
        # and exported items, by no entry: words are all its contract can hold, and it is not named. Every other leaf
        # of such source is named like any leaf in words only: a job with a pytest command asks it for pytest
        # files, which are held to the contract's names, so its designer has no name to enter by. Before, every
        # such leaf was named, the one with a build shell too: its host was told to write an entry that its
        # tests do not read, or to make it internal, which turns their design off.
        from nanolize import execution, execution_readiness, leaf_test_design, leaf_test_validity
        policy = leaf_test_validity.validate_policy({"strict": False})
        sentence = {"surface": "external", "interface": ["What its callers get of it, in the one sentence its host wrote."]}
        c, go = "int add(int a, int b) { return a + b; }\n", "package ids\n\nfunc New() int { return 1 }\n"
        rust = "".join("pub fn f%d(a: i32, b: i32) -> i32 { a + b + %d }\n" % (index, index) for index in range(60))
        crate = '[package]\nname = "%s"\nversion = "0.1.0"\n'
        cdylib = crate % "ext" + '\n[lib]\ncrate-type = ["cdylib"]\n'  # what a Python package's Rust extension builds

        def leaf(name, *paths):
            return {"id": name, "label": name.title(), "parent": "app", "paths": list(paths), **sentence}

        def project(name, files):
            root = fixture.repository(self.base / name, {**fixture.PACKAGE, **files})
            return root, graph_contract.convert(root, fixture.MANIFEST)[0]

        def seen(root, graph, leaves, missing=(), **manifest):
            """Of the plan of ``graph`` with ``leaves`` and what ``manifest`` adds: ({leaf: (its language, whether
            the job starts a designer of that language for it, whether the tree gives the job a build shell for
            it, whether the job's one command, pytest's, asks it for pytest files, whether the notice's list
            holds it)}, the notice, the plan). The job is asked as its design step asks, with the tree, and as
            on a machine that lacks the programs ``missing`` of every compiled language's toolchain (none by
            default): what the machine of this test has on its PATH is never asked."""
            plan = capabilities.plan_capabilities(root, {**copy.deepcopy(graph), **manifest, "capabilities": [
                *copy.deepcopy(graph["capabilities"]), *leaves]}, excluded=[])
            self.assertEqual(leaf_test_design.designed_for(execution._test_template(plan, policy)), "python")
            languages, shelled = leaf_test_validity.leaf_languages(plan), leaf_test_validity.compiled_leaves(plan, root)
            with patch.object(leaf_test_design, "_toolchain_missing", return_value=list(missing)):
                started = leaf_test_design.compiled_started(plan, root)
                own = execution._apart(plan, policy, root)  # asked with a command of their own language
                pytest = execution._asked_by_design(plan, policy, root) - own
                named, said = graph_contract.words_only(plan), graph_contract.notice(plan)
            return ({node["id"]: (languages[node["id"]], node["id"] in started, node["id"] in shelled,
                                  node["id"] in pytest, node["id"] in named) for node in leaves}, said, plan)

        designed, pytest_asked = (True, True, False, False), (False, False, True, True)
        # A leaf whose language has a build shell that does not build the leaf's own source: no designer of its
        # language is started, the pytest command asks it, and it is named like a leaf without a shell.
        unbuilt = (False, True, True, True)
        # A leaf whose shell builds its source, on a machine without the toolchain: no designer of its language is
        # started and the pytest command asks it, and the notice, which does not ask the machine, leaves it out.
        untooled = (False, True, True, False)
        # What the notice says after its own words where a leaf it names is of C, C++, Rust or Go by the source
        # it alone owns, and only there: the notice of a selection of Python source is, byte for byte, the one
        # it was (also the two leaves below that are Python's by a script). Before, such a leaf read "Write
        # what its users reach in the form of its source", of which its source has none, and nothing of the
        # build shell, the one way that gives it tests of its own language.
        # Every project of this test has a retained pytest check, so the sentence is the one that offers a name
        # its users reach from Python (the other rendering has a test of its own, below).
        clause = ("For a capability of C, C++, Rust or Go source among them there is no entry in the form of its source: "
                  "what takes it out of this list is a build shell that builds its source, where one can be declared "
                  "(the manifest's `build_shells`), or a check or, where the job has a pytest command, a name its "
                  "users reach from Python (`Public callable pkg.module.name`).")
        self.assertEqual(graph_contract.WORDS_ONLY_COMPILED_NOTICE, clause)

        def words(leaves, compiled):
            """The notice that names ``leaves`` alone, whole: with the clause where one of them is ``compiled``."""
            return graph_contract.WORDS_ONLY_NOTICE % leaves + (" " + clause if compiled else "")
        # No build shell, by the plan and by the tree: a C file (only the manifest can name the shell of C and
        # C++), a Go file without a go.mod, and a Rust crate below the project's top. Each is asked for pytest
        # files and named. The crate builds only a cdylib, as the extension of a Python package does.
        root, graph = project("bare", {"native/speed.c": c, "native/spare.c": "int twice(int a) { return a + a; }\n",
                                       "CMakeLists.txt": "project(speed C)\nadd_library(speed native/speed.c)\n",
                                       "ids/uuid.go": go, "ext/Cargo.toml": cdylib, "ext/src/lib.rs": rust})
        leaves = [leaf("speed", "native/speed.c"), leaf("ids", "ids/uuid.go"), leaf("ext", "ext/src/lib.rs"),
                  leaf("spare", "native/spare.c")]
        found, said, _ = seen(root, graph, leaves)
        self.assertEqual(found, {"speed": ("cpp", *pytest_asked), "ids": ("go", *pytest_asked), "ext": ("rust", *pytest_asked),
                                 "spare": ("cpp", *pytest_asked)})
        self.assertEqual(said, words("ext, ids, spare, speed", True))
        # With its build shell declared a leaf is designed for in its own language and is no longer named.
        # The shell is asked by the leaf, not by the language. It holds one of the two C files: the job starts
        # no designer of C for the leaf of the other, whose source no knockout reaches, and asks it for pytest
        # files, so that leaf is named like a leaf without a shell. Before, a shell for the language left every
        # leaf of the language out, and only the readiness of a review named this one.
        cpp = {"cpp": {"kind": "sources", "sources": ["native/speed.c"]}}
        found, said, plan = seen(root, graph, leaves, build_shells=cpp)
        self.assertEqual((found["speed"], found["spare"], found["ext"], said),
                         (("cpp", *designed), ("cpp", *unbuilt), ("rust", *pytest_asked), words("ext, ids, spare", True)))
        self.assertEqual({name: (entry["reason"], entry["files"])
                          for name, entry in leaf_test_design.compiled_unreached(plan, root).items()},
                         {"spare": ("knockout_units_missing", ["native/spare.c"])})
        self.assertEqual([(note["code"], note["capabilities"]) for note in execution_readiness._unreached(plan, root)],
                         [("knockout_units_missing", ["spare"])])
        # Under a shell of the kind cmake which files are built is the answer of a configured build (every
        # source file counts before the first), and the notice does not turn on whether somebody built in this
        # checkout: every leaf of C source counts as built, whatever the design's reading of the tree says.
        found, said, built = seen(root, graph, leaves, build_shells={"cpp": {"kind": "cmake", "targets": ["speed"]}})
        self.assertEqual((found["speed"], found["spare"], said), (("cpp", *designed), ("cpp", *designed), words("ext, ids", True)))
        with patch.object(leaf_test_design, "compiled_asked", return_value={}):  # a reading that finds no leaf built
            self.assertEqual((graph_contract.words_only(built), graph_contract.words_only(plan)),
                             (["ext", "ids"], ["ext", "ids", "spare", "speed"]))
        # For this crate no shell can be declared (no Rust program is built against a cdylib): the manifest
        # that names it is refused. An entry written as a name takes a leaf off the list, whatever it names:
        # the notice asks the entry's form, and the name is what the leaf's designer is given. Whether a pytest
        # file can import it is not the notice's to know: the Go leaf below is asked for pytest files and given
        # the name ids.New, which the contract's gate lets a pytest file use, and no Python module holds it.
        with self.assertRaisesRegex(ValueError, "build_shells.rust: the rust build shell names the crate ext, and no "
                                                "designed file can be built against it: its library is of the kind cdylib"):
            seen(root, graph, leaves, build_shells={"rust": {"crate": "ext", "path": "ext"}})
        entered = {**leaves[1], "interface": [*sentence["interface"], "Public callable ids.New()"]}
        found, said, plan = seen(root, graph, [entered, leaves[0], leaves[2], leaves[3]])
        self.assertEqual((found["ids"], said), (("go", False, False, True, False), words("ext, spare, speed", True)))
        self.assertEqual((graph_contract.names(plan["manifest"], {"ids"}),
                          [name for name in plan["inventory"] if name.startswith("ids/") and name.endswith(".py")],
                          graph_contract.outside(graph_contract.uses("from ids import New\n", ["pkg", "ids"], strict=True),
                                                 graph_contract.names(plan["manifest"]))), (["ids.New"], [], []))
        # A build shell for each language: the manifest's for C, the package files at the project's top for Rust
        # and Go. No leaf of the three is named. A leaf of Rust source that also owns a Python script is Python's
        # until the manifest names the shell (the one read from Cargo.toml does not count for that): it is asked
        # for pytest files and named, and with the shell named it is Rust's and is not. A leaf of as much Python
        # as Rust stays Python's and named, whatever the manifest names.
        root, graph = project("top", {"native/speed.c": c, "go.mod": "module example.test/ids\n\ngo 1.21\n", "uuid.go": go,
                                      "Cargo.toml": crate % "kernel", "src/lib.rs": rust, "src/table.rs": rust,
                                      "tools/gen.py": "print(1)\n", "tools/emit.rs": "pub fn emit() -> u8 { 1 }\n",
                                      "tools/emit.py": "print(1)\n"})
        leaves = [leaf("speed", "native/speed.c"), leaf("ids", "uuid.go"), leaf("kernel", "src/lib.rs"),
                  leaf("table", "src/table.rs", "tools/gen.py"), leaf("emit", "tools/emit.rs", "tools/emit.py")]
        found, said, _ = seen(root, graph, leaves, build_shells=cpp)
        self.assertEqual(found, {"speed": ("cpp", *designed), "ids": ("go", *designed), "kernel": ("rust", *designed),
                                 "table": ("python", *pytest_asked), "emit": ("python", *pytest_asked)})
        self.assertEqual(said, words("emit, table", False))
        # The notice does not turn on the machine that plans. Where the programs that build a language are not
        # on the job's PATH, no designer of that language is started and the pytest command asks its leaves;
        # they have their shells, and the notice is the one of a machine that has the programs.
        lacking, unchanged, top = seen(root, graph, leaves, missing=["cc"], build_shells=cpp)
        self.assertEqual(lacking, {"speed": ("cpp", *untooled), "ids": ("go", *untooled), "kernel": ("rust", *untooled),
                                   "table": ("python", *pytest_asked), "emit": ("python", *pytest_asked)})
        self.assertEqual(unchanged, said)
        found, said, _ = seen(root, graph, leaves, build_shells={**cpp, "rust": {"crate": "kernel", "path": "."}})
        self.assertEqual((found["table"], found["emit"], said),
                         (("rust", *designed), ("python", *pytest_asked), words("emit", False)))
        # A package file that cannot be parsed gives no shell, as it gives the job none: its leaf is named.
        (root / "Cargo.toml").write_text("[package\n")
        self.assertEqual((sorted(leaf_test_validity.compiled_leaves(top, root)), graph_contract.words_only(top)),
                         (["ids", "speed"], ["emit", "kernel", "table"]))
        # A build shell of Rust or of Go is not asked by the leaf. The toolkit counts every file of the leaf that
        # is there, so the design asks every leaf of the language for files of its own language, also one whose
        # file lies in another crate than the shell names, and the notice leaves them all out: the texts say
        # that such a shell takes every leaf of its language out of the list.
        root, graph = project("crates", {"Cargo.toml": '[workspace]\nmembers = ["kernel", "other"]\n',
                                         "kernel/Cargo.toml": crate % "kernel", "kernel/src/lib.rs": rust,
                                         "other/Cargo.toml": crate % "other", "other/src/lib.rs": rust})
        found, said, plan = seen(root, graph, [leaf("kernel", "kernel/src/lib.rs"), leaf("other", "other/src/lib.rs")],
                                 build_shells={"rust": {"crate": "kernel", "path": "kernel"}})
        self.assertEqual((found, said), ({"kernel": ("rust", *designed), "other": ("rust", *designed)}, None))
        self.assertEqual((sorted(leaf_test_design.compiled_asked(plan, root)), leaf_test_design.compiled_unreached(plan, root)),
                         (["kernel", "other"], {}))
        # The shell is read in the plan's repository, as the job's design step reads it. A Cargo.toml at the
        # project's top is a build shell by its name, and the tree gives none where its crate builds only a
        # cdylib: no designer of Rust is started, the job asks the leaf for pytest files, and the leaf is named.
        # The plan's names alone say otherwise. They are read only for a plan that names no root, for one
        # whose root is no directory, and where the reading of the tree raises.
        root, graph = project("cdylib", {"Cargo.toml": cdylib, "src/lib.rs": rust})
        found, said, plan = seen(root, graph, [leaf("ext", "src/lib.rs")])
        self.assertEqual((found, said), ({"ext": ("rust", *pytest_asked)}, words("ext", True)))
        self.assertEqual(sorted(leaf_test_design.compiled_started(plan)), ["ext"])  # what the plan's names alone say
        self.assertEqual([(note["code"], note["capabilities"]) for note in execution_readiness._unshelled(plan, root)],
                         [("build_shell_missing", ["ext"])])
        self.assertTrue(Path(plan["root"]).samefile(root))
        nowhere = {key: value for key, value in plan.items() if key != "root"}
        for unread in (nowhere, {**plan, "root": ""}, {**plan, "root": str(self.base / "gone")}):
            self.assertEqual((graph_contract.words_only(unread), graph_contract.notice(unread)), ([], None))
        # What a reader of the tree can raise: the three the job's own readers catch, and TypeError, which the
        # Rust toolkit raises for a crate-type that holds something else than words. The notice stands beside
        # a plan that is already made: before, such a package file ended the call that planned.
        for raised in (OSError("unreadable"), ValueError("refused"), RuntimeError("stopped"), TypeError("unhashable")):
            with patch.object(leaf_test_validity, "_build_shell", side_effect=raised):  # what reads the tree alone
                self.assertEqual((graph_contract.words_only(plan), graph_contract.notice(plan)), ([], None), raised)
        (root / "Cargo.toml").write_text(crate % "ext" + '\n[lib]\ncrate-type = [["cdylib"]]\n')
        self.assertIn(graph_contract.words_only(plan), ([], ["ext"]))  # the names' answer, or "no shell": no error
        # The tools that give the notice, and the page that describes it, say what the cases above show, each
        # in the same terms: whom it does not name (a leaf whose own source the job's build shell builds), that
        # a leaf without a shell or whose source the shell does not build is named like any other and what it
        # then needs, the crate for which no shell can be declared, the leaf with a Python script and its tenth,
        # where the shell is read, and what stays unasked (the toolchain; which files a cmake shell builds).
        # Before, none of the three spoke of a leaf of such source.
        told = ("A leaf of C, C++, Rust or Go source whose own source the job's build shell builds is not named: the "
                "job designs tests of its own language for it, which enter by no entry (the toolchain is not asked: "
                "where it is missing for the job, such a leaf is asked for pytest files and is not named either). "
                "Whether a shell builds the leaf's own source is asked of a sources shell alone: under a cmake shell "
                "every leaf of C or C++ source counts as built, since which files that shell builds is known only once "
                "the tree is configured, and a build shell of Rust or of Go takes every leaf of that language out of "
                "the list, whichever crate or module holds its files. Without a build shell such a leaf is named like "
                "any other, and so is a leaf of C or C++ source none of whose source files a sources shell holds in "
                "its patterns (a leaf of headers alone counts as built): a job with a pytest command asks it for "
                "pytest files, which enter through the Public and Program entries alone, so declare a build shell that "
                "builds its source in the manifest (build_shells) or give it a check or, where the job has a pytest "
                "command, such an entry of a name its users reach from Python, after which it is no longer named; "
                "where no shell can be declared (a Rust crate that builds only a cdylib), the check or that entry is "
                "the way. A job without a pytest command asks nobody for tests of such a leaf: there an entry takes it "
                "off the list and gives it no test, and the notice offers none where the plan shows no such command "
                "(no retained check starts pytest, no selected capability holds Python source). A leaf that owns a "
                "Python script beside its Rust or Go source is a Python leaf, and named, until the manifest names the "
                "shell, which makes it a leaf of its other language where Python is less than a tenth of its own "
                "source; with a tenth or more it stays a Python leaf, and named. The shell is read as the job reads it "
                "where planning has the repository: the manifest's entry, else the Cargo.toml or go.mod at the "
                "project's top, and where that file gives the job no shell (such a crate, or a workspace without a "
                "package of its own) the leaf is named.")
        page = ("The note does not name a leaf of C, C++, Rust or Go source whose own source the job's build shell "
                "builds: the job designs tests of its own language for it, and a test file of such a language enters "
                "through the project's public headers and exported items, by no entry. The note does not ask for the "
                "toolchain: where it is missing for the job, such a leaf is asked for pytest files and is not named "
                "either. Whether a shell builds the leaf's own source is asked of a shell of the kind `sources` alone: "
                "under a `cmake` shell every leaf of C or C++ source counts as built, since which files that shell "
                "builds is known only once the tree is configured, and a build shell of Rust or of Go takes every leaf "
                "of that language out of the list, whichever crate or module holds its files. A leaf of such source "
                "without a build shell is named like any other, and so is a leaf of C or C++ source none of whose "
                "source files a shell of the kind `sources` holds in its patterns (a leaf of headers alone counts as "
                "built): where the job has a pytest command it asks such a leaf for pytest files, which enter through "
                "the `Public` and `Program` entries alone. It needs a build shell that builds its source declared in "
                "the manifest (`build_shells`), a check or, where the job has a pytest command, such an entry of a "
                "name its users reach from Python, after which it is no longer named; where no shell can be declared "
                "(a Rust crate that builds only a `cdylib`), the check or that entry is the way. A job without a "
                "pytest command asks nobody for tests of such a leaf: there an entry takes it off the list and gives "
                "it no test, and the note offers none where the plan shows no such command (no retained check starts "
                "pytest, no selected capability holds Python source). A leaf that owns a Python script beside its Rust "
                "or Go source is a Python leaf, and named, until the manifest names the shell, which makes it a leaf "
                "of its other language where Python is less than a tenth of its own source; with a tenth or more it "
                "stays a Python leaf, and named. The note reads the shell as the job does where planning has the "
                "repository: the manifest's entry, else the `Cargo.toml` or `go.mod` at the project's top, and where "
                "that file gives the job no shell (such a crate, or a workspace without a package of its own) the leaf "
                "is named. A package file that cannot be read or parsed gives no shell either. A plan that names no "
                "repository, or one whose repository is no directory, is read by its names: such a file at the top "
                "then counts as the shell.")
        document = (Path(__file__).resolve().parents[1] / "docs" / "graph-rewrite.md").read_text(encoding="utf-8")
        for text, words in ((mcp_server.plan_capabilities.__doc__, "or make it internal. " + told + " Give the manifest itself"),
                            (mcp_server.start_execution_review.__doc__,
                             "and that no retained check covers, but no leaf of C, C++, Rust or Go source whose own "
                             "source the job's build shell builds: the job designs tests of its own language for it, "
                             "and a leaf of such source without a shell, or of C or C++ source that a sources shell "
                             "does not build, is named like any other; a build shell of Rust or of Go takes every leaf "
                             "of that language out of the list (see plan_capabilities). scope_check in the receipt"),
                            (document, "(a Python file with `runpy.run_path`). " + page + " It reads the Python source"),
                            # The page's sentence on the designer speaks of the leaves the note names again: the
                            # sentence on the leaves of compiled source had come to stand between the two.
                            (document, "The note names them (the first twenty, and how many more). The test design "
                                       "gives the designer of such a leaf no name a test may import")):
            self.assertIn(words, " ".join(text.split()))

    def test_a_compiled_leaf_is_offered_no_name_where_no_job_of_the_plan_asks_for_pytest_files(self):
        # A project of TypeScript source without Python, with a Rust crate that builds only a cdylib (what a
        # native module of a Node package builds): no shell can be declared for the crate. The job's one command
        # is vitest's, and it asks a leaf of its own source alone: nobody is asked for tests of the crate's
        # leaf. The notice names it, and says of it the shell and a check, and no name. Before, it offered "a
        # name its users reach (`Public callable pkg.module.name`)": such an entry takes the leaf off the list,
        # no designer is ever given it, and nothing says any more that the leaf has no test.
        import test_contract_languages as node
        from nanolize import execution, leaf_test_design, leaf_test_validity
        policy = leaf_test_validity.validate_policy({"strict": False})
        rust = "".join("pub fn f%d(a: i32, b: i32) -> i32 { a + b + %d }\n" % (index, index) for index in range(20))
        root = fixture.repository(self.base / "node", {
            **node.ES, "ext/Cargo.toml": '[package]\nname = "ext"\nversion = "0.1.0"\n\n[lib]\ncrate-type = ["cdylib"]\n',
            "ext/src/lib.rs": rust})
        given = json.loads(json.dumps(node.ES_MANIFEST))
        given["capabilities"].append({"id": "ext", "label": "Ext", "parent": "app", "paths": ["ext/src/lib.rs"]})
        graph = graph_contract.convert(root, given)[0]
        stands = [graph_contract.STRUCTURE_STANDS % ".rs"]  # the one sentence the conversion writes for such source
        unasked = ("For a capability of C, C++, Rust or Go source among them there is no entry in the form of its source: "
                   "what takes it out of this list is a build shell that builds its source, where one can be declared "
                   "(the manifest's `build_shells`), or a check.")
        self.assertEqual(graph_contract.WORDS_ONLY_COMPILED_NO_PYTEST_NOTICE, unasked)

        def seen(**changed):
            """Of the plan of the converted manifest with ``changed`` of the leaf ext or of the manifest: (what
            the job's one command designs, whether the design asks ext, the names its designer would be given,
            the notice's list, the notice)."""
            manifest = copy.deepcopy(graph)
            extra = changed.pop("capabilities", [])
            checks = changed.pop("checks", [])
            next(item for item in manifest["capabilities"] if item["id"] == "ext").update(changed)
            manifest["capabilities"] += extra
            manifest["checks"] += checks
            plan = capabilities.plan_capabilities(root, manifest, excluded=[])
            return (leaf_test_design.designed_for(execution._test_template(plan, policy)),
                    "ext" in execution._asked_by_design(plan, policy, root), graph_contract.names(plan["manifest"], {"ext"}),
                    graph_contract.words_only(plan), graph_contract.notice(plan))
        self.assertEqual(seen(), ("node", False, [], ["ext"], graph_contract.WORDS_ONLY_NOTICE % "ext" + " " + unasked))
        # The entry the other rendering offers: off the list, a name for a designer that is never asked.
        self.assertEqual(seen(interface=[*stands, "Public callable ext.f1(a, b)"]), ("node", False, ["ext.f1"], [], None))
        # What is left there: a check mapped to the leaf.
        self.assertEqual(seen(checks=[{"name": "cargo", "argv": ["cargo", "test"], "capabilities": ["ext"]}]),
                         ("node", False, [], [], None))
        # A selection of such a project that names no leaf of compiled source keeps the notice's own words alone.
        words = {"id": "docs", "label": "Docs", "parent": "app", "interface": ["What the documentation says of the package."]}
        self.assertEqual(seen(interface=[*stands, "Public callable ext.f1(a, b)"], capabilities=[words])[3:],
                         (["docs"], graph_contract.WORDS_ONLY_NOTICE % "docs"))
        self.assertEqual(seen(capabilities=[words])[3:],
                         (["docs", "ext"], graph_contract.WORDS_ONLY_NOTICE % "docs, ext" + " " + unasked))

    def test_many_such_leaves_are_named_up_to_a_bound_and_the_rest_counted(self):
        graph = self.worded()
        graph["capabilities"] += [{"id": "words%02d" % index, "label": "Words", "parent": "app", "interface": [self.WORDS]}
                                  for index in range(graph_contract.MAX_NOTICED + 2)]
        plan = self.plan(graph)
        found = graph_contract.words_only(plan)
        self.assertEqual((len(found), found[0], found[-1]), (graph_contract.MAX_NOTICED + 3, "identity", "words21"))
        self.assertIn(": " + ", ".join(found[:graph_contract.MAX_NOTICED]) + " and 3 more. ", graph_contract.notice(plan))

    def test_the_plan_command_and_the_plan_tool_say_it_and_the_plan_is_what_it_was(self):
        worded = self.worded()
        said = graph_contract.WORDS_ONLY_NOTICE % "identity"
        plain = capabilities.plan_capabilities(self.root, worded, excluded=[])
        code, printed, noted = self.command("plan", self.root, "--capabilities", self.written("worded.json", worded),
                                            "--scope", "all")
        self.assertEqual((code, noted), (0, "nanolize: note: " + said + "\n"))
        self.assertNotIn("notice", json.loads(printed))
        noticed = mcp_server.plan_capabilities(str(self.root), worded, excluded=[])
        self.assertEqual((next(iter(noticed)), noticed["notice"]), ("notice", said))
        # Beside the plan: the notice, and the scope check's report of the selection.
        self.assertEqual({key: value for key, value in noticed.items() if key not in {"notice", "scope_check"}}, plain)
        self.assertEqual(knowledge._validated_plan(noticed), knowledge._validated_plan(plain))  # in no digest
        # Both tools' descriptions say what the notice of such a manifest is.
        self.assertIn("state their contract in words only", mcp_server.plan_capabilities.__doc__)
        described = " ".join(mcp_server.plan_capabilities.__doc__.split())
        for words in ("Public callable|class|name dotted.name or Program path/to/file.py where its source is Python",
                      "as Export name of path/to/file.ts where it is TypeScript or JavaScript (Export parse of src/index.ts;",
                      "an entry in the form of its source or a check, or make it internal"):
            self.assertIn(words, described)
        self.assertIn("interface is words only", mcp_server.start_execution_review.__doc__)

    def test_plan_says_it_on_stderr_and_prints_and_writes_the_plan_it_always_did(self):
        manifest, output, silent = self.written("legacy.json", self.legacy), self.base / "plan.json", self.base / "silent.json"
        code, printed, said = self.command("plan", self.root, "--capabilities", manifest, "--output", output)
        self.assertEqual((code, said), (0, "nanolize: note: " + NOTICE + "\n"))
        plain = capabilities.plan_capabilities(self.root, self.legacy)

        def plan_of(text):
            """What the command printed, without the scope check's receipt beside the plan (the whole report
            is written into a state directory, and none was named here)."""
            shown = json.loads(text)
            self.assertEqual(shown.pop("scope_check")["operation"], "scope_check")
            return shown
        self.assertEqual(plan_of(printed), {**plain, "plan_path": str(output)})
        self.assertEqual(json.loads(output.read_text()), plain)
        with patch.object(graph_contract, "notice", return_value=None):  # the command as it was before
            code, unsaid, nothing = self.command("plan", self.root, "--capabilities", manifest, "--output", silent)
        self.assertEqual((code, nothing, silent.read_bytes()), (0, "", output.read_bytes()))
        self.assertEqual(plan_of(unsaid.replace(str(silent), str(output))), plan_of(printed))
        # Nothing is said of a graph-contract manifest, nor of a project the conversion cannot read.
        for root, written in ((self.root, self.written("graph.json", self.graph)), (self.go, self.written("go.json", GO))):
            with self.subTest(manifest=written.name):
                code, printed, said = self.command("plan", root, "--capabilities", written)
                self.assertEqual((code, said), (0, ""))
                self.assertNotIn("notice", json.loads(printed))

    def test_the_plan_tool_says_it_beside_a_plan_that_every_tool_takes_back(self):
        plain = capabilities.plan_capabilities(self.root, self.legacy)
        view = self.base / "tree.html"
        for options, extra in (({}, {}), ({"html_output": str(view)}, {"html_path": str(view)})):
            with self.subTest(options=options):
                noticed = mcp_server.plan_capabilities(str(self.root), self.legacy, **options)
                self.assertEqual((next(iter(noticed)), noticed["notice"]), ("notice", NOTICE))
                self.assertEqual({key: value for key, value in noticed.items() if key not in {"notice", "scope_check"}},
                                 {**plain, **extra})
        # The frozen plan and its digest are those of the plan without the notice.
        self.assertEqual(knowledge._validated_plan(noticed), knowledge._validated_plan(plain))
        frozen = [mcp_server.capture_capability_baseline(str(self.root), plan, output=str(self.base / name),
                                                         allow_execution=True, check_validation=False)
                  for plan, name in ((plain, "plain-baseline.json"), (noticed, "noticed-baseline.json"))]
        self.assertEqual([item["verification_status"] for item in frozen], ["ready", "ready"])
        self.assertEqual(frozen[1]["plan_sha256"], frozen[0]["plan_sha256"])
        saved = [json.loads((self.base / name).read_text())["plan"] for name in ("plain-baseline.json", "noticed-baseline.json")]
        self.assertEqual(saved[1], saved[0])
        self.assertNotIn("notice", saved[1])
        self.assertNotIn("notice", mcp_server.plan_capabilities(str(self.root), self.graph, excluded=[]))
        self.assertNotIn("notice", mcp_server.plan_capabilities(str(self.go), GO))

    def test_a_review_says_it_in_what_it_returns_and_keeps_its_records_as_they_were(self):
        runner = self.base / "runner.py"
        runner.write_text("import sys\nsys.stdin.read()\n")
        cases = (("legacy", self.root, self.legacy, True), ("graph", self.root, self.graph, False), ("go", self.go, GO, False))
        for name, root, manifest, noticed in cases:
            with self.subTest(manifest=name):
                state = self.base / ("state-" + name)
                receipt = start_execution_review(root, self.written(name + "-review.json", manifest), state,
                                                 runner_argv=[sys.executable, str(runner), "{worktree}"],
                                                 allow_execution=True, strategy="fixed", public=False, check_validation=False)
                self.addCleanup(stop_execution_review, state, receipt["review_id"])
                self.assertEqual(receipt.get("notice"), NOTICE if noticed else None)
                self.assertEqual("notice" in receipt, noticed)
                # Started all the same; what the review keeps and reports does not carry the notice.
                status = execution_review_status(state, receipt["review_id"])
                self.assertEqual(status["status"], "ready")
                # Nor what a review says of the input branch it runs from (the fixtures' repositories are on
                # one, where a conversion writes): said beside the receipt in the same way.
                # Nor why a Submit of the selection is refused: the project without Python source has no check
                # at all here, so nothing would verify a job of it, and the conversion is no way out for it.
                # Nor what the readiness audit tells of the selection (check_notes): no test can be designed for
                # that project's selection, which a review says before the Submit.
                # What else of the original could be kept as it is (keep_rule.candidates) is not said of it: its
                # one file is code a compiler reads, and in a project without Python source that is the
                # project's own code, no candidate to keep.
                # Nor what a review without an installation check warns of (submit_warnings): these are started without one.
                self.assertEqual({key: value for key, value in receipt.items()
                                  if key not in ("notice", "input_branch", "submit_refusals", "submit_warnings", "check_notes")},
                                 status)
                self.assertEqual(("submit_refusals" in receipt, "check_notes" in receipt, "carry_candidates" in receipt),
                                 (name == "go", name == "go", False))
                if name == "go":
                    self.assertRegex(receipt["check_notes"][0], "^No test is designed for this selection")
                    self.assertRegex(receipt["submit_refusals"][0], "^Nothing would verify a rewrite of this selection: .*"
                                     "Add a check that covers a selected capability \\(an output comparison written as "
                                     "a command\\), then plan and start the review again$")
                self.assertEqual(receipt["input_branch"]["branch"], "nanolize/input-0a1b2c3d")
                kept = (state / "reviews" / receipt["review_id"] / "receipt.json").read_text()
                self.assertNotIn("notice", json.loads(kept))
                self.assertNotIn("input_branch", json.loads(kept))

    def test_a_review_names_the_leaves_of_its_selection_whose_contract_is_words_only(self):
        runner = self.base / "runner.py"
        runner.write_text("import sys\nsys.stdin.read()\n")
        # identity is optional: the review that starts with everything selected names it, the default one does not.
        for scope, said in (("all", graph_contract.WORDS_ONLY_NOTICE % "identity"), ("core", None)):
            with self.subTest(scope=scope):
                state = self.base / ("state-" + scope)
                receipt = start_execution_review(self.root, self.written("worded-review.json", self.worded()), state,
                                                 runner_argv=[sys.executable, str(runner), "{worktree}"],
                                                 allow_execution=True, strategy="fixed", public=False,
                                                 scope_preset=scope, check_validation=False)
                self.addCleanup(stop_execution_review, state, receipt["review_id"])
                self.assertEqual(receipt.get("notice"), said)
                kept = (state / "reviews" / receipt["review_id"] / "receipt.json").read_text()
                self.assertNotIn("notice", json.loads(kept))  # beside the receipt, never in the review's records

    def test_the_review_command_says_it_on_stderr_and_the_tool_in_its_receipt(self):
        receipt = {"review_id": "a" * 32, "status": "ready", "url": "http://127.0.0.1:1"}
        arguments = ("review", self.root, "--capabilities", "caps.json", "--state-root", self.base / "state", "--allow-execution")
        for returned, said in (({**receipt, "notice": NOTICE}, "nanolize: note: " + NOTICE + "\n"), (dict(receipt), "")):
            with self.subTest(noticed=bool(said)), \
                    patch("nanolize.execution_server.start_execution_review", return_value=returned):
                self.assertEqual(self.command(*arguments), (0, json.dumps(receipt, indent=2) + "\n", said))
                self.assertEqual(mcp_server.start_execution_review(str(self.root), "caps.json", "state", allow_execution=True),
                                 returned)
