# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which leaves and which claims a job with performance acceptance on can measure, asked of a plan alone:
the dispatch by a leaf's own language (never by the selection), the reason a leaf or a claim is given where
it gets no benchmark, and the three classes those reasons are of. Plans written by hand; nothing is read
from a tree and nothing runs."""

from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from nanolize import execution, languages, leaf_test_design, performance
from nanolize.leaf_test_design import Targets, build_shells, claim_targets, own_sources, performance_targets


def node(identifier, files, parent=None):
    return {"id": identifier, "label": identifier, "parent": parent, "files": list(files), "required": False}


def plan(nodes, kept=None, manifest=None, tokens=None, lines=None, listed=(), imports=None, relations=None):
    """A plan of ``nodes`` that selects ``kept`` (all of them unless given). ``tokens`` / ``lines``: sizes by
    file, as a plan's size measurement and its inventory keep them; ``listed``: other files the measurement
    knows (a package file at the project's top). ``imports``: the plan's import table ({file: the files it
    imports}; {} for a table that lists nothing; None for a plan without one); ``relations``: the references
    of a bound structure index, (source capability, target capability) each."""
    measured = {name: {"category": "source", "tokens": size} for name, size in (tokens or {}).items()}
    measured.update({name: {"category": "configuration", "tokens": 10} for name in listed})
    return {"capabilities": nodes, "selection": {"kept": [item["id"] for item in nodes] if kept is None else list(kept)},
            "manifest": manifest or {},
            **({"file_imports": imports} if imports is not None else {}),
            **({"understanding": {"relations": [{"source": source, "target": target, "kind": "related",
                                                 "evidence": "extracted", "counts": {"imports": 1}}
                                                for source, target in relations]}} if relations is not None else {}),
            **({"size_measurement": {"inventory": measured}} if measured else {}),
            **({"inventory": {name: {"lines": size} for name, size in lines.items()}} if lines else {})}


def claim(identifier, capability, **more):
    return {"id": identifier, "kind": "benchmark", "capability": capability, "device": "cpu", "measures": "Work.",
            "source": {"file": "README.md", "line": 1, "quote": "a quoted line"}, **more}


CPP_SHELL = {"build_shells": {"cpp": {"kind": "cmake", "subdirectory": ".", "targets": ["core"]}}}


class Designing(unittest.TestCase):
    """Tests of the rule for the leaves of compiled languages: with the compiled generator among those the
    job has, as it is once the job's design step asks each target of the generator of its language."""

    def setUp(self):
        having = patch.object(leaf_test_design, "BENCHMARK_GENERATORS", ("native", "compiled"))
        having.start()
        self.addCleanup(having.stop)


class TodayTests(unittest.TestCase):
    """The generators a job has: Python's, the compiled toolkit's and the one of ES modules."""

    def test_a_compiled_leaf_is_a_target_since_the_job_designs_for_its_language(self):
        self.assertEqual(leaf_test_design.BENCHMARK_GENERATORS, ("native", "compiled", "node"))
        # A Python package with a Rust extension and a C one, each with what builds it: every leaf gets a
        # session of its own language's designer.
        nodes = [node("api", ["pkg/api.py"]), node("core", ["rust/src/lib.rs"]), node("speedups", ["pkg/_speedups.c"])]
        mixed = plan(nodes, manifest=CPP_SHELL, listed=["Cargo.toml"])
        found = performance_targets(mixed, {})
        self.assertEqual((found, found.languages), ((["api", "core", "speedups"], {}),
                                                    {"api": "python", "core": "rust", "speedups": "cpp"}))
        # A Go project with one claim: its capability is the claim's target.
        go = plan([node("uuid", ["uuid.go", "version4.go"])], listed=["go.mod"])
        found = claim_targets(go, {}, [claim("claim-1", "uuid")])
        self.assertEqual((found[0], found[2], found.languages), (["uuid"], {}, {"uuid": "go"}))
        # A job that had Python's generator alone asked no designer of Python benchmarks for a Rust or a C leaf,
        # and said of a claim on a Go leaf why it is not measured: the rule a language without a generator of
        # the job's still goes by.
        with patch.object(leaf_test_design, "BENCHMARK_GENERATORS", ("native",)):
            found = performance_targets(mixed, {})
            self.assertEqual((found, found.languages), ((["api"], {"core": "language_without_designed_benchmark",
                                                                   "speedups": "language_without_designed_benchmark"}),
                                                        {"api": "python"}))
            self.assertEqual(claim_targets(go, {}, [claim("claim-1", "uuid")]),
                             ([], {}, {"claim-1": "language_without_designed_benchmark"}))
        self.assertEqual(performance.reason_class("language_without_designed_benchmark"), "cannot_measure")

class TargetsShapeTests(Designing):
    def test_the_answer_is_the_tuple_it_was_and_says_each_target_s_language(self):
        found = performance_targets(plan([node("a", ["a.py"]), node("b", ["b.ts"])]), {})
        leaves, without = found  # unpacked as every caller unpacks it
        self.assertEqual((leaves, without), (["a"], {"b": "language_without_designed_benchmark"}))
        self.assertEqual(found, (["a"], {"b": "language_without_designed_benchmark"}))  # compared as every test compares it
        self.assertEqual((found[0], found.languages), (["a"], {"a": "python"}))
        self.assertIsInstance(found, tuple)
        again = copy.deepcopy(found)
        self.assertEqual((again, again.languages, type(again)), (found, {"a": "python"}, Targets))
        self.assertIsNot(again.languages, found.languages)

    def test_the_claims_answer_names_the_languages_of_the_capabilities_it_gives_claims_to(self):
        nodes = [node("py", ["tool.py"]), node("native", ["src/core.cpp"]), node("idle", ["idle.py"])]
        found = claim_targets(plan(nodes, manifest=CPP_SHELL), {}, [claim("claim-1", "native"), claim("claim-2", "py")])
        targets, given, unmeasured = found
        self.assertEqual((targets, sorted(given), unmeasured), (["native", "py"], ["native", "py"], {}))
        # Only of the targets: a leaf no claim names is in neither list.
        self.assertEqual(found.languages, {"native": "cpp", "py": "python"})
        self.assertEqual(claim_targets(plan(nodes), {}, []).languages, {})

    def test_a_claim_that_names_a_command_is_given_to_no_designer_and_has_no_reason(self):
        nodes = [node("py", ["tool.py"]), node("native", ["src/core.cpp"]), node("out", ["out.py"])]
        claims = [claim("claim-1", "py", command="speed"), claim("claim-2", "py"), claim("claim-3", "native", command="speed"),
                  claim("claim-4", "out", command="other"), claim("claim-5", "nowhere", command="speed")]
        found = claim_targets(plan(nodes, kept=["py", "native"]), {}, claims)
        targets, given, unmeasured = found
        # Whatever its capability is in this job: a target, a leaf without a build shell, one left out, none of the plan.
        self.assertEqual((targets, [item["id"] for item in given["py"]], unmeasured), (["py"], ["claim-2"], {}))
        self.assertEqual(found.commanded, {"claim-1": "speed", "claim-3": "speed", "claim-4": "other", "claim-5": "speed"})
        self.assertEqual(given["py"][0]["position"], 1)  # its place in the owner's list, as before
        # A capability all of whose claims name a command gets no session.
        only = claim_targets(plan(nodes), {}, claims[:1])
        self.assertEqual((only, only.languages, only.commanded), (([], {}, {}), {}, {"claim-1": "speed"}))
        self.assertEqual(claim_targets(plan(nodes), {}, [claim("claim-2", "py")]).commanded, {})
        again = copy.deepcopy(found)
        self.assertEqual((again, again.commanded), (found, found.commanded))

    def test_an_answer_that_names_no_language_is_read_as_one_of_python_leaves(self):
        # What a caller that stands in for performance_targets returns (a plain tuple, as before): every target
        # was a Python leaf then.
        from unittest.mock import patch
        with patch.object(leaf_test_design, "performance_targets", return_value=(["a", "b"], {})):
            found = claim_targets(plan([node("a", ["a.py"]), node("b", ["b.py"])]), {}, [claim("claim-1", "b")])
        self.assertEqual((found, found.languages), ((["b"], {"b": [{**claim("claim-1", "b"), "position": 0}]}, {}), {"b": "python"}))


class LanguageOfALeafTests(Designing):
    """By leaf, never by selection."""

    NODES = [node("decode", ["src/context.cpp", "src/batch.cpp", "src/context.h"]), node("sampling", ["src/sampling.cpp"]),
             node("convert", ["convert.py"])]

    def test_one_python_file_in_the_selection_sends_no_cpp_leaf_to_the_python_generator(self):
        found = performance_targets(plan(self.NODES, manifest=CPP_SHELL), {})
        self.assertEqual(found, (["convert", "decode", "sampling"], {}))  # the selected leaves, in their order
        self.assertEqual(found.languages, {"decode": "cpp", "sampling": "cpp", "convert": "python"})
        self.assertEqual({leaf: languages.generator(name, "benchmark") for leaf, name in found.languages.items()},
                         {"decode": "compiled", "sampling": "compiled", "convert": "native"})
        # Without a build shell the C++ leaves get no session at all: the Python leaf is still the only one
        # the Python generator is asked for.
        found = performance_targets(plan(self.NODES), {})
        self.assertEqual((found, found.languages), ((["convert"], {"decode": "no_build_shell", "sampling": "no_build_shell"}),
                                                    {"convert": "python"}))

    def test_a_script_beside_a_leaf_s_cpp_sources_does_not_make_it_a_python_leaf(self):
        nodes = [node("kernels", ["ops.cpp", "vec.cpp", "gen_tables.py"]), node("tool", ["tool.py"])]
        small = plan(nodes, manifest=CPP_SHELL, tokens={"ops.cpp": 6000, "vec.cpp": 5000, "gen_tables.py": 900, "tool.py": 50})
        self.assertEqual(performance_targets(small, {}).languages, {"kernels": "cpp", "tool": "python"})
        # A leaf a tenth of whose own source is Python stays the Python leaf it always was.
        even = plan(nodes, manifest=CPP_SHELL, tokens={"ops.cpp": 5000, "vec.cpp": 4000, "gen_tables.py": 1000, "tool.py": 50})
        self.assertEqual(performance_targets(even, {}).languages, {"kernels": "python", "tool": "python"})
        # By lines where the plan measured no tokens, and by files where it has no size of every file.
        self.assertEqual(performance_targets(plan(nodes, manifest=CPP_SHELL, lines={"ops.cpp": 900, "vec.cpp": 800,
                                                                                    "gen_tables.py": 100, "tool.py": 5}), {})
                         .languages["kernels"], "cpp")
        self.assertEqual(performance_targets(plan(nodes, manifest=CPP_SHELL, tokens={"ops.cpp": 6000}), {})
                         .languages["kernels"], "python")  # one file of three is Python: a third, by files
        # Without a build shell that the manifest names, a leaf that owns Python source is the Python leaf it always was.
        found = performance_targets({**small, "manifest": {}}, {})
        self.assertEqual((found, found.languages), ((["kernels", "tool"], {}), {"kernels": "python", "tool": "python"}))

    def test_a_thin_python_wrapper_over_an_extension_is_measured_through_the_wrapper_as_it_always_was(self):
        # The commonest shape of a Python package with native code: a few lines of Python over a large C file.
        # A slowdown of the wrapper's functions slows what they call, so a benchmark through it decides: the leaf
        # was a target before leaves were asked for their language, and is one now.
        nodes = [node("fast", ["fast/api.py", "fast/_speed.c"]), node("other", ["other.py"])]
        sizes = {"fast/api.py": 24, "fast/_speed.c": 3600, "other.py": 10}
        for manifest in ({}, {"build_shells": {"rust": {"crate": "x", "path": "."}}}):  # no shell, and one for another language
            found = performance_targets(plan(nodes, manifest=manifest, tokens=sizes), {})
            self.assertEqual((found, found.languages), ((["fast", "other"], {}), {"fast": "python", "other": "python"}))
        # So where the project's own package file stands at its top: such a shell is read from a tree, and the
        # plan alone does not make a Python leaf another language's.
        rust = [node("fast", ["fast/api.py", "src/lib.rs"])]
        found = performance_targets(plan(rust, tokens={"fast/api.py": 24, "src/lib.rs": 3600}, listed=["Cargo.toml"]), {})
        self.assertEqual((found, found.languages), ((["fast"], {}), {"fast": "python"}))
        # Once the manifest names a build shell for C, the host has said that the job can build the leaf's C: below
        # a tenth of Python the leaf is C's, at a tenth and above it stays Python's.
        named = performance_targets(plan(nodes, manifest=CPP_SHELL, tokens=sizes), {})
        self.assertEqual(named.languages, {"fast": "cpp", "other": "python"})
        tenth = performance_targets(plan(nodes, manifest=CPP_SHELL, tokens={**sizes, "fast/api.py": 400}), {})
        self.assertEqual(tenth.languages, {"fast": "python", "other": "python"})
        # A script beside TypeScript: Node's generators need no shell, so the leaf is Node's whatever the manifest names.
        web = [node("ui", ["ui/app.ts", "ui/gen.py"])]
        self.assertEqual(performance_targets(plan(web, tokens={"ui/app.ts": 5000, "ui/gen.py": 40}), {}),
                         ([], {"ui": "language_without_designed_benchmark"}))

    def test_a_file_of_no_token_has_a_size_and_does_not_make_its_leaf_one_that_is_counted_by_files(self):
        # A package most of whose source is Python by tokens, with the empty __init__.py every package has and
        # twenty small headers: by files it would be 2 Python files of 23.
        headers = {"pkg/h%02d.h" % number: 6 for number in range(20)}
        sizes = {"pkg/__init__.py": 0, "pkg/api.py": 348, "pkg/_speed.c": 90, **headers}
        package = [node("pkg", list(sizes))]
        for manifest in ({}, CPP_SHELL):
            found = performance_targets(plan(package, manifest=manifest, tokens=sizes), {})
            self.assertEqual((found, found.languages), ((["pkg"], {}), {"pkg": "python"}))
        # The other way round: one script of ten tokens beside C++ and an empty header, with a build shell. By
        # tokens it is 1% Python, a C++ leaf; counted by files it would be a third Python.
        kernel = {"k/gen.py": 10, "k/ops.cpp": 990, "k/empty.h": 0}
        found = performance_targets(plan([node("k", list(kernel))], manifest=CPP_SHELL, tokens=kernel), {})
        self.assertEqual((found, found.languages), ((["k"], {}), {"k": "cpp"}))
        # And by lines where the plan measured no tokens: an empty file has no line, which is a size too.
        found = performance_targets(plan([node("k", list(kernel))], manifest=CPP_SHELL, lines=kernel), {})
        self.assertEqual(found.languages, {"k": "cpp"})

    def test_a_python_leaf_is_asked_as_it_always_was_whatever_stands_beside_it(self):
        nodes = [node("core", ["pkg/core.py", "pkg/_speed.c"]), node("web", ["web/app.ts"]), node("docs", [])]
        found = performance_targets(plan(nodes, tokens={"pkg/core.py": 3000, "pkg/_speed.c": 9000, "web/app.ts": 10}), {})
        self.assertEqual((found, found.languages), ((["core"], {"web": "language_without_designed_benchmark",
                                                                "docs": "no_exclusive_source"}), {"core": "python"}))


class ReasonTests(Designing):
    def test_a_leaf_without_a_file_of_its_own_and_one_of_a_language_without_a_generator(self):
        nodes = [node("a", ["shared.py"]), node("b", ["shared.py"]), node("java", ["Main.java"]), node("ts", ["x.ts"]),
                 node("data", ["table.json"])]
        # A leaf whose own files are of no language of the table (a stub, a script of a shell, a data file, source
        # of a language the job does not know) owns no source alone, in the job's eyes: said so, and not that a
        # benchmark is not designed for "its language".
        self.assertEqual(performance_targets(plan(nodes), {}), ([], {
            "a": "no_exclusive_source", "b": "no_exclusive_source", "java": "no_exclusive_source",
            "ts": "language_without_designed_benchmark", "data": "no_exclusive_source"}))
        self.assertEqual(own_sources(plan(nodes)), {"a": [], "b": [], "java": ["Main.java"], "ts": ["x.ts"],
                                                    "data": ["table.json"]})
        stubs = [node("typed", ["shared.py", "typed.pyi", "run.sh"]), node("other", ["shared.py", "other.py"])]
        self.assertEqual(performance_targets(plan(stubs), {}), (["other"], {"typed": "no_exclusive_source"}))

    def test_the_language_is_that_of_the_files_a_leaf_owns_alone(self):
        # The leaf owns x.cpp alone and shares a large Python file with another leaf: it is a C++ leaf.
        nodes = [node("native", ["x.cpp", "big.py"]), node("other", ["big.py", "other.py"])]
        found = performance_targets(plan(nodes, manifest=CPP_SHELL, tokens={"x.cpp": 50, "big.py": 9000, "other.py": 10}), {})
        self.assertEqual(found.languages, {"native": "cpp", "other": "python"})

    def test_tokens_are_asked_before_lines(self):
        # By tokens the script is 5% of the leaf, by lines 50%: the plan's tokens decide.
        nodes = [node("kernels", ["ops.cpp", "gen.py"])]
        both = plan(nodes, manifest=CPP_SHELL, tokens={"ops.cpp": 9500, "gen.py": 500}, lines={"ops.cpp": 100, "gen.py": 100})
        self.assertEqual(performance_targets(both, {}).languages, {"kernels": "cpp"})
        self.assertEqual(performance_targets({**both, "size_measurement": None}, {}).languages, {"kernels": "python"})

    def test_an_internal_capability_gets_no_session_and_says_so_before_an_exemption(self):
        nodes = [node("api", ["api.py"]), node("engine", ["engine.py"]), node("helper", ["helper.py"])]
        manifest = {"capabilities": [{"id": "api", "surface": "external"}, {"id": "engine", "surface": "internal"},
                                     {"id": "helper", "surface": "internal"}]}
        found = performance_targets(plan(nodes, manifest=manifest), {"coverage_exemptions": [{"capability": "helper"},
                                                                                          {"capability": "api"}]})
        self.assertEqual(found, ([], {"api": "exempted", "engine": "internal_capability", "helper": "internal_capability"}))
        self.assertEqual(performance_targets(plan(nodes, manifest=manifest), {})[0], ["api"])

    def test_a_compiled_leaf_needs_a_build_shell_and_a_file_that_is_compiled_alone(self):
        nodes = [node("lib", ["lib/a.c", "lib/a.h"]), node("api", ["include/api.h", "include/detail.hpp"]),
                 node("rs", ["src/lib.rs"]), node("go", ["pkg/x.go"])]
        self.assertEqual(performance_targets(plan(nodes), {}), ([], {
            "lib": "no_build_shell", "api": "no_build_shell", "rs": "no_build_shell", "go": "no_build_shell"}))
        found = performance_targets(plan(nodes, manifest=CPP_SHELL), {})
        # Headers alone: no compiler call builds them, so no slowdown could show that a benchmark measures this leaf.
        self.assertEqual((found, found.languages), ((["lib"], {"api": "no_own_compile_unit", "rs": "no_build_shell",
                                                               "go": "no_build_shell"}), {"lib": "cpp"}))
        # Rust and Go: the manifest's shell, or the project's own package file at its top as the plan lists it.
        named = {"build_shells": {"rust": {"crate": "x", "path": "."}, "go": {"module": "example.com/x", "path": "."}}}
        self.assertEqual(performance_targets(plan(nodes, manifest=named), {}).languages, {"rs": "rust", "go": "go"})
        listed = plan(nodes, listed=["Cargo.toml", "go.mod"])
        self.assertEqual((build_shells(listed), performance_targets(listed, {}).languages),
                         ({"rust": True, "go": True}, {"rs": "rust", "go": "go"}))
        # Each file is its own language's: Cargo.toml makes no shell for Go, nor go.mod one for Rust.
        self.assertEqual((build_shells(plan(nodes, listed=["Cargo.toml"])), build_shells(plan(nodes, listed=["go.mod"]))),
                         ({"rust": True}, {"go": True}))
        # Wherever the plan lists the file: among what its measurement counted, among what it left out, in its inventory.
        left_out = {**plan(nodes), "size_measurement": {"inventory": {}, "excluded_files": {"go.mod": {"category": "other"}}}}
        own = {**plan(nodes), "inventory": {"Cargo.toml": {"lines": 12}}}
        self.assertEqual((build_shells(left_out), build_shells(own)), ({"go": True}, {"rust": True}))
        # A package file further down is not the project's own, and C has no such file at all.
        self.assertEqual(build_shells(plan(nodes, listed=["crates/a/Cargo.toml", "CMakeLists.txt", "Makefile"])), {})
        self.assertEqual(build_shells(plan(nodes, manifest={"build_shells": {"cpp": None, "python": {"x": 1}}})), {})

    def test_a_kept_leaf_above_code_an_author_writes_is_asked_as_any_other_leaf(self):
        # The trainer is kept as the original's and calls the model, which an author writes: a claim that names
        # the leaf its workload enters first can be slower in a candidate. Only a kept leaf that reaches no
        # written code has nothing to measure.
        def chain(*edges, carry=("trainer.py", "loader.py", "io.py"), imports={}):
            nodes = [{**node(name, [name + ".py"]), "depends_on": list(below)} for name, below in edges]
            return plan(nodes, manifest={"carry": list(carry)}, imports=imports)
        direct = chain(("trainer", ["model"]), ("model", []), ("loader", ["io"]), ("io", []))
        self.assertEqual(performance_targets(direct, {}), (["model", "trainer"], {"io": "kept_as_original", "loader": "kept_as_original"}))
        # Through a kept capability in between, and round a cycle of kept ones.
        far = chain(("trainer", ["loader"]), ("loader", ["io"]), ("io", ["model", "trainer"]), ("model", []))
        self.assertEqual(performance_targets(far, {})[0], ["io", "loader", "model", "trainer"])
        apart = chain(("trainer", ["loader"]), ("loader", ["io"]), ("io", ["trainer"]), ("model", []))
        self.assertEqual(performance_targets(apart, {}), (["model"], dict.fromkeys(("io", "loader", "trainer"), "kept_as_original")))
        # A dependency on a capability that only groups others is one on what it groups.
        grouped = plan([{**node("trainer", ["trainer.py"]), "depends_on": ["models"]}, node("models", []),
                        node("model", ["model.py"], "models")], manifest={"carry": ["trainer.py"]}, imports={})
        self.assertEqual(performance_targets(grouped, {})[0], ["model", "trainer"])
        self.assertEqual(performance_targets({**grouped, "capabilities": [{**grouped["capabilities"][0], "depends_on": []},
                                                                           *grouped["capabilities"][1:]]}, {})[1],
                         {"trainer": "kept_as_original"})  # without the declared dependency the table shows it apart
        # What the kept leaf reaches is left out of the job, or is kept too: nothing an author writes.
        self.assertEqual(performance_targets({**direct, "selection": {"kept": ["trainer", "loader", "io"]}}, {}),
                         ([], dict.fromkeys(("io", "loader", "trainer"), "kept_as_original")))
        # Such a leaf is what it was before: asked for its own reasons (here an exemption), a target without one.
        self.assertEqual(performance_targets(direct, {"coverage_exemptions": [{"capability": "trainer"}]})[1]["trainer"], "exempted")

    def test_a_kept_leaf_is_apart_only_where_the_plan_shows_that_it_reaches_nothing_written(self):
        from nanolize.leaf_test_design import kept_reach
        nodes = [node("entry", ["cli.py"]), node("core", ["core.py"])]
        carrying = {"carry": ["cli.py"]}
        # The manifest declares no dependency of the kept leaf (a host declares them for the author who writes a
        # capability, and nobody writes this one). The plan's import table says what its file imports.
        reaching = plan(nodes, manifest=carrying, imports={"cli.py": ["core.py"]})
        self.assertEqual(kept_reach(reaching), {"entry": {"apart": False, "reaches": ["core"], "shown": ["imports"]}})
        self.assertEqual(performance_targets(reaching, {}), (["core", "entry"], {}))
        # A table that lists no import of the kept file shows that it reaches nothing: kept as the original's.
        alone = plan(nodes, manifest=carrying, imports={})
        self.assertEqual(kept_reach(alone), {"entry": {"apart": True, "reaches": [], "shown": ["imports"]}})
        self.assertEqual(performance_targets(alone, {}), (["core"], {"entry": "kept_as_original"}))
        # A plan without a table and without an index shows nothing: the leaf is what it was, a target.
        blind = plan(nodes, manifest=carrying)
        self.assertEqual(kept_reach(blind), {"entry": {"apart": False, "reaches": [], "shown": []}})
        self.assertEqual(performance_targets(blind, {}), (["core", "entry"], {}))
        # So is a declared graph alone, however complete it reads: the declaration is no fact of the code.
        declared = plan([{**nodes[0], "depends_on": []}, {**nodes[1], "depends_on": []}], manifest=carrying)
        self.assertEqual(performance_targets(declared, {})[0], ["core", "entry"])
        # Through a kept file in between, by the table; and what a kept file imports of a capability outside the
        # selection, or of a kept one, is nothing an author writes.
        far = plan([node("entry", ["cli.py"]), node("glue", ["glue.py"]), node("core", ["core.py"])],
                   manifest={"carry": ["cli.py", "glue.py"]}, imports={"cli.py": ["glue.py"], "glue.py": ["core.py"]})
        self.assertEqual(performance_targets(far, {})[0], ["core", "entry", "glue"])
        outside = plan([node("entry", ["cli.py"]), node("glue", ["glue.py"]), node("core", ["core.py"]), node("gone", ["gone.py"])],
                       kept=["entry", "glue", "core"], manifest={"carry": ["cli.py", "glue.py"]},
                       imports={"cli.py": ["glue.py", "gone.py"]})
        self.assertEqual(performance_targets(outside, {}), (["core"], {"entry": "kept_as_original", "glue": "kept_as_original"}))
        # A dependency that the GROUP above a kept leaf declares is the leaf's own.
        grouped = plan([{**node("tools", []), "depends_on": ["core"]}, node("train", ["train.py"], "tools"),
                        node("core", ["core.py"])], manifest={"carry": ["train.py"]}, imports={})
        self.assertEqual((kept_reach(grouped)["train"]["reaches"], performance_targets(grouped, {})[0]), (["core"], ["core", "train"]))

    def test_the_structure_index_says_it_for_a_leaf_whose_files_the_table_does_not_read(self):
        from nanolize.leaf_test_design import kept_reach
        nodes = [node("backend", ["ggml/ops.cpp"]), node("models", ["src/models/a.cpp"]), node("graph", ["src/graph.cpp"]),
                 node("lone", ["extra/x.cpp"])]
        carrying = {**CPP_SHELL, "carry": ["ggml/ops.cpp", "src/models/a.cpp", "extra/x.cpp"]}
        # The index holds a reference from the written code to the kept back end, and one from the kept models to
        # the written graph: it read both kept leaves' files. Of the third it holds nothing.
        indexed = plan(nodes, manifest=carrying, imports={}, relations=[("graph", "backend"), ("models", "graph")])
        self.assertEqual(kept_reach(indexed), {
            "backend": {"apart": True, "reaches": [], "shown": ["index"]},
            "models": {"apart": False, "reaches": ["graph"], "shown": ["index"]},
            "lone": {"apart": False, "reaches": [], "shown": []}})
        found = performance_targets(indexed, {})
        # ``lone``: no declared dependency and no fact of its language, so it is asked as any leaf.
        self.assertEqual((found[0], found[1]), (["graph", "lone", "models"], {"backend": "kept_as_original"}))
        # The import table says nothing of C++ source, whatever it lists: without the index nothing is shown.
        self.assertEqual(performance_targets(plan(nodes, manifest=carrying, imports={}), {})[1], {})
        # Kept over kept over written, by the index.
        chained = plan(nodes, manifest=carrying, relations=[("backend", "models"), ("models", "graph")])
        self.assertEqual(kept_reach(chained)["backend"], {"apart": False, "reaches": ["graph"], "shown": ["index"]})
        # Odd values of the plan raise nothing and show nothing.
        odd = {**plan(nodes, manifest=carrying), "file_imports": 5, "understanding": {"relations": [5, {"source": 1}]}}
        self.assertEqual(kept_reach(odd)["backend"], {"apart": False, "reaches": [], "shown": []})

    def test_a_leaf_the_job_keeps_as_the_original_s_is_no_target_whatever_else_is_true_of_it(self):
        nodes = [node("backend", ["ggml/ops.cpp", "ggml/vec.cpp"]), node("part", ["src/a.cpp", "src/b.cpp"]),
                 node("spare", ["spare.py"]), node("held", ["held.py"])]
        carrying = {**CPP_SHELL, "carry": ["ggml/ops.cpp", "ggml/vec.cpp", "src/a.cpp", "held.py"]}
        policy = {"coverage_exemptions": [{"capability": "spare"}, {"capability": "held"}]}
        # What shows that the two kept leaves reach nothing written: the index, which holds a reference to the
        # back end, and the import table, which lists nothing for the kept Python file.
        found = performance_targets(plan(nodes, manifest=carrying, imports={}, relations=[("part", "backend")]), policy)
        # ``part``: one of its two files is kept, the other an author writes: it is measured, by what is written.
        self.assertEqual((found, found.languages), ((["part"], {"backend": "kept_as_original", "spare": "exempted",
                                                                "held": "kept_as_original"}), {"part": "cpp"}))
        self.assertEqual(own_sources(plan(nodes, manifest=carrying))["part"], ["src/b.cpp"])
        # Without the carried list the same leaves are written by authors, and are targets.
        self.assertEqual(performance_targets(plan(nodes, manifest=CPP_SHELL), {})[0], ["backend", "held", "part", "spare"])


class ClaimReasonTests(Designing):
    NODES = [node("app", []), node("core", ["core.py"], "app"), node("gone", ["gone.py"], "app"),
             node("empty", []), node("below", ["below.py"], "empty"), node("bare", [])]

    def test_a_group_of_selected_capabilities_is_not_a_capability_that_was_left_out(self):
        chosen = plan(self.NODES, kept=["app", "core", "empty", "bare"])
        claims = [claim("claim-1", "core"), claim("claim-2", "app"), claim("claim-3", "gone"), claim("claim-4", "empty"),
                  claim("claim-5", "below"), claim("claim-6", "nowhere"), claim("claim-7", "bare")]
        targets, given, unmeasured = claim_targets(chosen, {}, claims)
        self.assertEqual((targets, list(given)), (["core"], ["core"]))
        self.assertEqual(unmeasured, {
            "claim-2": "capability_groups_others",  # selected, with a selected capability below it: the work is in the edition
            "claim-3": "capability_not_selected",   # left out
            "claim-4": "capability_not_selected",   # selected, and nothing of it is: no file, no selected capability below
            "claim-5": "capability_not_selected", "claim-6": "capability_not_selected",
            "claim-7": "no_exclusive_source"})      # a selected leaf that owns no file
        self.assertEqual({performance.reason_class(reason) for reason in unmeasured.values()},
                         {"not_measured", "not_applicable", "cannot_measure"})
        self.assertEqual(performance.reason_class(unmeasured["claim-2"]), "not_measured")  # a list that names groups is not let off

    def test_the_four_claims_of_the_real_run_each_say_what_they_are(self):
        # A project shaped like the one of the real run: the selection rewrites the library's C++, keeps the
        # tensor back end as the original's, and leaves the tools and the web interface out.
        nodes = [node("decode", ["src/llama-context.cpp", "src/llama-batch.cpp"]),
                 node("cpu-kernels", ["ggml/src/ggml-cpu/ops.cpp", "ggml/src/ggml-cpu/quants.c"]),
                 node("bench-tool", ["tools/llama-bench/llama-bench.cpp"]), node("web-ui", ["ui/src/stream.ts"]),
                 node("convert", ["convert_hf_to_gguf.py"])]
        claims = [claim("llama-bench-speed", "decode"), claim("quantisation-kernel", "cpu-kernels"),
                  claim("bench-tool-startup", "bench-tool"), claim("ui-hotpath", "web-ui")]
        carrying = {"carry": ["ggml/src/ggml-cpu/ops.cpp", "ggml/src/ggml-cpu/quants.c"]}
        # The index holds the library's references to the back end and none from it: nothing of src/ is below it.
        chosen = plan(nodes, kept=["decode", "cpu-kernels", "convert"], manifest=carrying, imports={},
                      relations=[("decode", "cpu-kernels"), ("bench-tool", "decode")])
        found = claim_targets(chosen, {}, claims)
        self.assertEqual(found, ([], {}, {"llama-bench-speed": "no_build_shell", "quantisation-kernel": "kept_as_original",
                                          "bench-tool-startup": "capability_not_selected", "ui-hotpath": "capability_not_selected"}))
        self.assertEqual([performance.reason_class(reason) for reason in found[2].values()],
                         ["cannot_measure", "not_applicable", "not_applicable", "not_applicable"])
        # With a build shell the claim on the rewritten C++ leaf gets a session, of the C++ generator; the
        # Python script in the selection changes nothing of that.
        found = claim_targets({**chosen, "manifest": {**carrying, **CPP_SHELL}}, {}, claims)
        self.assertEqual((found[0], found.languages, found[2]["quantisation-kernel"]),
                         (["decode"], {"decode": "cpp"}, "kept_as_original"))


VITEST = {"name": "vitest", "argv": ["node", "node_modules/vitest/vitest.mjs", "run", "--reporter=junit",
                                     "--outputFile={junit_path}"], "capabilities": ["ts"]}
JEST_TEMPLATE = {"argv": ["node", "node_modules/jest/bin/jest.js", "{test_file}", "--ci", "--json", "--outputFile={junit_path}"]}


def job(nodes, *checks):
    """A plan as a job has it: with the manifest's checks, each retained."""
    return {**plan(nodes, manifest={"checks": list(checks)}), "checks": {"retained": [{"name": check["name"]} for check in checks]}}


class NodeTargetTests(unittest.TestCase):
    """A leaf of JavaScript or TypeScript: its benchmark files run under the test runner of its designed tests,
    so it is a target where the command that runs one of them starts vitest or Jest: the job's one command, or
    the leaf's own in a selection that holds Python source."""

    def test_a_node_leaf_is_a_target_where_the_jobs_one_command_starts_vitest_or_jest(self):
        nodes = [node("ts", ["x.ts", "x.d.ts"])]
        # A retained check starts vitest: the job designs vitest files, and a benchmark file runs beside them.
        found = performance_targets(job(nodes, VITEST), {})
        self.assertEqual((found, found.languages), ((["ts"], {}), {"ts": "node"}))
        self.assertTrue(leaf_test_design.es_measured(job(nodes, VITEST), {}, "ts"))
        # The owner's own command for vitest or for Jest, whatever the checks start.
        script = {"name": "script", "argv": ["npm", "run", "test"], "capabilities": ["ts"]}
        for template in ({"argv": ["node", "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--outputFile={junit_path}"]},
                         JEST_TEMPLATE):
            found = performance_targets(job(nodes, script), {"test_template": template})
            self.assertEqual((found, found.languages), ((["ts"], {}), {"ts": "node"}), template)
        # A claim that names the leaf is given to it.
        found = claim_targets(job(nodes, VITEST), {}, [claim("claim-1", "ts")])
        self.assertEqual((found[0], found[2], found.languages), (["ts"], {}, {"ts": "node"}))
        # Where the job's knockouts rewrite no ES module, nothing of the leaf could be slowed: it is no target.
        from nanolize import leaf_test_validity
        with patch.object(leaf_test_validity, "es_knocked", return_value=False):
            self.assertFalse(leaf_test_design.es_measured(job(nodes, VITEST), {}, "ts"))
            self.assertEqual(performance_targets(job(nodes, VITEST), {}), ([], {"ts": "no_node_test_runner"}))

    def test_a_node_leaf_is_no_target_where_no_command_of_the_job_starts_its_test_runner(self):
        nodes = [node("ts", ["x.ts"])]
        script = {"name": "script", "argv": ["npm", "run", "test"], "capabilities": ["ts"]}
        mocha = {"test_template": {"argv": ["npx", "mocha", "{test_file}", "{junit_path}"]}}
        pytest = {"test_template": {"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}}
        # No retained check starts vitest and the owner names no command; the owner's command starts another
        # test runner; the owner's command is pytest's, over a retained vitest check.
        for made, policy in ((job(nodes), {}), (job(nodes, script), {}), (job(nodes, script), mocha), (job(nodes, VITEST), pytest)):
            with self.subTest(policy=policy, checks=made["manifest"]["checks"]):
                found = performance_targets(made, policy)
                self.assertEqual((found, found.languages), (([], {"ts": "no_node_test_runner"}), {}))
                self.assertFalse(leaf_test_design.es_measured(made, policy, "ts"))
        found = claim_targets(job(nodes), {}, [claim("claim-1", "ts")])
        self.assertEqual((found[0], found[2]), ([], {"claim-1": "no_node_test_runner"}))
        # What the plan and the policy show before a job is submitted: a claim that cannot be measured here, and
        # the review's receipt says so in a sentence of its own, with what its owner can still do.
        self.assertEqual(performance.reason_class("no_node_test_runner"), "cannot_measure")
        from nanolize import performance_claims
        row, = performance_claims.ways(job(nodes), {}, performance_claims.listed([claim("claim-1", "ts")]))
        self.assertEqual((row["way"], row["reason"], row["reason_class"]), ("none", "no_node_test_runner", "cannot_measure"))
        self.assertTrue(row["said"].startswith("not measured (no_node_test_runner): its capability's source is JavaScript or "
                                               "TypeScript, whose benchmark runs under vitest or Jest, and this job's designed "
                                               "tests of it run under neither (no retained check and no test_template starts "
                                               "one of the two)"), row["said"])
        self.assertIn("declare the project's own benchmark command", row["said"])
        # Where the job has the command, the claim's way is a designed benchmark in that language.
        row, = performance_claims.ways(job(nodes, VITEST), {}, performance_claims.listed([claim("claim-1", "ts")]))
        self.assertEqual((row["way"], row["language"]), ("designed", "node"))
        self.assertIn("writes its benchmark in JavaScript or TypeScript,", row["said"])
        self.assertEqual(leaf_test_design.NO_NODE_TEST_RUNNER, "no_node_test_runner")

    def test_a_node_leaf_in_a_selection_with_python_source_is_measured_with_its_own_runners_command(self):
        # A knockout rewrites the modules of such a leaf there too, and the leaf is asked for test files of its own
        # language with a command of its own (the vitest or Jest of a retained check): its benchmark files run
        # under the same. The Python leaf beside it is asked as it always was.
        nodes = [node("ts", ["web/app.ts"]), node("py", ["pkg/core.py"])]
        pytest = {"test_template": {"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}}
        vitest = {"test_template": {"argv": ["node", "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--outputFile={junit_path}"]}}
        script = {"name": "script", "argv": ["npm", "run", "test"], "capabilities": ["ts"]}
        both = (["py", "ts"], {}), {"ts": "node", "py": "python"}
        # A retained check starts vitest, beside the owner's pytest command and without any: the leaf's own command.
        # The owner's one command starts vitest: that one.
        for made, policy in ((job(nodes, VITEST), pytest), (job(nodes, VITEST), {}), (job(nodes, VITEST), vitest),
                             (job(nodes, script), vitest)):
            with self.subTest(policy=policy, checks=made["manifest"]["checks"]):
                found = performance_targets(made, policy)
                self.assertEqual((found, found.languages), both)
                self.assertTrue(leaf_test_design.es_measured(made, policy, "ts"))
        own = execution._own_templates(job(nodes, VITEST), pytest)
        self.assertEqual(list(own), ["ts"])
        self.assertEqual(leaf_test_design.es_commands(job(nodes, VITEST), pytest), (True, own, pytest["test_template"]))
        # A claim that names the leaf is given to it, and its way is a designed benchmark in its language.
        found = claim_targets(job(nodes, VITEST), pytest, [claim("claim-1", "ts"), claim("claim-2", "py")])
        self.assertEqual((found[0], found[2], found.languages), (["ts", "py"], {}, {"ts": "node", "py": "python"}))
        from nanolize import performance_claims
        row, = performance_claims.ways(job(nodes, VITEST), pytest, performance_claims.listed([claim("claim-1", "ts")]))
        self.assertEqual((row["way"], row["language"]), ("designed", "node"))
        # Only a project that truly has neither vitest nor Jest leaves the leaf without a benchmark: no retained
        # check starts one, and the owner's command is pytest's, another runner's, or none.
        mocha = {"test_template": {"argv": ["npx", "mocha", "{test_file}", "{junit_path}"]}}
        for made, policy in ((job(nodes), {}), (job(nodes), pytest), (job(nodes, script), pytest), (job(nodes, script), mocha)):
            with self.subTest(policy=policy, checks=made["manifest"]["checks"]):
                found = performance_targets(made, policy)
                self.assertEqual((found, found.languages), ((["py"], {"ts": "no_node_test_runner"}), {"py": "python"}))
                self.assertFalse(leaf_test_design.es_measured(made, policy, "ts"))
        # It is asked leaf by leaf: a leaf that has a command of its own is a target beside one that the one
        # command would have to run and cannot.
        with patch.object(execution, "_own_templates", return_value={"ts": copy.deepcopy(vitest["test_template"])}):
            mixed = job([*nodes, node("other", ["web/other.ts"])])
            found = performance_targets(mixed, pytest)
            self.assertEqual((found, found.languages),
                             ((["py", "ts"], {"other": "no_node_test_runner"}), {"ts": "node", "py": "python"}))
        # Taken out of the selection, the Python leaf changes nothing for the leaf: the one command is its runner's.
        alone = {**job(nodes, VITEST), "selection": {"kept": ["ts"]}}
        self.assertEqual((performance_targets(alone, {})[0], execution._own_templates(alone, {})), (["ts"], {}))

    def test_the_jobs_commands_are_asked_only_where_a_node_leaf_is_met_and_once(self):
        # A plan without such a leaf is asked nothing new (the plans of every other test here have no checks).
        with patch.object(leaf_test_design, "es_commands", side_effect=AssertionError("asked")) as asked:
            found = performance_targets(plan([node("a", ["a.py"]), node("c", ["c.c"]), node("d", ["types.d.ts"]), node("e", [])]), {})
            # (A leaf whose files of the language are all declaration files owns nothing that runs: it has its
            # reason before the commands are asked, as a leaf of headers alone has.)
            self.assertEqual(found, (["a"], {"c": "no_build_shell", "d": "no_exclusive_source", "e": "no_exclusive_source"}))
            self.assertEqual(asked.call_count, 0)
        # A leaf of ES modules that is kept, internal, exempted or without a file of its own has its reason before.
        commands = (True, {}, JEST_TEMPLATE)
        with patch.object(leaf_test_design, "es_commands", return_value=commands) as asked:
            made = plan([node("one", ["a.ts"]), node("two", ["b.mjs"]), node("three", ["c.tsx"])])
            found = performance_targets(made, {"coverage_exemptions": [{"capability": "three"}]})
            self.assertEqual((found, found.languages), ((["one", "two"], {"three": "exempted"}), {"one": "node", "two": "node"}))
            self.assertEqual(asked.call_count, 1)
            asked.assert_called_with(made, {"coverage_exemptions": [{"capability": "three"}]})
        # What the commands say is what decides: no knockout of ES modules, and a leaf whose command starts neither runner.
        for commands, expected in (((False, {}, JEST_TEMPLATE), ([], {"one": "no_node_test_runner", "two": "no_node_test_runner"})),
                                   ((True, {"two": JEST_TEMPLATE}, None), (["two"], {"one": "no_node_test_runner"}))):
            with patch.object(leaf_test_design, "es_commands", return_value=commands):
                self.assertEqual(performance_targets(plan([node("one", ["a.ts"]), node("two", ["b.mjs"])]), {}), expected)


class ReasonClassTests(unittest.TestCase):
    def test_every_code_has_one_class_and_the_old_code_is_still_read(self):
        self.assertEqual(len(set(performance.NOT_MEASURED)), len(performance.NOT_MEASURED))
        self.assertFalse(set(performance.NOT_APPLICABLE) & set(performance.CANNOT_MEASURE))
        self.assertLessEqual({*performance.NOT_APPLICABLE, *performance.CANNOT_MEASURE}, set(performance.NOT_MEASURED))
        self.assertEqual({performance.reason_class(code) for code in performance.NOT_MEASURED}, set(performance.REASON_CLASSES))
        self.assertEqual([performance.reason_class(code) for code in (
            "capability_not_selected", "kept_as_original", "language_without_designed_benchmark", "no_exclusive_source",
            "no_build_shell", "no_own_compile_unit", "no_node_test_runner", "no_exclusive_python_source")],
            ["not_applicable"] * 2 + ["cannot_measure"] * 6)
        # What says that a claim should have been measured: the design's and a trial's codes, the owner's and the
        # manifest's own, a build that failed, and anything this version does not know.
        for code in ("internal_capability", "exempted", "capability_groups_others", "no_gpu_available", "designer_declined",
                     "too_slow", "slowdown_not_detected", "build_failed_on_original", "design_not_run", "something_new", None):
            self.assertEqual(performance.reason_class(code), "not_measured", code)
        # A contract frozen before leaves were asked for their language keeps its code, and it is read.
        self.assertIn("no_exclusive_python_source", performance.NOT_MEASURED)
        self.assertEqual(performance._why("no_exclusive_python_source", "no_accepted_file"), "no_exclusive_python_source")
        for code in ("kept_as_original", "no_build_shell", "capability_groups_others", "build_failed_on_original"):
            self.assertEqual(performance._why(code, "no_accepted_file"), code)


if __name__ == "__main__":
    unittest.main()
