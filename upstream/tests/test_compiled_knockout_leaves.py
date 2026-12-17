# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The one place that says which language a selected leaf is of, and which leaves the compiled toolkit
designs, knocks out and measures (leaf_test_validity.leaf_languages, compiled_leaves). Plans written by
hand; a tree is a directory with a package file, and nothing is built or run."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import compiled, languages, leaf_test_design, leaf_test_validity
from nanolize.leaf_test_validity import build_shells, compiled_leaves, leaf_languages, own_sources, source_sizes


def node(identifier, files, parent=None):
    return {"id": identifier, "label": identifier, "parent": parent, "files": list(files), "required": False}


def plan(nodes, kept=None, manifest=None, tokens=None, lines=None, listed=()):
    """A plan of ``nodes`` that selects ``kept`` (all of them unless given). ``tokens`` / ``lines``: sizes by
    file, as a plan's size measurement and its inventory keep them; ``listed``: other files the measurement
    knows (a package file at the project's top)."""
    measured = {name: {"category": "source", "tokens": size} for name, size in (tokens or {}).items()}
    measured.update({name: {"category": "configuration", "tokens": 10} for name in listed})
    return {"capabilities": nodes, "selection": {"kept": [item["id"] for item in nodes] if kept is None else list(kept)},
            "manifest": manifest or {},
            **({"size_measurement": {"inventory": measured}} if measured else {}),
            **({"inventory": {name: {"lines": size} for name, size in lines.items()}} if lines else {})}


CPP_SHELL = {"build_shells": {"cpp": {"kind": "cmake", "subdirectory": ".", "targets": ["core"]}}}


class LeafLanguagesTests(unittest.TestCase):
    def test_a_leaf_s_language_is_its_own_whatever_the_selection_holds(self):
        # The real run: C++ capabilities and one Python script. No C++ leaf is Python's for it, and the Python
        # leaf beside them stays Python's.
        nodes = [node("decode", ["src/context.cpp", "src/batch.cpp", "src/context.h"]), node("sampling", ["src/sampling.cpp"]),
                 node("convert", ["convert.py"]), node("web", ["web/app.ts"]), node("rs", ["src/lib.rs"]),
                 node("mod", ["pkg/x.go"]), node("data", ["table.json"]), node("empty", [])]
        self.assertEqual(leaf_languages(plan(nodes)), {
            "decode": "cpp", "sampling": "cpp", "convert": "python", "web": "node", "rs": "rust", "mod": "go",
            "data": None, "empty": None})

    def test_only_the_files_a_leaf_alone_owns_count(self):
        nodes = [node("a", ["shared.py", "a.cpp"]), node("b", ["shared.py"]), node("group", []),
                 node("child", ["c.go"], "group"), node("out", ["out.rs"])]
        chosen = plan(nodes, kept=["a", "b", "group", "child"])
        # ``a`` shares its Python file, so its own source is C++; ``b`` owns nothing alone; a group and a leaf
        # that is not selected are no leaves of the plan.
        self.assertEqual(leaf_languages(chosen), {"a": "cpp", "b": None, "child": "go"})
        self.assertEqual(own_sources(chosen), {"a": ["a.cpp"], "b": [], "child": ["c.go"]})
        # A file the job keeps as the original's is none of a leaf an author writes other files of.
        carrying = plan([node("part", ["gen.py", "src/b.cpp"])], manifest={"carry": ["gen.py"]})  # no Python is its own
        self.assertEqual((own_sources(carrying), leaf_languages(carrying)), ({"part": ["src/b.cpp"]}, {"part": "cpp"}))

    def test_sizes_are_the_plan_s_tokens_else_its_lines_else_the_number_of_files(self):
        nodes = [node("kernels", ["k/a.cpp", "k/gen.py", "k/tool.py"])]
        named = {"manifest": CPP_SHELL}  # (the manifest names the shell: the sizes decide between the two languages)
        # By files two of three are Python's; by tokens, and by lines, less than a tenth is.
        self.assertEqual(leaf_languages(plan(nodes, **named)), {"kernels": "python"})
        tokens = {"k/a.cpp": 9500, "k/gen.py": 300, "k/tool.py": 200}
        self.assertEqual(leaf_languages(plan(nodes, tokens=tokens, **named)), {"kernels": "cpp"})
        self.assertEqual(leaf_languages(plan(nodes, lines=tokens, **named)), {"kernels": "cpp"})
        # Tokens come first where both are there, and a measurement that lacks a file is not used for the leaf.
        self.assertEqual(leaf_languages(plan(nodes, tokens=tokens, lines={**tokens, "k/a.cpp": 100}, **named)), {"kernels": "cpp"})
        self.assertEqual(leaf_languages(plan(nodes, tokens={"k/a.cpp": 9500}, lines={**tokens, "k/a.cpp": 100}, **named)),
                         {"kernels": "python"})
        self.assertEqual(source_sizes(plan(nodes, tokens=tokens), nodes[0]["files"]), tokens)
        self.assertIsNone(source_sizes(plan(nodes, tokens={"k/a.cpp": 9500}), nodes[0]["files"]))
        self.assertIsNone(source_sizes(plan(nodes, tokens=tokens), []))

    def test_the_benchmark_targets_ask_this_one_place(self):
        nodes = [node("a", ["a.py"]), node("b", ["b.py"])]
        self.assertIs(leaf_test_design.leaf_languages, leaf_languages)
        self.assertIs(leaf_test_design.own_sources, own_sources)
        self.assertIs(leaf_test_design.build_shells, build_shells)
        with patch.object(leaf_test_design, "leaf_languages", return_value={"a": "python", "b": "node"}):
            found = leaf_test_design.performance_targets(plan(nodes), {})
        # (The leaf that is said to be Node's owns no ES module: what the Node generator's rule says of such a leaf.)
        self.assertEqual((found, found.languages), ((["a"], {"b": "no_exclusive_source"}), {"a": "python"}))


class PythonSourceTests(unittest.TestCase):
    """A leaf that owns Python source is Python's as it always was, unless its Python is a script beside code of
    another language that the job can use for it without reading a tree: a compiled language whose build shell
    the manifest names, or Node."""

    @staticmethod
    def extension(share, unit="tokens", shell=False, extra=(), init=None):
        """A leaf of one Python module and one C file, ``share`` of 1000 units Python's, beside a Python leaf."""
        files = ["fast/api.py", "fast/_speed.c", *extra, *(["fast/__init__.py"] if init is not None else [])]
        sizes = {"fast/api.py": share, "fast/_speed.c": 1000 - share, "tool.py": 100, **{name: 5 for name in extra},
                 **({"fast/__init__.py": init} if init is not None else {})}
        return plan([node("fast", files), node("tool", ["tool.py"])], manifest=CPP_SHELL if shell else {}, **{unit: sizes})

    def test_a_thin_python_wrapper_over_an_extension_is_python_s_until_the_manifest_names_the_shell(self):
        for share in (5, 50, 99):  # less than a tenth of the leaf is Python
            for unit in ("tokens", "lines"):
                with self.subTest(share=share, unit=unit):
                    self.assertEqual(leaf_languages(self.extension(share, unit)), {"fast": "python", "tool": "python"})
                    self.assertEqual(leaf_languages(self.extension(share, unit, shell=True)), {"fast": "cpp", "tool": "python"})
        for share in (100, 101, 300, 900):  # a tenth and more: Python's, whatever the manifest names
            for shell in (False, True):
                self.assertEqual(leaf_languages(self.extension(share, shell=shell))["fast"], "python", (share, shell))
        # By the number of files where the plan measured nothing: one of twelve.
        many = [node("fast", ["fast/api.py", *("fast/k%d.c" % number for number in range(11))])]
        self.assertEqual((leaf_languages(plan(many)), leaf_languages(plan(many, manifest=CPP_SHELL))),
                         ({"fast": "python"}, {"fast": "cpp"}))
        # What main measured through the wrapper is still a target, with the Python generator.
        found = leaf_test_design.performance_targets(self.extension(5), {})
        self.assertEqual((found, found.languages), ((["fast", "tool"], {}), {"fast": "python", "tool": "python"}))
        self.assertEqual(compiled_leaves(self.extension(5)), {})
        self.assertEqual(sorted(compiled_leaves(self.extension(5, shell=True))), ["fast"])

    def test_a_shell_that_is_only_read_from_the_tree_does_not_make_a_python_leaf_another_language_s(self):
        # A Python package with a Rust extension: Cargo.toml at the top, no new field anywhere.
        nodes = [node("rs-core", ["src/lib.rs", "src/parse.rs"]), node("py-api", ["python/pkg/__init__.py", "python/pkg/api.py"]),
                 node("mixed", ["python/pkg/fast.py", "src/fast.rs"])]
        tokens = {"src/lib.rs": 4000, "src/parse.rs": 3000, "python/pkg/__init__.py": 20, "python/pkg/api.py": 500,
                  "python/pkg/fast.py": 30, "src/fast.rs": 2000}
        listed = plan(nodes, tokens=tokens, listed=["Cargo.toml", "pyproject.toml"])
        self.assertEqual(build_shells(listed), {"rust": True})
        self.assertEqual(leaf_languages(listed), {"rs-core": "rust", "py-api": "python", "mixed": "python"})
        self.assertEqual(compiled_leaves(listed), {"rs-core": ("rust", None)})
        crate = {"crate": "fast", "path": "."}
        named = plan(nodes, tokens=tokens, manifest={"build_shells": {"rust": crate}})
        self.assertEqual(leaf_languages(named), {"rs-core": "rust", "py-api": "python", "mixed": "rust"})
        self.assertEqual(compiled_leaves(named), {"rs-core": ("rust", crate), "mixed": ("rust", crate)})
        # An entry that names no shell is none, and one for another language does not count for this one.
        for other in ({"build_shells": {"rust": None}}, {"build_shells": {"rust": {}}},
                      {"build_shells": {"cpp": CPP_SHELL["build_shells"]["cpp"]}}, {"build_shells": ["rust"]}):
            self.assertEqual(leaf_languages(plan(nodes, tokens=tokens, manifest=other))["mixed"], "python", other)

    def test_a_node_leaf_with_a_script_is_node_s_without_any_shell(self):
        nodes = [node("ui", ["ui/app.ts", "ui/gen.py"])]
        for manifest in ({}, CPP_SHELL):
            self.assertEqual(leaf_languages(plan(nodes, tokens={"ui/app.ts": 950, "ui/gen.py": 50}, manifest=manifest)), {"ui": "node"})
            self.assertEqual(leaf_languages(plan(nodes, tokens={"ui/app.ts": 500, "ui/gen.py": 500}, manifest=manifest)), {"ui": "python"})

    def test_a_file_without_a_token_has_the_size_zero_and_the_leaf_is_still_measured(self):
        # An empty __init__.py beside a module, an extension and twenty small headers: by tokens more than half of
        # the leaf is Python; counted by files (2 of 23) it would be a script beside C.
        headers = ["fast/h%d.h" % number for number in range(20)]
        for unit in ("tokens", "lines"):
            for shell in (False, True):
                with self.subTest(unit=unit, shell=shell):
                    made = self.extension(600, unit, shell=shell, extra=headers, init=0)
                    self.assertEqual(leaf_languages(made)["fast"], "python")
                    self.assertEqual(source_sizes(made, ["fast/__init__.py", "fast/api.py"]), {"fast/__init__.py": 0, "fast/api.py": 600})
        # The other way: a script beside C++ and an empty header is a hundredth of the leaf by tokens, a third by files.
        nodes = [node("kern", ["k/gen.py", "k/ops.cpp", "k/empty.h"]), node("tool", ["tool.py"])]
        tokens = {"k/gen.py": 10, "k/ops.cpp": 990, "k/empty.h": 0, "tool.py": 5}
        self.assertEqual(leaf_languages(plan(nodes, tokens=tokens, manifest=CPP_SHELL)), {"kern": "cpp", "tool": "python"})
        self.assertEqual(leaf_languages(plan(nodes, tokens=tokens)), {"kern": "python", "tool": "python"})
        # A size that is no number, or below zero, is still none: the next measurement is asked.
        self.assertIsNone(source_sizes(plan(nodes, tokens={**tokens, "k/empty.h": -1}), nodes[0]["files"]))


class CompiledLeavesTests(unittest.TestCase):
    NODES = [node("lib", ["lib/a.c", "lib/a.h"]), node("rs", ["src/lib.rs"]), node("mod", ["pkg/x.go"]),
             node("tool", ["tool.py"]), node("web", ["web/app.ts"]), node("data", ["table.json"])]
    GO = {"module": "example.com/x", "path": "."}

    def tree(self, files):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, text in files.items():
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            (base / name).write_text(text, encoding="utf-8")
        return base

    def test_before_there_is_a_tree_names_alone_say_which_leaves_are_compiled(self):
        # C/C++ only where the manifest names a shell; Rust and Go also by the package file at the project's top.
        self.assertEqual(compiled_leaves(plan(self.NODES)), {})
        cmake = {"kind": "cmake", "subdirectory": ".", "targets": ["core"]}
        self.assertEqual(compiled_leaves(plan(self.NODES, manifest={"build_shells": {"cpp": cmake}})), {"lib": ("cpp", cmake)})
        self.assertEqual(compiled_leaves(plan(self.NODES, listed=["Cargo.toml", "go.mod"])),
                         {"rs": ("rust", None), "mod": ("go", None)})
        self.assertEqual(compiled_leaves(plan(self.NODES, manifest={"build_shells": {"go": self.GO}}, listed=["go.mod"])),
                         {"mod": ("go", self.GO)})
        self.assertEqual(compiled_leaves(plan(self.NODES, listed=["sub/go.mod", "CMakeLists.txt"])), {})

    def test_a_python_or_node_leaf_is_never_compiled_and_a_selection_without_compiled_leaves_has_none(self):
        every = {"build_shells": {"cpp": {"kind": "sources", "sources": ["lib/*.c"]}, "go": self.GO}}
        found = compiled_leaves(plan(self.NODES, manifest=every, listed=["Cargo.toml"]))
        self.assertEqual(sorted(found), ["lib", "mod", "rs"])
        only = [node("tool", ["tool.py"]), node("web", ["web/app.ts"])]
        self.assertEqual(compiled_leaves(plan(only, manifest=every, listed=["Cargo.toml", "go.mod"])), {})
        # The leaf's language decides, not the files' presence: a Python leaf with an extension beside it is Python's.
        mixed = [node("core", ["pkg/core.py", "pkg/_speed.c"])]
        self.assertEqual(compiled_leaves(plan(mixed, manifest=every, tokens={"pkg/core.py": 500, "pkg/_speed.c": 500})), {})

    def test_the_generator_of_test_files_decides_not_that_the_language_has_a_toolkit(self):
        real = languages.generator
        listed = plan(self.NODES, listed=["Cargo.toml", "go.mod"])
        for kind, expected in (("test", {"rs": ("rust", None)}), ("benchmark", {"rs": ("rust", None), "mod": ("go", None)})):
            with patch.object(languages, "generator",
                              lambda language, asked, kind=kind: None if (language, asked) == ("go", kind) else real(language, asked)):
                self.assertEqual(compiled_leaves(listed), expected, kind)

    def test_in_a_tree_the_shell_is_the_manifest_s_normalized_or_the_one_the_toolkit_reads(self):
        nodes = [node("mod", ["pkg/x.go"]), node("tool", ["tool.py"])]
        root = self.tree({"go.mod": "module example.com/toy\n\ngo 1.21\n", "pkg/x.go": "package pkg\n"})
        self.assertEqual(compiled_leaves(plan(nodes), root), {"mod": ("go", {"module": "example.com/toy", "path": "."})})
        # The manifest's comes first, as its toolkit normalizes it (Go's shell: the path "." where none is given).
        named = plan(nodes, manifest={"build_shells": {"go": {"module": "example.com/named"}}})
        self.assertEqual(compiled_leaves(named, root), {"mod": ("go", {"module": "example.com/named", "path": "."})})
        # A tree that shows no shell has no compiled leaf, though the plan listed the package file by its name.
        bare = self.tree({"pkg/x.go": "package pkg\n"})
        self.assertEqual(compiled_leaves(plan(nodes, listed=["go.mod"]), bare), {})
        self.assertEqual(compiled_leaves(plan(nodes, listed=["go.mod"])), {"mod": ("go", None)})

    def test_a_shell_the_toolkit_refuses_and_a_toolkit_that_is_not_there_give_no_compiled_leaf(self):
        nodes = [node("mod", ["pkg/x.go"]), node("lib", ["lib/a.c"])]
        root = self.tree({"go.mod": "module example.com/toy\n"})
        wrong = plan(nodes, manifest={"build_shells": {"go": {"module": "example.com/toy", "path": "/abs"}}})
        self.assertEqual(compiled_leaves(wrong, root), {})
        asked = []

        def refusing(manifest, language, tree):
            asked.append((language, tree))
            if language == "cpp":
                raise ValueError("the toolkit of cpp is not part of this installation")
            if language == "rust":
                raise OSError("Cargo.toml cannot be read")
            return {"module": "example.com/toy", "path": "."}

        with patch.object(compiled, "shell_of", refusing):
            found = compiled_leaves(plan([*nodes, node("more", ["more/y.go"]), node("crate", ["src/lib.rs"])]), root)
        self.assertEqual(found, {name: ("go", {"module": "example.com/toy", "path": "."}) for name in ("mod", "more")})
        # Each language is asked once, with the tree, whatever the number of its leaves.
        self.assertEqual(sorted(asked), [("cpp", root), ("go", root), ("rust", root)])


if __name__ == "__main__":
    unittest.main()
