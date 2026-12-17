# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The table of languages with generators (languages.py): what a file and a leaf are, and which generator is asked."""
import copy
import json
import unittest
from pathlib import Path

from nanolize import languages


class LanguagesTests(unittest.TestCase):
    def test_a_file_is_of_the_language_whose_suffix_it_has_and_a_header_is_no_unit(self):
        self.assertEqual([languages.of_path(name) for name in (
            "pkg/a.py", "src/x.cpp", "src/x.H", "lib/y.c", "a/b.rs", "cmd/main.go", "ui/app.tsx", "types.d.ts",
            "README.md", "Makefile", "data.json")],
            ["python", "cpp", "cpp", "cpp", "rust", "go", "node", "node", None, None, None])
        cpp = languages.get("cpp")
        self.assertTrue(cpp.unit("src/x.cpp") and cpp.owns("include/x.h") and not cpp.unit("include/x.h"))
        self.assertFalse(languages.get("node").unit("types.d.ts"))
        # CUDA sources are C++ in a device compiler's dialect: a .cu file is a source file of the entry and a
        # .cuh file a header of it, in any letter case, and no other name that only holds the letters is.
        self.assertEqual([languages.of_path(name) for name in ("ops/roi.cu", "ops/nms.cuh", "ops/ROI.CU", "ops/Nms.CuH",
                                                                "ops/roi.cuda", "ops/cu", "ops/roi.cu.txt")],
                         ["cpp", "cpp", "cpp", "cpp", None, None, None])
        self.assertEqual([(cpp.owns(name), cpp.unit(name)) for name in ("ops/roi.cu", "ops/nms.cuh")],
                         [(True, True), (True, False)])
        self.assertEqual((cpp.suffixes[-1], cpp.headers[-1]), (".cu", ".cuh"))
        self.assertEqual(languages.designed("tests/nanolize_contracts/leaf/test_roi.cu"), (None, None))  # no designed file

    def test_a_leaf_is_asked_of_the_generator_of_its_own_language_whatever_else_the_selection_holds(self):
        self.assertEqual(languages.leaf_language(["src/a.cpp", "src/a.h", "src/b.cpp"]), "cpp")
        self.assertEqual(languages.leaf_language(["pkg/a.py", "pkg/b.py", "pkg/_speed.c"]), "python")
        self.assertIsNone(languages.leaf_language(["docs/a.md", "CMakeLists.txt"]))
        # A generator script beside a C++ back end does not make the leaf Python's: by size it is far below the floor.
        files = ["ggml/src/ggml-cuda/template-instances/generate_cu_files.py", "ggml/src/ggml-cuda/ggml-cuda.cu.cpp",
                 "ggml/src/ggml-cuda/common.cpp"]
        sizes = {files[0]: 900, files[1]: 40_000, files[2]: 30_000}
        self.assertEqual(languages.leaf_language(files, sizes), "cpp")
        # So with a back end of CUDA files: before those were read as C++, the script was all of the leaf's
        # source that the table knew beside a few headers, and the leaf was Python's (one project's back end of
        # 211 .cu files, 98 .cuh files, 3 headers and one script: its review asked for a pytest command).
        cuda = ["k/generate.py", *("k/op%d.cu" % number for number in range(211)), *("k/op%d.cuh" % number for number in range(98)),
                "k/a.h", "k/b.h", "k/c.h"]
        self.assertEqual((languages.leaf_language(cuda), round(languages.shares(cuda)["python"], 4)), ("cpp", round(1 / 313, 4)))
        self.assertEqual(languages.leaf_language(["k/generate.py", "k/a.h", "k/b.h", "k/c.h"]), "python")  # what the table read before
        # A thin wrapper over a large extension stays Python's from a tenth on, as it was.
        self.assertEqual(languages.leaf_language(["pkg/fast.py", "pkg/_fast.c"], {"pkg/fast.py": 1200, "pkg/_fast.c": 9000}), "python")
        self.assertEqual(languages.leaf_language(["pkg/fast.py", "pkg/_fast.c"], {"pkg/fast.py": 500, "pkg/_fast.c": 9000}), "cpp")
        self.assertEqual(languages.leaf_language(["a.go", "b.rs"]), "go")  # the same part each: the first by name

    def test_each_language_names_its_generators_its_files_and_its_units(self):
        self.assertEqual({name: dict(entry.generators) for name, entry in languages.LANGUAGES.items()}, {
            "python": {"test": "native", "scenario": "native", "benchmark": "native"},
            "node": {"test": "native", "scenario": None, "benchmark": "node"},
            "cpp": {"test": "compiled", "scenario": "compiled", "benchmark": "compiled"},
            "rust": {"test": "compiled", "scenario": "compiled", "benchmark": "compiled"},
            "go": {"test": "compiled", "scenario": "compiled", "benchmark": "compiled"}})
        self.assertEqual(languages.generator("cpp", "benchmark"), "compiled")
        # The languages whose designed test files the compiled toolkit builds, in the table's order: what a row
        # of the catalog's table of reason codes names where it names an ecosystem.
        self.assertEqual(languages.compiled(), ("cpp", "rust", "go"))
        self.assertIsNone(languages.generator("java", "test"))
        self.assertIsNone(languages.generator(None, "test"))
        self.assertEqual([(entry.slow_unit, entry.knock_unit) for entry in languages.LANGUAGES.values()],
                         [("function", "function"), ("function", "function"), ("file", "file"), ("file", "file"), ("file", "file")])
        self.assertEqual(languages.get("go").designed_name("test", "parse"), "parse_test.go")
        self.assertEqual(languages.get("cpp").designed_name("benchmark", "samplers"), "bench_samplers.cpp")
        self.assertIsNone(languages.get("node").designed_name("scenario", "x"))
        self.assertEqual([languages.designed(name) for name in (
            "tests/nanolize_contracts/leaf/test_samplers.cpp", "t/bench_format.rs", "t/scenario_parse.go", "t/parse_test.go",
            "t/bench_parse.go", "t/test_api.py", "t/helper.cpp", "t/README.md")],
            [("cpp", "test"), ("rust", "benchmark"), ("go", "scenario"), ("go", "test"), ("go", "benchmark"),
             ("python", "test"), (None, None), (None, None)])
        # A kind may have a second name that is read as it and is not the one written by default: the benchmark
        # file of a Node project whose designed tests run under Jest is plain JavaScript.
        node = languages.get("node")
        self.assertEqual((dict(node.other_files), node.designed_name("benchmark", "parse")),
                         ({"benchmark": ("bench_{stem}.timed.js",)}, "bench_parse.timed.ts"))
        self.assertEqual([languages.designed(name) for name in (
            "t/bench_parse.timed.ts", "t/bench_parse.timed.js", "t/parse.test.ts", "t/bench_parse.timed.mjs", "t/bench_parse.js",
            "t/bench_parse.timed.test.js", "t/Bench_parse.timed.js")],
            [("node", "benchmark"), ("node", "benchmark"), ("node", "test"), (None, None), (None, None), (None, None), (None, None)])
        # A name that ``vitest bench`` collects by itself (``*.bench.*``) is none of a designed file: with such a
        # file in the tree, the project's own ``vitest bench`` ended with an error.
        self.assertEqual([languages.designed(name) for name in ("t/bench_parse.bench.ts", "t/bench_parse.bench.js")], [(None, None)] * 2)
        self.assertEqual([dict(entry.other_files) for name, entry in languages.LANGUAGES.items() if name != "node"], [{}] * 4)

    def test_a_table_that_is_no_table_is_refused_with_what_is_wrong(self):
        table = json.loads(Path(languages.__file__).with_name("languages.json").read_text(encoding="utf-8"))
        for change, words in (
                (lambda t: t["languages"]["cpp"].pop("toolkit"), "exactly the fields"),
                (lambda t: t["languages"]["rust"]["suffixes"].append(".go"), "belongs to"),
                (lambda t: t["languages"]["go"]["generators"].update(test="magic"), "is none of"),
                (lambda t: t["languages"]["cpp"].update(toolkit=None), "names no toolkit"),
                (lambda t: t["languages"]["go"].update(slow_unit="line"), "is none of"),
                (lambda t: t["languages"]["node"]["files"].update(benchmark=None), "no name for them"),
                (lambda t: t["languages"]["node"]["other_files"].update(scenario=["scenario_{stem}.js"]), "has no name for them"),
                (lambda t: t["languages"]["node"].update(other_files={"bench": ["bench_{stem}.timed.js"]}), "must name kinds"),
                (lambda t: t["languages"]["node"].update(other_files={"benchmark": ["bench.timed.js"]}), "one {stem}"),
                (lambda t: t["languages"]["node"].update(other_files={"benchmark": ["bench_{stem}.timed.py"]}), "of the language"),
                (lambda t: t["languages"]["node"].update(other_files={"benchmark": ["bench_{stem}.timed.ts"]}), "other than the kind's own"),
                (lambda t: t["languages"]["go"].update(other_files={"test": "{stem}_test.go"}), "must be distinct file names")):
            broken = copy.deepcopy(table)
            change(broken)
            with self.assertRaisesRegex(ValueError, words):
                languages._load(broken)


if __name__ == "__main__":
    unittest.main()
