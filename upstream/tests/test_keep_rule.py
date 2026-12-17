# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The rule that finds device kernel code (keep_rule: the entry option carry=auto), on small trees built here.

Nothing of a tree is imported or run: the rule reads files and parses Python.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import code_size, keep_rule

KERNEL = "__global__ void kernel_%d(float *x) { x[0] = %d.0f; }\n"
HOST = "int host_%d(int x) { return x + %d; }\n"


def lines(pattern, count):
    return "".join(pattern % (number, number) for number in range(count))


class KeepRuleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-keep-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.encoder = code_size._tokenizer()

    def survey(self, files, inputs=(), confirmed=()):
        """keep_rule.survey of a tree of ``files`` ({path: text}), with their tokens as the measurement counts them."""
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        tokens = {name: len(self.encoder.encode_ordinary(text)) for name, text in files.items()}
        return keep_rule.survey(self.root, tokens, inputs, confirmed), tokens

    def kinds(self, found):
        return sorted((item["kind"], item["by_rule"], item["files"], tuple(item["paths"])) for item in found["candidates"])

    def test_an_extension_is_kept_whole_when_a_quarter_of_it_is_device_source(self):
        # The owner's rule: a compiled extension (every file a compiler reads at or below a declared input)
        # whose device source is at least a quarter of it is kept as a whole, the C++ around the kernels too.
        files = {"pkg/ops/roi.cu": lines(KERNEL, 30), "pkg/ops/bind.cpp": lines(HOST, 30),
                 "pkg/ops/defs.h": lines(HOST, 5), "pkg/ops/setup.py": "from setuptools import setup\n",
                 "setup.py": "from setuptools import setup\n", "pkg/core.py": "def run(value):\n    return value\n"}
        found, tokens = self.survey(files, ["setup.py", "pkg/ops/setup.py", "pkg/ops"])
        self.assertEqual({name: entry["by"] for name, entry in found["kept"].items()}, {
            "pkg/ops/roi.cu": "extension", "pkg/ops/bind.cpp": "extension", "pkg/ops/defs.h": "extension",
            # A build file that is itself a declared input goes with the extension; the repository's own
            # top-level one, which also packages what is rewritten, does not.
            "pkg/ops/setup.py": "build_file"})
        self.assertEqual(found["kept"]["pkg/ops/roi.cu"]["tokens"], tokens["pkg/ops/roi.cu"])
        self.assertIn("a compiled extension at the declared inputs setup.py, pkg/ops/setup.py, pkg/ops whose device source is",
                      found["kept"]["pkg/ops/roi.cu"]["evidence"])
        # What carry=auto keeps is listed as such, with all its files, the build file among them (before, the
        # list named 39 files of a tree of which the rule kept 40): the directory is the text to type.
        self.assertEqual(self.kinds(found), [("device_kernel", True, 4, ("pkg/ops",))])
        self.assertEqual(found["notes"], [])

    def test_below_a_quarter_only_the_device_files_are_kept_and_the_rest_is_a_candidate(self):
        # One tree of the survey was a compiler project of 2.5 million tokens of C++ with one device template:
        # "at least one device file" would have kept it whole.
        files = {"src/engine.cpp": lines(HOST, 200), "src/template.cuh": lines(KERNEL, 10), "src/README.md": "notes\n"}
        found, _ = self.survey(files, ["src"])
        self.assertEqual({name: entry["by"] for name, entry in found["kept"].items()}, {"src/template.cuh": "device_source"})
        self.assertEqual(self.kinds(found), [("compiled", False, 1, ("src/engine.cpp",)),
                                             ("device_kernel", True, 1, ("src/template.cuh",))])
        # The line itself is the owner's: a quarter is kept whole, less is not. Held to the number, on both sides
        # of it (24.7% and 25.2%): a line moved to a fifth or to 30% fails here.
        for count, whole in ((41, False), (42, True)):
            with self.subTest(kernels=count):
                found, tokens = self.survey({"src/engine.cpp": lines(HOST, 200), "src/template.cuh": lines(KERNEL, count)}, ["src"])
                share = tokens["src/template.cuh"] / (tokens["src/template.cuh"] + tokens["src/engine.cpp"])
                self.assertLess(abs(share - 0.25), 0.005, share)
                self.assertEqual((share >= 0.25, "src/engine.cpp" in found["kept"]), (whole, whole), share)

    def test_compiled_code_without_device_source_or_under_no_declared_input_is_a_candidate(self):
        # Processor code runs and is tested on any machine: one of our runs rewrote a C extension with no repair.
        # And without a recipe's inputs no extension is known, so device source is a candidate too.
        files = {"native/fast.c": lines(HOST, 20), "native/slow.pyx": "def run():\n    return 1\n",
                 "loose/kernel.cu": lines(KERNEL, 20), "loose/glue.cpp": lines(HOST, 20)}
        found, _ = self.survey(files, ["native"])
        self.assertEqual(found["kept"], {})
        self.assertEqual(self.kinds(found), [("compiled", False, 1, ("loose/glue.cpp",)), ("compiled", False, 2, ("native",)),
                                             ("device_kernel", False, 1, ("loose/kernel.cu",))])
        hints = {item["paths"][0]: item["hint"] for item in found["candidates"]}
        self.assertIn("under no declared input of a recipe", hints["loose/kernel.cu"])
        self.assertIn("without device source", hints["native"])

    def test_in_a_project_without_python_source_the_code_a_compiler_reads_is_no_candidate(self):
        # The compiled code that is listed for an owner to keep is the extension code of a Python project.
        # In a Go module, a Rust crate or a C library the same suffixes are the project's own source, which
        # a job rewrites: listing every file of it as "compiled code" to keep said to keep the whole project.
        files = {"uuid.go": lines(HOST, 20), "node.go": lines(HOST, 20), "native/fast.c": lines(HOST, 20),
                 "loose/kernel.cu": lines(KERNEL, 20)}
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        tokens = {name: len(self.encoder.encode_ordinary(text)) for name, text in files.items()}
        own = keep_rule.survey(self.root, tokens, ["native"], python=False)
        self.assertEqual([kind for kind, *_ in self.kinds(own)], ["device_kernel"])  # device source as it was
        # The same tree as the extensions of a Python project: every compiled file is listed, as before.
        beside = keep_rule.survey(self.root, tokens, ["native"])
        self.assertEqual([kind for kind, *_ in self.kinds(beside)], ["compiled", "compiled", "device_kernel"])
        self.assertEqual({name for item in beside["candidates"] if item["kind"] == "compiled" for name in item["members"]},
                         {"uuid.go", "node.go", "native/fast.c"})

    def kernel_file(self, kernels, plain, library="tilelang", decorator="prim_func"):
        """A Python file with ``kernels`` decorated kernel functions and ``plain`` ordinary ones."""
        return ("import %s\n\n\n" % library
                + "".join("@%s.%s\ndef kernel_%d(a, b):\n    for i in range(%d):\n        a[i] = b[i] * %d\n    return a\n\n\n"
                          % (library, decorator, number, number + 2, number) for number in range(kernels))
                + "".join("def plain_%d(a, b):\n    for i in range(%d):\n        a[i] = b[i] * %d\n    return a\n\n\n"
                          % (number, number + 2, number) for number in range(plain)))

    def test_a_python_file_is_kept_when_half_of_it_is_kernel_code_for_a_device(self):
        # The owner's line is half of the file's tokens, held to the number on both sides (52.1% and 49.5%).
        files = {"ops/cuda/attention.py": self.kernel_file(10, 11), "ops/cuda/sampler.py": self.kernel_file(9, 11),
                 "ops/cuda/__init__.py": "", "ops/host.py": self.kernel_file(0, 5)}
        found, tokens = self.survey(files)
        shares = {name: keep_rule.kernel_code(keep_rule._Python(text), {}, self.encoder, keep_rule.TABLES["kernel_compilers"])
                  for name, text in files.items() if name.endswith(("attention.py", "sampler.py"))}
        self.assertTrue(0.47 < shares["ops/cuda/sampler.py"]["device_share"] < 0.5
                        <= shares["ops/cuda/attention.py"]["device_share"] < 0.53, shares)
        self.assertEqual({name: entry["by"] for name, entry in found["kept"].items()}, {"ops/cuda/attention.py": "python_kernel"})
        self.assertIn("kernel code for a device: @tilelang.prim_func x10", found["kept"]["ops/cuda/attention.py"]["evidence"])
        # The empty __init__.py of a directory whose other source files are all kept goes with them, so that the
        # directory can be one kept capability; while one file of the directory is not kept, it does not.
        self.assertNotIn("ops/cuda/__init__.py", found["kept"])
        found, _ = self.survey({**files, "ops/cuda/sampler.py": self.kernel_file(11, 2)})
        self.assertEqual({name: entry["by"] for name, entry in found["kept"].items()}, {
            "ops/cuda/attention.py": "python_kernel", "ops/cuda/sampler.py": "python_kernel", "ops/cuda/__init__.py": "package_init"})
        self.assertEqual(self.kinds(found), [("device_kernel", True, 3, ("ops/cuda",))])
        # The __init__.py that goes with them is a small one, under 50 tokens of its own (27 here), not only an
        # empty one; one that holds more is code to write. And a file of less than 50 kernel tokens is no
        # kernel file whatever its share (38 tokens, 88% of the file).
        small = "from .attention import run_attention\nfrom .sampler import run_sampler\n__all__ = ['run_attention', 'run_sampler']\n"
        large = "".join("from .m%d import name_%d as public_name_%d\n" % (n, n, n) for n in range(6))
        self.assertEqual((keep_rule.DEVICE_SHARE, keep_rule.KERNEL_SHARE, keep_rule.MIN_KERNEL_TOKENS), (0.25, 0.5, 50))
        for text, taken in ((small, True), (large, False)):
            with self.subTest(init=len(self.encoder.encode_ordinary(text))):
                found, tokens = self.survey({**files, "ops/cuda/sampler.py": self.kernel_file(11, 2), "ops/cuda/__init__.py": text})
                self.assertEqual((tokens["ops/cuda/__init__.py"] < 50, "ops/cuda/__init__.py" in found["kept"]), (taken, taken))
        found, tokens = self.survey({"tiny/one.py": self.kernel_file(1, 0)})
        self.assertEqual((found["kept"], self.kinds(found)), ({}, []))

    def test_one_recipe_is_one_extension_whatever_it_names(self):
        # Review finding 5. Before, each declared path was an extension of its own: a recipe that names its
        # sources one by one, or several directories, was cut into extensions of one file or one directory, so
        # the quarter line and "as a whole" never applied and the C++ beside a kernel was left to rewrite.
        ops = {"setup.py": "from setuptools import setup\n", "pkg/ops/roi.cu": lines(KERNEL, 30),
               "pkg/ops/nms.cuh": lines(KERNEL, 10), "pkg/ops/bind.cpp": lines(HOST, 30), "pkg/core.py": "def run():\n    return 1\n"}
        found, _ = self.survey(ops, ["setup.py", "pkg/ops/roi.cu", "pkg/ops/nms.cuh", "pkg/ops/bind.cpp"])
        self.assertEqual({name: entry["by"] for name, entry in found["kept"].items()},
                         {"pkg/ops/roi.cu": "extension", "pkg/ops/nms.cuh": "extension", "pkg/ops/bind.cpp": "extension"})
        ext = {"ext/cuda/a.cu": lines(KERNEL, 40), "ext/cpu/a.cpp": lines(HOST, 20), "ext/include/a.h": lines(HOST, 5)}
        for label, inputs, kept in (
                ("several directories", ["ext/cuda", "ext/cpu", "ext/include"], ["ext/cpu/a.cpp", "ext/cuda/a.cu", "ext/include/a.h"]),
                ("their parent", ["ext"], ["ext/cpu/a.cpp", "ext/cuda/a.cu", "ext/include/a.h"]),
                ("a directory and one below it", ["ext", "ext/cuda"], ["ext/cpu/a.cpp", "ext/cuda/a.cu", "ext/include/a.h"]),
                # Two recipes are two extensions: a file belongs to the recipe whose input is the deepest.
                ("two recipes", [["ext/cuda"], ["ext/cpu", "ext/include"]], ["ext/cuda/a.cu"]),
                ("two recipes, one inside the other", [["ext"], ["ext/cuda"]], ["ext/cuda/a.cu"])):
            with self.subTest(inputs=label):
                found, _ = self.survey(ext, inputs)
                self.assertEqual(sorted(found["kept"]), kept)
        found, _ = self.survey(ext, [["ext/cuda"], ["ext/cpu", "ext/include"]])
        self.assertEqual(self.kinds(found), [("compiled", False, 2, ("ext/cpu", "ext/include")), ("device_kernel", True, 1, ("ext/cuda",))])

    def test_declared_inputs_are_read_as_the_job_reads_them_and_what_cannot_be_judged_is_said(self):
        # Review finding 4. Before, the conversion took a recipe's inputs as they were typed: "./pkg/ops" or
        # " pkg/ops/ " kept nothing, a mistyped or missing input kept nothing, and nothing said so. A delivery
        # then read the same recipe through the job's own reading and named the extension as what carry=auto keeps.
        from nanolize.job_tools import freeze
        files = {"setup.py": "from setuptools import setup\n", "pkg/ops/roi.cu": lines(KERNEL, 30), "pkg/ops/bind.cpp": lines(HOST, 30)}
        kept = ["pkg/ops/bind.cpp", "pkg/ops/roi.cu"]
        for inputs in (["setup.py", "pkg/ops"], ["./setup.py", "./pkg/ops"], [" pkg/ops/ "], ["pkg//ops"], [["./pkg/ops/"]]):
            with self.subTest(inputs=inputs):
                found, _ = self.survey(files, inputs)
                self.assertEqual((sorted(found["kept"]), found["notes"]), (kept, []))
        for value in ("pkg/ops", "./pkg/ops/", " pkg/ops ", "pkg//ops", "pkg/ops/*.cu", "/abs/pkg", "../out", ".", "", "a\\b", None, 7):
            with self.subTest(value=value):
                self.assertEqual(keep_rule.declared_input(value), freeze.recipe_input(value))
        # What is no path, or names nothing, is said by name, and so is device source that no recipe declares:
        # in sentences a host passes on. The code is then a candidate that says why.
        found, _ = self.survey(files, ["pkg/ops/*.cu", "pkg/opz"])
        self.assertEqual(found["kept"], {})
        self.assertEqual([note.split(":")[0] for note in found["notes"]], [
            "The declared input 'pkg/ops/*.cu' is no path of the repository (a pattern, an absolute path or one that leaves "
            "the tree is not read)",
            "The declared input pkg/opz names nothing of the repository",
            "1 file of device source (%d tokens) lies under no declared input of a preparation recipe" % self.survey(files)[1]["pkg/ops/roi.cu"]])
        found, _ = self.survey(files)
        self.assertEqual(len(found["notes"]), 1)
        self.assertIn("under no declared input of a preparation recipe (no recipe declares any input): carry=auto keeps a "
                      "compiled extension only where a recipe declares what it builds from", found["notes"][0])
        self.assertEqual(self.kinds(found), [("compiled", False, 1, ("pkg/ops/bind.cpp",)), ("device_kernel", False, 1, ("pkg/ops/roi.cu",))])
        # The job's and the review's recipes, one list for each recipe that declares any.
        self.assertEqual(keep_rule.recipe_inputs({"prepare_checks": [
            {"name": "ext", "argv": ["make"], "inputs": ["setup.py", "pkg/ops"]}, {"name": "docs", "argv": ["make", "docs"]},
            {"name": "tables", "argv": ["gen"], "inputs": ["tools/gen.py"]}]}), [["setup.py", "pkg/ops"], ["tools/gen.py"]])

    def test_the_build_files_of_a_kept_extension_go_with_it_and_no_other(self):
        # Review findings 3 and 9. A second setup.py inside a kept extension was not kept, so the kernel
        # capability was never kept as a whole; and any declared input that is a file was kept when some
        # extension was: a generator that another recipe declares, 1,475 tokens of ordinary Python in one tree.
        files = {"setup.py": "from setuptools import setup\n", "pkg/ops/setup.py": "from setuptools import setup\n",
                 "pkg/ops/roi.cu": lines(KERNEL, 30), "pkg/ops/bind.cpp": lines(HOST, 30),
                 "pkg/ops/attention/setup.py": "from setuptools import Extension\n", "pkg/ops/attention/att.cu": lines(KERNEL, 5),
                 "pkg/ops/helper.py": "def helper():\n    return 1\n", "tools/gen_tables.py": "def generate():\n    return 1\n"}
        found, _ = self.survey(files, [["setup.py", "pkg/ops/setup.py", "pkg/ops"], ["tools/gen_tables.py"]])
        self.assertEqual({name: entry["by"] for name, entry in found["kept"].items()}, {
            "pkg/ops/roi.cu": "extension", "pkg/ops/bind.cpp": "extension", "pkg/ops/attention/att.cu": "extension",
            "pkg/ops/setup.py": "build_file",            # its own recipe declares it beside the sources
            "pkg/ops/attention/setup.py": "build_file"})  # a build script written in Python, in its directory
        # Not the repository's own build entry, not another recipe's file, not ordinary Python in the directory.
        self.assertFalse({"setup.py", "tools/gen_tables.py", "pkg/ops/helper.py"} & set(found["kept"]))
        self.assertEqual([(item["files"], item["by_rule"]) for item in found["candidates"]], [(5, True)])
        self.assertEqual(sorted(keep_rule.TABLES["build_files"]), ["build.py", "conanfile.py", "setup.py"])
    def test_a_kernel_for_the_processor_is_a_candidate_and_a_compiler_called_on_a_function_counts(self):
        numba = ("import numba\n\n\n" + "".join(
            "def impl_%d(a):\n    total = 0.0\n    for i in range(a.shape[0]):\n        total += a[i] * %d\n    return total\n\n\n"
            "fast_%d = numba.njit(impl_%d)\n\n\n" % (number, number, number, number) for number in range(8)))
        device = numba.replace("numba.njit(", "numba.cuda.jit(")
        found, _ = self.survey({"layouts.py": numba, "gpu/layouts.py": device,
                                # A general tracer is no kernel compiler: the function is ordinary framework code.
                                "model.py": "import torch\n\n\n" + "".join(
                                    "@torch.jit.script\ndef f_%d(x):\n    return x * %d + %d\n\n\n" % (n, n, n) for n in range(12))})
        self.assertEqual({name: entry["by"] for name, entry in found["kept"].items()}, {"gpu/layouts.py": "python_kernel"})
        self.assertEqual(self.kinds(found), [("device_kernel", True, 1, ("gpu",)), ("processor_kernel", False, 1, ("layouts.py",))])
        # Review finding 8: the half is half of the file's tokens in kernel code for a device. Before, the file
        # was a device's when more of its marks were: one small CUDA kernel beside a large processor kernel made
        # the whole file "99% kernel code for a device".
        small = "@cuda.jit\ndef tiny(a):\n    a[0] = 1\n\n\n"
        large = "".join("@numba.njit\ndef big_%d(a):\n    total = 0.0\n    for i in range(a.shape[0]):\n        total += a[i] * %d\n"
                        "    return total\n\n\n" % (number, number) for number in range(8))
        mixed = "import numba\nfrom numba import cuda\n\n\n" + small + small.replace("tiny", "tiny_too") + large
        found, _ = self.survey({"mixed.py": mixed})
        judged = keep_rule.kernel_code(keep_rule._Python(mixed), {}, self.encoder, keep_rule.TABLES["kernel_compilers"])
        self.assertTrue(judged["device_share"] < 0.25 and judged["share"] > 0.9, judged)
        self.assertEqual((found["kept"], self.kinds(found)), ({}, [("processor_kernel", False, 1, ("mixed.py",))]))
        # numba.jit told to compile for a device is a device's compiler.
        decorated = "import numba\n\n\n" + "".join(
            "@numba.jit(target=\"cuda\")\ndef k_%d(a):\n    for i in range(a.shape[0]):\n        a[i] = a[i] * %d\n    return a\n\n\n"
            % (number, number) for number in range(8))
        found, _ = self.survey({"targeted.py": decorated})
        self.assertEqual({name: entry["by"] for name, entry in found["kept"].items()}, {"targeted.py": "python_kernel"})

    def test_a_library_no_table_knows_is_a_hint_until_the_host_confirms_it(self):
        # The table cannot be complete: blind to the kernel library of one user's project the rule kept none
        # of its 58 kernel files, and the hints named 57 of them. A hint is for the host to read and confirm.
        files = {"kernels/a.py": self.kernel_file(10, 1, "newdsl", "kernel"), "kernels/b.py": self.kernel_file(10, 1, "newdsl", "kernel"),
                 "tests/test_k.py": self.kernel_file(10, 0, "newdsl", "kernel"),
                 # Decorators that are never a hint: a test framework's, and an object the file makes itself.
                 "cli.py": "import click\n\n\n" + "".join("@click.command()\ndef c_%d():\n    return %d\n\n\n" % (n, n) for n in range(12))}
        found, _ = self.survey(files)
        self.assertEqual((found["kept"], found["hints"]), ({}, {"newdsl": ["kernels/a.py", "kernels/b.py"]}))
        self.assertEqual(self.kinds(found), [("hinted", False, 2, ("kernels",))])
        self.assertIn("the decorator newdsl.kernel of the library newdsl, which no table knows", found["candidates"][0]["hint"])
        confirmed, _ = self.survey(files, confirmed=["newdsl"])
        self.assertEqual(sorted(confirmed["kept"]), ["kernels/a.py", "kernels/b.py"])
        # A test file is never kept and never a candidate, whatever it holds (repository.classify).
        self.assertFalse([name for name in [*confirmed["kept"], *found["hints"]["newdsl"]] if name.startswith("tests/")])
        for item in [*found["candidates"], *confirmed["candidates"]]:
            self.assertFalse([name for name in item["members"] if name.startswith("tests/")])

    def test_kernel_source_in_a_string_counts_and_a_docstring_that_shows_c_code_does_not(self):
        source = "__global__ void add(float *x, float *y) {\n" + "".join("    x[%d] = y[%d] + x[%d];\n" % (n, n, n) for n in range(40)) + "}\n"
        files = {"raw.py": "import cupy\n\nadd = cupy.RawKernel(r'''\n" + source + "''', 'add')\n",
                 "docs.py": 'def explain():\n    """Shows what the kernel looks like:\n\n' + source + '    """\n    return 1\n'}
        found, _ = self.survey(files)
        self.assertEqual(sorted(found["kept"]), ["raw.py"])
        self.assertIn("source given to cupy.RawKernel", found["kept"]["raw.py"]["evidence"])

    def test_what_else_could_be_kept_is_listed_for_a_plan_in_its_time_and_never_raises(self):
        # A review that starts and a delivery both ask what of a plan's original could be kept and is not.
        files = {"native/fast.c": lines(HOST, 20), "gone/old.c": lines(HOST, 5), "pkg/core.py": "def run():\n    return 1\n"}
        _, tokens = self.survey(files)
        plan = {"root": str(self.root), "inventory": {name: {} for name in files},
                "size_measurement": {"inventory": {name: {"tokens": count} for name, count in tokens.items()}},
                "selection": {"kept": ["core", "native"], "retained_files": ["native/fast.c", "pkg/core.py"]},
                "capabilities": [{"id": "core", "files": ["pkg/core.py"]}, {"id": "native", "files": ["native/fast.c"]},
                                 {"id": "gone", "files": ["gone/old.c"]}]}
        shape = lambda found: [(item["paths"], item["files"], item["tokens"], item["kind"], item["by_rule"],  # noqa: E731
                                item["capabilities"]) for item in found]
        # A review's reader still chooses, so it is told of every capability's code, with who owns it.
        found, reason = keep_rule.candidates(plan, [])
        self.assertEqual((shape(found), reason), ([(["gone", "native"], 2, tokens["native/fast.c"] + tokens["gone/old.c"],
                                                    "compiled", False, ["gone", "native"])], None))
        self.assertEqual(sorted(found[0]), ["by_rule", "capabilities", "files", "hint", "kind", "paths", "tokens"])
        # A delivery names what its edition holds: nothing of a capability that was left out.
        found, reason = keep_rule.candidates(plan, [], selected=True)
        self.assertEqual((shape(found), reason), ([(["native"], 1, tokens["native/fast.c"], "compiled", False, ["native"])], None))
        # Whether the code a compiler reads is a candidate is asked of the selection, like every line between
        # a Python job and a job on another language: a selection without Python source has none, also where
        # a capability it leaves out holds a Python file (a project of another language with helper scripts).
        other = {**plan, "selection": {"kept": ["native"], "retained_files": ["native/fast.c"]}}
        self.assertEqual(keep_rule.candidates(other, []), ([], None))
        # Reading a tree takes time (every Python file is parsed), and who asks must not wait on it or fail for
        # it: past its time the answer is an empty list and why, and so it is for a plan that cannot be read.
        self.assertEqual(keep_rule.candidates(plan, [], seconds=-1), ([], keep_rule.TIME_LIMIT))
        self.assertEqual(keep_rule.candidates({**plan, "selection": {}}, []), ([], keep_rule.NOT_READ))
        self.assertEqual(keep_rule.candidates({**plan, "root": str(self.root / "absent")}, [])[1], None)  # unread files hold no kernel
        with self.assertRaises(TimeoutError):
            keep_rule.survey(self.root, tokens, deadline=0)
        # A group names at most MAX_PATHS paths and counts the rest: the list is in every receipt and result.
        wide = {"wide/d%d/a.c" % number: lines(HOST, 1) for number in range(keep_rule.MAX_PATHS + 3)}
        found, _ = self.survey({**wide, **{"wide/d%d/keep.py" % number: "X = 1\n" for number in range(keep_rule.MAX_PATHS + 3)}})
        self.assertEqual([(len(item["paths"]), item["files"], item["paths_left_out"]) for item in found["candidates"]],
                         [(keep_rule.MAX_PATHS, keep_rule.MAX_PATHS + 3, 3)])
        many = [{"paths": ["f%d.c" % number], "files": 1, "tokens": 1, "kind": "compiled", "by_rule": False, "hint": "",
                 "members": ["f%d.c" % number]} for number in range(keep_rule.MAX_CANDIDATES + 5)]
        with patch.object(keep_rule, "survey", return_value={"candidates": many}):
            self.assertEqual(len(keep_rule.candidates(plan, [])[0]), keep_rule.MAX_CANDIDATES)

    def test_the_tables_are_data_shipped_with_the_package(self):
        tables = keep_rule.TABLES
        self.assertEqual(sorted(keep_rule.DEVICE), [".cl", ".cu", ".cuh", ".metal", ".ocl"])
        self.assertIn(".mm", keep_rule.COMPILED)  # the Objective-C++ hosts of a Metal extension
        self.assertLessEqual(keep_rule.DEVICE, keep_rule.COMPILED)
        self.assertIn("tilelang", tables["kernel_compilers"])
        self.assertTrue(all(entry["names"] and entry["why"] for table in ("kernel_compilers", "kernel_constructors")
                            for entry in tables[table].values()))
        self.assertNotIn("torch", tables["kernel_compilers"])  # a general JIT: its functions are ordinary code
        self.assertIn("pytest", tables["never_a_hint"])


if __name__ == "__main__":
    unittest.main()
