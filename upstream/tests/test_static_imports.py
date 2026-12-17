# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A candidate learns which imports of the frozen checks it cannot satisfy before any check runs."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanolize import static_imports


def evidence(*imports, name="unit", status="inspected"):
    """Scope evidence of one check: (module, is a file of the original, conditional)."""
    return {"name": name, "status": status, "imports": [
        {"module": module, "paths": ["original/" + module.replace(".", "/") + ".py"] if original else [], "conditional": conditional}
        for module, original, conditional in imports]}


class StaticImportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def write(self, name, text=""):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def missing(self, *checks):
        return static_imports.missing_imports({"checks": list(checks)}, self.root)

    def test_a_module_no_file_provides_is_missing_and_a_present_one_is_not(self):
        self.write("pkg/__init__.py")
        self.write("pkg/boxes.py", "class Boxes: pass\n")
        found, omitted = self.missing(evidence(("pkg.boxes", True, False), ("pkg.boxes.Boxes", False, False),
                                               ("pkg.layers", True, False), ("pkg.layers.nms", False, False)))
        self.assertEqual((found, omitted), ([{"module": "pkg.layers", "names": [], "checks": ["unit"]}], 0))

    def test_a_production_module_named_like_a_test_is_present(self):
        # Before: a file named like a test was left out, so pkg.testing and pkg.test_utils were
        # reported as missing while the candidate had them.
        self.write("pkg/__init__.py")
        self.write("pkg/testing.py", "def assert_close(a, b): pass\n")
        self.write("pkg/test_utils.py", "def tiny(): pass\n")
        self.write("pkg/tests/helpers.py", "def build(): pass\n")
        wanted = [("pkg.testing", True, False), ("pkg.testing.assert_close", False, False), ("pkg.test_utils", True, False),
                  ("pkg.tests.helpers", True, False), ("pkg.test_utils.gone", False, False)]
        self.assertEqual(self.missing(evidence(*wanted))[0], [{"module": "pkg.test_utils", "names": ["gone"], "checks": ["unit"]}])

    def test_a_name_a_module_does_not_define_is_missing(self):
        self.write("pkg/__init__.py")
        self.write("pkg/boxes.py", "import os\nclass Boxes: pass\nMODE, = (1,)\ntry:\n    fast = 1\nexcept ImportError:\n    fast = None\n")
        wanted = [("pkg.boxes", True, False)] + [("pkg.boxes." + name, False, False) for name in ("Boxes", "MODE", "fast", "os", "pairwise_iou")]
        self.assertEqual(self.missing(evidence(*wanted))[0], [{"module": "pkg.boxes", "names": ["pairwise_iou"], "checks": ["unit"]}])

    def test_a_name_a_package_hands_out_counts_as_its_module(self):
        # The original had pkg/config.py; a candidate may fold it into the package and bind the name there.
        self.write("pkg/__init__.py", "from ._merged import config\n")
        self.write("pkg/_merged.py", "class config: pass\n")
        self.assertEqual(self.missing(evidence(("pkg", True, False), ("pkg.config", True, False)))[0], [])

    def test_nothing_uncertain_is_reported(self):
        self.write("pkg/__init__.py")
        self.write("pkg/star.py", "from ._impl import *\n")
        self.write("pkg/lazy.py", "def __getattr__(name):\n    return 1\n")
        self.write("pkg/broken.py", "def (\n")
        wanted = [(module, True, False) for module in ("pkg.star", "pkg.lazy", "pkg.broken")] + [
            (module + ".anything", False, False) for module in ("pkg.star", "pkg.lazy", "pkg.broken")]
        self.assertEqual(self.missing(evidence(*wanted))[0], [])
        # A conditional import, a relative one, an installed package and an uninspected check say nothing.
        self.assertEqual(self.missing(evidence(("pkg.optional", True, True), (".sibling", False, False), ("numpy", False, False),
                                               ("numpy.missing", False, False)),
                                      evidence(("pkg.gone", True, False), name="other", status="invalid"))[0], [])

    def test_tests_and_environments_of_the_candidate_provide_nothing(self):
        self.write("tests/pkg/helper.py")
        self.write(".venv/lib/pkg/helper.py")
        self.assertEqual(self.missing(evidence(("pkg.helper", True, False)))[0][0]["module"], "pkg.helper")

    def test_a_src_layout_is_resolved_like_the_checks_resolve_it(self):
        self.write("src/pkg/__init__.py")
        self.write("src/pkg/api.py", "def run(): pass\n")
        self.assertEqual(self.missing(evidence(("pkg.api", True, False), ("pkg.api.run", False, False)))[0], [])

    def test_an_author_sees_aliases_and_capabilities_and_only_checks_that_did_not_pass(self):
        plan = {"selection": {"kept": ["core", "boxes"]}, "manifest": {"checks": [
            {"name": "upstream::test_core", "capabilities": ["core"]},
            {"name": "upstream::test_retired", "capabilities": ["gone"]},
            {"name": "upstream::test_boxes", "capabilities": ["boxes", "gone"]}]}}
        found = [{"module": "pkg.layers", "names": [], "checks": ["upstream::test_boxes", "upstream::test_core", "upstream::test_retired"]}]
        self.assertEqual(static_imports.for_author(plan, found), [
            {"module": "pkg.layers", "names": [], "obligations": ["check-1", "check-3"], "capabilities": ["boxes", "core"]}])
        self.assertEqual(static_imports.for_author(plan, found, {"upstream::test_core": "passed", "upstream::test_boxes": "failed"}),
                         [{"module": "pkg.layers", "names": [], "obligations": ["check-3"], "capabilities": ["boxes"]}])
        self.assertEqual(static_imports.for_author(plan, found, {"upstream::test_core": "passed", "upstream::test_boxes": "passed"}), [])
        self.assertNotIn("upstream", str(static_imports.for_author(plan, found)))  # check names stay with the verifier

    def test_the_list_is_bounded(self):
        wanted = [("pkg.m%03d" % index, True, False) for index in range(static_imports.MAX_REPORTED + 7)]
        found, omitted = self.missing(evidence(*wanted))
        self.assertEqual((len(found), omitted), (static_imports.MAX_REPORTED, 7))


class CompiledExtensionTests(unittest.TestCase):
    """A compiled extension module is a module a candidate has: a built one that lies in the tree, and one
    the packaging at the tree's top declares and can still build. Before, a check whose test file says
    ``from pkg import _C`` had every candidate told that its ``pkg`` lacks ``_C``."""

    setUp = StaticImportTests.setUp
    tearDown = StaticImportTests.tearDown
    write = StaticImportTests.write
    missing = StaticImportTests.missing
    # A check that imports the package, its extension module (by both spellings) and a name nothing provides.
    WANTED = (("pkg", True, False), ("pkg._C", False, False), ("pkg._C.add", False, False), ("pkg._other", False, False))
    OTHER = [{"module": "pkg", "names": ["_other"], "checks": ["unit"]}]
    BOTH = [{"module": "pkg", "names": ["_C", "_other"], "checks": ["unit"]}]

    def said(self, setup=None, *files, pyproject=None):
        """What is missing in a tree of pkg/__init__.py, ``setup`` as its setup.py and the empty ``files``."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.write("pkg/__init__.py", "__version__ = '1'\n")
        for name, text in (("setup.py", setup), ("pyproject.toml", pyproject)):
            if text is not None:
                self.write(name, text)
        for name in files:
            self.write(name)
        return self.missing(evidence(*self.WANTED))[0]

    def test_a_built_extension_module_is_a_module_and_may_define_any_name(self):
        self.write("pkg/__init__.py", "__version__ = '1.0'\n")
        self.write("pkg/_C.cpython-311-x86_64-linux-gnu.so")
        self.write("pkg/_abi.abi3.so")
        self.write("pkg/_win.cp311-win_amd64.pyd")
        self.write("pkg/libhelper-1.2.so")  # a shared library whose name is no module's
        self.write("pkg/fast.py", "VALUE = 1\n")
        self.write("pkg/fast.so")  # beside a Python file of its name: the import system takes the extension
        self.write("pkg/plain.py", "VALUE = 1\n")
        (self.root / "pkg" / "_linked.so").symlink_to(self.root / "pkg" / "fast.so")  # a link stands in for nothing
        wanted = [("pkg", True, False), ("pkg._C", False, False), ("pkg._C.roi_align", False, False), ("pkg._abi", False, False),
                  ("pkg._win", False, False), ("pkg._missing_ext", False, False), ("pkg._linked", False, False),
                  ("pkg.fast", True, False), ("pkg.fast.run", False, False), ("pkg.plain", True, False),
                  ("pkg.plain.run", False, False)]
        self.assertEqual(self.missing(evidence(*wanted)), ([
            {"module": "pkg", "names": ["_linked", "_missing_ext"], "checks": ["unit"]},
            {"module": "pkg.plain", "names": ["run"], "checks": ["unit"]}], 0))

    def test_a_built_extension_module_lies_where_the_packaging_lays_out_python_files(self):
        self.write("pyproject.toml", '[tool.setuptools.package-dir]\npkg = "python/pkg"\n')
        self.write("python/pkg/__init__.py")
        self.write("python/pkg/_C.cpython-312-darwin.so")
        self.write("src/other/__init__.py")
        self.write("src/other/_C.pyd")
        # A binary that lies elsewhere is the module of its own place, and stands in for no other: before the
        # rule read the packaging's roots, every end of such a path was a module (tools/pkg/helpers.so: pkg.helpers).
        self.write("tools/pkg/helpers.so")
        self.write("tools/other/helpers.so")
        wanted = [("pkg", True, False), ("pkg._C", False, False), ("other", True, False), ("other._C", False, False),
                  ("pkg.helpers", True, False), ("other.helpers", True, False), ("tools.pkg.helpers", True, False)]
        self.assertEqual(self.missing(evidence(*wanted))[0], [
            {"module": "other.helpers", "names": [], "checks": ["unit"]}, {"module": "pkg.helpers", "names": [], "checks": ["unit"]}])

    def test_an_extension_the_setup_declares_counts_while_a_source_it_names_is_there(self):
        plain = "from setuptools import Extension, setup\nsetup(name='pkg', ext_modules=[Extension('pkg._C', ['pkg/_C.c'])])\n"
        self.assertEqual(self.said(plain, "pkg/_C.c"), self.OTHER)  # declared, its source there, not built
        # The declaration left and the source deleted: nothing can build the module, and the author is told.
        self.assertEqual(self.said(plain), self.BOTH)
        self.assertEqual(self.said(), self.BOTH)  # no packaging at all
        several = plain.replace("['pkg/_C.c']", "sources=['pkg/gone.c', 'pkg/_C.c']").replace("'pkg._C',", "name='pkg._C',")
        self.assertEqual(self.said(several, "pkg/_C.c"), self.OTHER)  # one of the sources it names is enough
        self.assertEqual(self.said(several), self.BOTH)
        # A declaration that names no source as a literal counts: nothing says its sources are gone.
        for sources in ("glob.glob('pkg/csrc/*.c')", "SOURCES", "[os.path.join('pkg', '_C.c')]", "['../shared/_C.c']"):
            with self.subTest(sources=sources):
                self.assertEqual(self.said(plain.replace("['pkg/_C.c']", sources)), self.OTHER)
        # The class under a name the file assigns it to, as a build for two kinds of machine writes it.
        assigned = ("from setuptools import setup\n"
                    "def native_options():\n"
                    "    from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension\n"
                    "    extension = CppExtension\n"
                    "    if True:\n"
                    "        extension = CUDAExtension\n"
                    "    made = extension('pkg._C', ['pkg/csrc/ops.cu'])\n"
                    "    return {'ext_modules': [made], 'cmdclass': {'build_ext': BuildExtension}}\n"
                    "setup(name='pkg', **native_options())\n")
        self.assertEqual(self.said(assigned, "pkg/csrc/ops.cu"), self.OTHER)
        self.assertEqual(self.said(assigned), self.BOTH)
        chosen = ("import setuptools as tools\nfrom torch.utils import cpp_extension\n"
                  "make = cpp_extension.CUDAExtension if tools.cuda else tools.Extension\n"
                  "tools.setup(ext_modules=[make('pkg._C', ['pkg/_C.c'])])\n")
        self.assertEqual(self.said(chosen, "pkg/_C.c"), self.OTHER)
        # Two declarations of one module, as a build for two platforms writes them: the one whose named source
        # is gone does not hide the one that names none.
        twice = ("import glob\nfrom setuptools import Extension, setup\n"
                 "made = Extension('pkg._C', ['pkg/gone.c']) if WINDOWS else Extension('pkg._C', glob.glob('pkg/csrc/*.c'))\n"
                 "setup(ext_modules=[made])\n")
        self.assertEqual(self.said(twice), self.OTHER)
        self.assertEqual(self.said(twice.replace("glob.glob('pkg/csrc/*.c')", "['pkg/lost.c']")), self.BOTH)
        # A class the file derives from one: its arguments are its own, so none is read as a source file.
        derived = ("from setuptools import Extension, setup\n"
                   "class CMakeExtension(Extension):\n"
                   "    def __init__(self, name, directory):\n"
                   "        super().__init__(name, sources=[])\n"
                   "setup(ext_modules=[CMakeExtension('pkg._C', 'native')])\n")
        self.assertEqual(self.said(derived), self.OTHER)

    def test_only_a_class_of_the_packaging_declares_an_extension_module(self):
        # Before the rule was narrowed, any callee whose name ends in Extension declared a module: a Markdown
        # plug-in in a setup.py made pkg._C a module the candidate has.
        for setup in ("from markdown_x import MarkdownExtension\nPLUGIN = MarkdownExtension('pkg._C')\n",
                      "from some_sdk import CppExtension\nCppExtension('pkg._C', ['pkg/_C.c'])\n",
                      "from torch.utils.cpp_extension import BuildExtension\nBuildExtension('pkg._C', ['pkg/_C.c'])\n",
                      "def Extension(name, sources):\n    return name\nExtension('pkg._C', ['pkg/_C.c'])\n",
                      "from setuptools import Extension\nNAME = 'pkg._C'\nExtension(NAME, ['pkg/_C.c'])\n",  # no literal name
                      "from setuptools import Extension\nEXTENSIONS = {'pkg._C': ['pkg/_C.c']}\n",  # no call
                      "from setuptools import Extension\nExtension('pkg._C', ['pkg/_C.c']\n",  # no syntax
                      # A callee nested deeper than the reader follows: nothing is declared, and nothing fails.
                      "import setuptools\nsetuptools" + ".a" * 1100 + ".Extension('pkg._C', ['pkg/_C.c'])\n"):
            with self.subTest(setup=setup):
                self.assertEqual(self.said(setup, "pkg/_C.c"), self.BOTH)
        for setup in ("import setuptools\nsetuptools.Extension('pkg._C', ['pkg/_C.c'])\n",
                      "from distutils.core import Extension as Made\nMade('pkg._C', ['pkg/_C.c'])\n",
                      "from numpy.distutils.core import Extension\nExtension('pkg._C', ['pkg/_C.c'])\n",
                      "from Cython.Distutils import Extension\nExtension('pkg._C', ['pkg/_C.c'])\n",
                      "from pybind11.setup_helpers import Pybind11Extension\nPybind11Extension('pkg._C', ['pkg/_C.c'])\n"):
            with self.subTest(setup=setup):
                self.assertEqual(self.said(setup, "pkg/_C.c"), self.OTHER)
        self.assertEqual({module.split(".")[0] for module in static_imports.PACKAGING},
                         {"setuptools", "distutils", "numpy", "Cython", "pybind11", "torch"})

    def test_a_literal_cython_source_is_the_module_at_its_place(self):
        one = "from setuptools import setup\nfrom Cython.Build import cythonize\nsetup(ext_modules=cythonize('pkg/_C.pyx'))\n"
        self.assertEqual(self.said(one, "pkg/_C.pyx"), self.OTHER)
        self.assertEqual(self.said(one), self.BOTH)  # the source is gone
        self.assertEqual(self.said(one.replace("'pkg/_C.pyx'", "['pkg/x.pyx', 'pkg/_C.pyx'], language_level=3"), "pkg/_C.pyx"),
                         self.OTHER)
        self.assertEqual(self.said(one.replace("pkg/_C.pyx", "src/pkg/_C.pyx"), "src/pkg/_C.pyx"), self.OTHER)  # a src layout
        # A pattern names no file, and a cythonize of another module's is no declaration: still reported.
        self.assertEqual(self.said(one.replace("pkg/_C.pyx", "pkg/*.pyx"), "pkg/_C.pyx"), self.BOTH)
        self.assertEqual(self.said(one.replace("Cython.Build", "fake_build"), "pkg/_C.pyx"), self.BOTH)

    def test_a_pyproject_declares_extension_modules_too(self):
        wanted = evidence(("pkg", True, False), ("pkg._C", False, False), ("pkg._rust", False, False))
        self.said(pyproject="[tool.setuptools.ext-modules]\n# no list: nothing is declared\n")
        self.assertEqual(self.missing(wanted)[0], [{"module": "pkg", "names": ["_C", "_rust"], "checks": ["unit"]}])
        declared = ('[[tool.setuptools.ext-modules]]\nname = "pkg._C"\nsources = ["pkg/csrc/mod.c"]\n\n'
                    '[tool.maturin]\nmodule-name = "pkg._rust"\n')
        self.said(None, "pkg/csrc/mod.c", pyproject=declared)
        self.assertEqual(self.missing(wanted), ([], 0))
        self.said(pyproject=declared)  # the source the table names is gone; maturin's table names none
        self.assertEqual(self.missing(wanted)[0], [{"module": "pkg", "names": ["_C"], "checks": ["unit"]}])
        self.said(pyproject="[tool.setuptools\n")  # a file that does not parse declares nothing
        self.assertEqual(self.missing(wanted)[0], [{"module": "pkg", "names": ["_C", "_rust"], "checks": ["unit"]}])

    def test_a_tree_that_lacks_nothing_pays_no_reading_of_its_packaging_and_no_second_walk(self):
        plain = "from setuptools import Extension, setup\nsetup(name='pkg', ext_modules=[Extension('pkg._C', ['pkg/_C.c'])])\n"
        self.said(plain, "pkg/_C.c", "pkg/_C.abi3.so")
        self.write("pkg/api.py", "def run(): pass\n")
        complete = evidence(("pkg", True, False), ("pkg._C", False, False), ("pkg.api", True, False), ("pkg.api.run", False, False))
        with mock.patch.object(static_imports, "_declared", wraps=static_imports._declared) as declared, \
                mock.patch.object(os, "walk", wraps=os.walk) as walk:
            self.assertEqual(self.missing(complete), ([], 0))
            # Nothing would be reported: the declarations are not read, and the tree is walked once, as before.
            self.assertEqual((declared.call_count, walk.call_count), (0, 1))
            lacking = evidence(*self.WANTED, ("pkg._third", False, False), ("pkg.gone", True, False))
            self.assertEqual(self.missing(lacking)[0], [{"module": "pkg", "names": ["_other", "_third"], "checks": ["unit"]},
                                                         {"module": "pkg.gone", "names": [], "checks": ["unit"]}])
            # Three names would be reported: the declarations are read once for all of them.
            self.assertEqual((declared.call_count, walk.call_count), (1, 2))


if __name__ == "__main__":
    unittest.main()
