# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The static check of names between the files a job keeps as the original's and the code its authors wrote.

Before: a kept file was held against the rewritten code by one import probe at the delivery, which
set a module aside that does not import on this machine, and stopped at the first missing name of
the others. A backend for hardware the machine does not have is such a module, and nothing read
what it takes from the code beside it.

Trees in temporary directories; nothing is imported or run, and no job is started.
"""
import tempfile
import unittest
from pathlib import Path

from nanolize import carried_joins

CORE = "LIMIT = 3\n\n\ndef run(value):\n    return value\n\n\ndef helper():\n    return 1\n"
# A kept backend: what its module needs when it is imported, and what it only may need.
BACKEND = ("from pkg.core import run, helper\nfrom . import core\nfrom .core import LIMIT\nimport pkg.util\n"
           "try:\n    from pkg.core import optional\nexcept ImportError:\n    optional = None\n\n\n"
           "def go():\n    from pkg.core import lazy\n    return run(core.LIMIT)\n")
# A kept module that cannot be imported on this machine (its vendor package is not installed), and that
# takes a name from the rewritten code all the same; and what it takes from another kept file.
VENDOR = "import vendor_sdk_that_is_not_installed\nfrom pkg.core import helper\nfrom pkg.backend import go\n"
ORIGINAL = {"pkg/__init__.py": "", "pkg/core.py": CORE, "pkg/util.py": "def tidy():\n    return 0\n",
            "pkg/backend.py": BACKEND, "pkg/vendor.py": VENDOR}
PLAN = {"manifest": {"carry": ["pkg/backend.py", "pkg/vendor.py"]}, "selection": {"kept": ["core", "backend"]},
        "capabilities": [{"id": "core", "files": ["pkg/__init__.py", "pkg/core.py"]},
                         {"id": "tools", "files": ["pkg/util.py"]},
                         {"id": "backend", "files": ["pkg/backend.py", "pkg/vendor.py"]}],
        "size_measurement": {"inventory": {"pkg/__init__.py": {}, "pkg/core.py": {}, "pkg/util.py": {}}}}


class Case(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-carried-joins-"))).resolve()
        self.original = self.tree("original", ORIGINAL)

    def tree(self, name, files):
        root = self.base / name
        for path, text in files.items():
            if text is not None:  # None: the file is not there
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(text)
        return root

    def candidate(self, name="candidate", changed=None):
        """A candidate: the kept files as they are, and the rest as its author wrote it (None: not there)."""
        files = {**ORIGINAL, "pkg/core.py": "def run(value):\n    return value\n", "pkg/util.py": None, **(changed or {})}
        return self.tree(name, {path: text for path, text in files.items() if text is not None})


class CheckTests(Case):
    def test_every_name_a_kept_file_imports_from_rewritten_code_is_looked_for_without_importing_anything(self):
        found = carried_joins.check(PLAN, self.candidate(), self.original)
        # Six names are taken from modules an author writes: run, helper, the module pkg.core itself, LIMIT,
        # the module pkg.util, and helper once more by the module that cannot be imported here. Not counted:
        # the import under try, the one inside a function, the vendor's package and what one kept file takes
        # from another.
        self.assertEqual({key: found[key] for key in ("checked_files", "imports", "undecided", "omitted", "not_read", "status")},
                         {"checked_files": 2, "imports": 6, "undecided": 0, "omitted": 0, "not_read": 0, "status": "failed"})
        self.assertEqual(found["missing"], [
            {"carried_file": "pkg/backend.py", "imports_from": "pkg/core.py", "module": "pkg.core", "name": "LIMIT"},
            {"carried_file": "pkg/backend.py", "imports_from": "pkg/core.py", "module": "pkg.core", "name": "helper"},
            # The module itself is gone: no name is given. Its file was a capability's that the selection leaves
            # out, so this one is the selection's doing and no author's (review finding 9).
            {"carried_file": "pkg/backend.py", "imports_from": "pkg/util.py", "module": "pkg.util", "name": None, "left_out": True},
            # Every missing name of every file at once, also of a module that does not import here.
            {"carried_file": "pkg/vendor.py", "imports_from": "pkg/core.py", "module": "pkg.core", "name": "helper"}])
        for said in ("byte-identical; names checked", "inside a function", "not verified here"):
            self.assertIn(said, found["guards"])

    def test_a_candidate_that_provides_the_names_passes_however_it_binds_them(self):
        whole = self.candidate(changed={
            "pkg/core.py": "from ._impl import helper\nLIMIT = 3\n\n\ndef run(value):\n    return value\n",
            "pkg/_impl.py": "def helper():\n    return 1\n", "pkg/util.py": ""})
        found = carried_joins.check(PLAN, whole, self.original)
        self.assertEqual((found["status"], found["missing"], found["imports"], found["undecided"]), ("passed", [], 6, 0))
        # A module that may bind any name (a star import from a module the reader cannot read, a module
        # __getattr__) is not said to lack one, and is not said to have it either: its names are counted apart
        # (review finding 5: "checked" means read), and the result does not say "passed" of them.
        opened = self.candidate("open", {"pkg/core.py": "from vendor_sdk_that_is_not_installed import *\n", "pkg/util.py": ""})
        found = carried_joins.check(PLAN, opened, self.original)
        self.assertEqual((found["status"], found["missing"], found["imports"], found["undecided"]), ("undecided", [], 2, 4))
        self.assertIn("undecided counts the names of modules that may bind a name in a way the reader does not follow", found["guards"])
        self.assertIn("with one of them the status is undecided, not passed", found["guards"])
        # A star import from a module of the tree is read: what that module binds is there, the rest is missing.
        # Before, every star import opened its module, and none of its names could be missing.
        read = self.candidate("star", {"pkg/core.py": "from ._impl import *\n", "pkg/util.py": "",
                                       "pkg/_impl.py": "LIMIT = 3\n\n\ndef run(value):\n    return value\n"})
        found = carried_joins.check(PLAN, read, self.original)
        self.assertEqual((found["status"], found["imports"], found["undecided"], sorted({item["name"] for item in found["missing"]})),
                         ("failed", 6, 0, ["helper"]))

    def test_only_what_the_rewrite_took_away_is_reported(self):
        # A name the original's module does not bind either was never there: no doing of the rewrite.
        original = self.tree("never", {**ORIGINAL, "pkg/vendor.py": VENDOR + "from pkg.core import never_there\n"})
        found = carried_joins.check(PLAN, self.candidate("c2", {"pkg/core.py": CORE, "pkg/util.py": ""}), original)
        self.assertEqual((found["status"], found["missing"]), ("passed", []))
        # Without the original's tree the name is held against the candidate alone.
        candidate = self.candidate("c3", {"pkg/core.py": CORE, "pkg/util.py": "",
                                          "pkg/vendor.py": VENDOR + "from pkg.core import never_there\n"})
        self.assertEqual([item["name"] for item in carried_joins.check(PLAN, candidate)["missing"]], ["never_there"])

    def test_a_manifest_that_keeps_no_python_file_has_nothing_to_check_and_an_unreadable_one_is_counted(self):
        self.assertIsNone(carried_joins.check({**PLAN, "manifest": {"carry": ["data/table.json"]}}, self.candidate()))
        self.assertIsNone(carried_joins.check({**PLAN, "manifest": {}}, self.candidate()))
        broken = self.candidate("broken", {"pkg/vendor.py": "def (:\n"})
        found = carried_joins.check(PLAN, broken, self.original)
        self.assertEqual((found["checked_files"], found["not_read"]), (1, 1))

    def test_an_author_is_told_the_misses_of_the_files_its_capabilities_own(self):
        found = carried_joins.check(PLAN, self.candidate(), self.original)
        told = carried_joins.for_author(PLAN, found, ["core"])
        self.assertEqual(told, [
            {"carried_file": "pkg/backend.py", "module": "pkg.core", "names": ["LIMIT", "helper"], "capabilities": ["core"]},
            {"carried_file": "pkg/vendor.py", "module": "pkg.core", "names": ["helper"], "capabilities": ["core"]}])
        # The module pkg.util was a file of a capability the selection left out: no call of this job writes
        # it, so no call is told to provide it, not even one for the whole selection (review finding 9: such a
        # call was told "provide a module at that module path"). The kept capability's own call hears nothing.
        self.assertEqual(carried_joins.for_author(PLAN, found, ["backend"]), [])
        everything = carried_joins.for_author(PLAN, found)
        self.assertEqual([(item["module"], item["names"], item["capabilities"]) for item in everything],
                         [("pkg.core", ["LIMIT", "helper"], ["core"]), ("pkg.core", ["helper"], ["core"])])
        self.assertEqual(carried_joins.for_author(PLAN, {"missing": []}), [])
        # The same names missing are the same digest, whatever else the report holds.
        self.assertEqual(carried_joins.digest(found), carried_joins.digest({"missing": list(found["missing"])}))
        self.assertNotEqual(carried_joins.digest(found), carried_joins.digest({"missing": found["missing"][:1]}))


class DefiniteTests(Case):
    """Only a definite miss is reported (review findings 4 and 5). A name the reader cannot rule out is counted as
    undecided; a name that is certainly gone is not hidden by the way the importing package spells its import."""

    FILES = {"pkg/__init__.py": "", "pkg/core.py": "def helper():\n    return 1\n", "pkg/user.py": "from pkg.core import helper\n"}
    ONE = {"manifest": {"carry": ["pkg/user.py"]}, "selection": {"kept": ["core", "user"]},
           "capabilities": [{"id": "core", "files": ["pkg/__init__.py", "pkg/core.py"]}, {"id": "user", "files": ["pkg/user.py"]}]}

    def found(self, name, core, original=True, **more):
        tree = self.tree(name, {**self.FILES, "pkg/core.py": core, **more.get("files", {})})
        base = self.tree(name + "-original", self.FILES) if original else None
        result = carried_joins.check(self.ONE, tree, base)
        return result["status"], result["imports"], result["undecided"], [item["name"] for item in result["missing"]]

    def test_a_name_the_candidate_may_bind_is_not_reported(self):
        # Each of these candidates binds helper, and `import pkg.user` works in it. Before, each was a miss: an
        # author call, and a gap that nothing could close.
        cases = {
            "a global in a function the module calls": "def _make():\n    global helper\n    helper = lambda: 1\n\n\n_make()\n",
            "a walrus in a module-level if": "if (helper := (lambda: 1)):\n    pass\n",
            "a capture of a match statement": "match (lambda: 1):\n    case helper:\n        pass\n",
        }
        for number, (label, core) in enumerate(cases.items()):
            with self.subTest(case=label):
                self.assertEqual(self.found("bound%d" % number, core), ("passed", 1, 0, []))
        # What the reader cannot follow is undecided: neither a miss nor a name it says it found.
        open_ways = {"vars()": "vars()['helper'] = lambda: 1\n", "exec": "exec('helper = lambda: 1')\n",
                     "sys.modules": "import sys\nsys.modules[__name__].__dict__['helper'] = lambda: 1\n",
                     "setattr": "import sys\nsetattr(sys.modules[__name__], 'helper', lambda: 1)\n",
                     "a module __getattr__": "def __getattr__(name):\n    return lambda: 1\n"}
        open_ways.update({
            "globals() written in a function": "def _install():\n    globals()['helper'] = lambda: 1\n\n\n_install()\n",
            "globals().update": "globals().update(helper=lambda: 1)\n",
            "a name for the module's names": "names = globals()\nnames['helper'] = lambda: 1\n",
            "a name for the module": "import sys\nthis = sys.modules[__name__]\nsetattr(this, 'helper', lambda: 1)\n",
            "an attribute of the module": "import sys\nsys.modules[__name__].helper = lambda: 1\n",
            "another object in the module's place": "import sys\nclass Lazy:\n    helper = 1\nsys.modules[__name__] = Lazy()\n",
            "the module's names handed to a call": "def fill(names):\n    names['helper'] = 1\n\n\nfill(globals())\n",
            "a __getattr__ that is assigned": "def make():\n    return lambda name: 1\n\n\n__getattr__ = make()\n",
            "a star import from a module that is open": "from pkg._lazy import *\n",
            "a star import from a module of another project": "from vendor_sdk import *\n"})
        lazy = {"pkg/_lazy.py": "def __getattr__(name):\n    return 1\n"}
        for number, (label, core) in enumerate(open_ways.items()):
            with self.subTest(case=label):
                # Not "passed": the result's own word for a check in which a name could not be decided.
                self.assertEqual(self.found("open%d" % number, core, files=lazy), ("undecided", 0, 1, []))

    def test_a_module_is_open_for_what_makes_names_and_never_for_a_word_in_its_text(self):
        # The re-review's finding 2. A module was open as soon as its text held one of eight words anywhere, and
        # a name that is gone then read "undecided" in a check that said "passed": no author was told, no gap,
        # and the delivery could be pushed. The first five are the reviewer's cases.
        words = {
            "import importlib.metadata (a version lookup)":
                "import importlib.metadata\nVERSION = importlib.metadata.version('x') if False else '1'\ndef read():\n    return 1\n",
            "a comment that says importlib": "# no importlib here\ndef read():\n    return 1\n",
            "a docstring that says __dict__": "def read():\n    \'\'\'never touches __dict__\'\'\'\n    return 1\n",
            "self.__dict__.update in a class": "class A:\n    def __init__(self, **kw):\n        self.__dict__.update(kw)\ndef read():\n    return 1\n",
            "setattr(obj, ...) in a function": "def read(o=None):\n    setattr(o, 'a', 1) if o else None\n    return 1\n",
            # And what only reads the module's names or the module, or writes somebody else's.
            "the module's names are read": ("import sys\nA = globals().get('helper')\nB = 'helper' in globals()\n"
                                            "C = getattr(sys.modules[__name__], 'helper', None)\nD = sorted(globals())\n"
                                            "E = sys.modules[__name__].__name__\nF = dict(**globals())\n"),
            "vars() in a function and locals() in a class": ("def f():\n    vars()['helper'] = 1\n\n\nclass K:\n    locals()['helper'] = 1\n\n\nf()\n"),
            "another module's object": "import sys\nimport json\nsetattr(sys.modules['json'], 'helper', 1)\nsetattr(json, 'helper', 1)\n",
            "a loader that registers other modules": ("import sys\ndef load(name, module):\n    sys.modules[name] = module\n"
                                                      "    sys.modules['pkg.alias'] = module\n"),
            "the module's names in a text": "NOTE = '%(__name__)s' % vars()\nMORE = f'{globals()}'\nBOTH = globals() | {}\n",
            "a string that says exec( and globals()": "NOTE = \"exec('x') and globals()['helper'] = 1 and sys.modules[__name__]\"\n",
            "a star import from a module of the tree that lacks it": "from pkg._plain import *\n",
        }
        plain = {"pkg/_plain.py": "def other():\n    return 1\n"}
        for number, (label, core) in enumerate(words.items()):
            with self.subTest(case=label):
                self.assertEqual(self.found("word%d" % number, core, files=plain), ("failed", 1, 0, ["helper"]))
        # A star import from a module of the tree gives what that module binds, also through a second one.
        chain = {"pkg/_plain.py": "from pkg._deep import *\n", "pkg/_deep.py": "def helper():\n    return 1\n"}
        self.assertEqual(self.found("chain", "from pkg._plain import *\n", files=chain), ("passed", 1, 0, []))
        # Two modules that take every name from each other end the reading, undecided.
        circle = {"pkg/_plain.py": "from pkg.core import *\n"}
        self.assertEqual(self.found("circle", "from pkg._plain import *\n", files=circle), ("undecided", 0, 1, []))

    def test_a_name_that_is_certainly_gone_is_reported_whatever_stands_in_the_module(self):
        # A class with a __getattr__ of its own, a name bound only for the type checker, and a name deleted
        # again open no module and bind nothing: before, the first hid the miss and the other two counted as bound.
        gone = {"a class with __getattr__": "class Box:\n    def __getattr__(self, name):\n        return 1\n",
                "bound under TYPE_CHECKING": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    def helper(): ...\n",
                "deleted again": "def helper():\n    return 1\n\n\ndel helper\n"}
        for number, (label, core) in enumerate(gone.items()):
            with self.subTest(case=label):
                self.assertEqual(self.found("gone%d" % number, core), ("failed", 1, 0, ["helper"]))

    def test_a_submodule_is_looked_for_as_a_module_and_not_as_a_name_its_importer_binds(self):
        # A kept package __init__ that says ``from . import core`` bound core by that very statement, so the
        # check of it passed with no pkg/core.py in the candidate; the same through ``from pkg import core``,
        # and through a rewritten __init__ that says it for a kept sibling.
        files = {"pkg/__init__.py": "from . import core\n", "pkg/core.py": "X = 1\n", "pkg/user.py": "from pkg import core\n"}
        for label, carry, init in (("a kept __init__, relative", ["pkg/__init__.py"], "from . import core\n"),
                                   ("a kept __init__, absolute", ["pkg/__init__.py"], "from pkg import core\n"),
                                   ("a rewritten __init__ and a kept sibling", ["pkg/user.py"], "from . import core\n")):
            with self.subTest(case=label):
                plan = {"manifest": {"carry": carry}, "selection": {"kept": ["all"]},
                        "capabilities": [{"id": "all", "files": sorted(files)}]}
                original = self.tree(label.replace(" ", "-") + "-o", {**files, "pkg/__init__.py": init})
                without = self.tree(label.replace(" ", "-") + "-c", {name: text for name, text in {**files, "pkg/__init__.py": init}.items()
                                                                     if name != "pkg/core.py"})
                found = carried_joins.check(plan, without, original)
                self.assertEqual((found["status"], [(item["module"], item["name"]) for item in found["missing"]]),
                                 ("failed", [("pkg", "core")]))
                self.assertEqual(carried_joins.check(plan, original, original)["status"], "passed")
        # A name the package takes from another module of its own is taken to be there (not followed further).
        plan = {"manifest": {"carry": ["pkg/user.py"]}, "selection": {"kept": ["all"]},
                "capabilities": [{"id": "all", "files": ["pkg/__init__.py", "pkg/user.py", "pkg/other.py"]}]}
        moved = {"pkg/__init__.py": "from .other import tool\n", "pkg/other.py": "tool = 1\n", "pkg/user.py": "from pkg import tool\n"}
        self.assertEqual(carried_joins.check(plan, self.tree("moved", moved), self.tree("moved-o", moved))["status"], "passed")

    def test_the_layout_of_the_candidate_is_read_as_the_originals_is(self):
        # A package without an __init__ is a package all the same (also where the original's tree is gone); a module
        # that became a directory of modules is there for ``from pkg import core``; a module a built extension
        # stands for is undecided; and packaging an author wrote another way does not move every module.
        self.assertEqual(self.found("namespace", "def helper():\n    return 1\n", original=False,
                                    files={"pkg/__init__.py": None, "pkg/user.py": "from pkg import core\n"})[:1], ("passed",))
        split = {"pkg/__init__.py": "", "pkg/core/part.py": "X = 1\n", "pkg/user.py": "from pkg import core\n"}
        plan = {**self.ONE}
        self.assertEqual(carried_joins.check(plan, self.tree("split", split), self.tree("split-o", {**self.FILES, "pkg/user.py": "from pkg import core\n"}))["status"], "passed")
        user = {"pkg/__init__.py": "", "pkg/user.py": "from pkg.core import helper\n"}
        base = self.tree("built-o", self.FILES)

        def stands(name, recipes=False):
            found = carried_joins.check(plan, self.tree("built-" + name.replace(".", "-") + str(recipes), {**user, "pkg/" + name: "x\n"}),
                                        base, recipes=recipes)
            return found["status"], found["imports"], found["undecided"], [item["name"] for item in found["missing"]]

        # A built extension stands in for the module; a source that a recipe can build does where the owner
        # declared recipes. Before (the re-review's MINOR 11) any file with the module's stem did: an author who
        # removed pkg/core.py and left core.md, core.json or core.pyi made "the module is gone" undecided.
        for name in ("core.so", "core.cpython-311-x86_64-linux-gnu.so", "core.pyd"):
            self.assertEqual(stands(name), ("undecided", 0, 1, []), name)
        for name in ("core.c", "core.pyx"):
            self.assertEqual((stands(name, recipes=True), stands(name)), (("undecided", 0, 1, []), ("failed", 1, 0, ["helper"])), name)
        for name in ("core.md", "core.json", "core.pyi", "core.txt"):
            self.assertEqual(stands(name, recipes=True), ("failed", 1, 0, ["helper"]), name)
        # The original says package_dir={"": "lib"} literally; the author's setup.py computes it. Before, every
        # absolute import of every kept file below lib/ was "missing".
        lib = {"lib/pkg/__init__.py": "", "lib/pkg/core.py": "def helper():\n    return 1\n", "lib/pkg/user.py": "from pkg.core import helper\n"}
        plan = {"manifest": {"carry": ["lib/pkg/user.py"]}, "selection": {"kept": ["all"]}, "capabilities": [{"id": "all", "files": sorted(lib)}]}
        original = self.tree("lib-o", {**lib, "setup.py": "from setuptools import setup\nsetup(name='pkg', package_dir={'': 'lib'})\n"})
        candidate = self.tree("lib-c", {**lib, "setup.py": "from setuptools import setup\nWHERE = 'l' + 'ib'\nsetup(name='pkg', package_dir={'': WHERE})\n"})
        self.assertEqual(carried_joins.check(plan, candidate, original)["status"], "passed")
        gone = self.tree("lib-g", {**lib, "lib/pkg/core.py": "X = 1\n", "setup.py": "from setuptools import setup\nsetup(name='pkg', package_dir={'': 'l' + 'ib'})\n"})
        self.assertEqual([item["name"] for item in carried_joins.check(plan, gone, original)["missing"]], ["helper"])


class CompileOptionsTests(Case):
    SETUP = ("from setuptools import Extension, setup\nsetup(ext_modules=[Extension('pkg._op', ['ext/op.cu'],\n"
             "    extra_compile_args=[%s])])\n")

    def test_the_option_marks_of_the_build_definitions_are_held_against_the_originals(self):
        plan = {**PLAN, "manifest": {"carry": ["ext/op.cu"]}}
        original = self.tree("built", {"setup.py": self.SETUP % "'-O3', '-DENABLE_BF16', '--use_fast_math'", "ext/op.cu": "// kernel\n"})
        same = self.tree("same", {"setup.py": "FLAGS = ['--use_fast_math', '-DENABLE_BF16', '-O3']\n", "ext/op.cu": "// kernel\n"})
        found = carried_joins.compile_options(plan, same, original)
        self.assertEqual((found["status"], found["only_in_original"], found["only_in_delivery"], found["build_files"]),
                         ("same", [], [], {"original": 1, "delivery": 1, "compared": 1}))
        changed = self.tree("changed", {"setup.py": self.SETUP % "'-O2'", "ext/op.cu": "// kernel\n",
                                        "cmake/flags.cmake": "set(CMAKE_BUILD_TYPE Debug)\n"})
        found = carried_joins.compile_options(plan, changed, original)
        # Only the build definitions both trees hold at the same path are compared (review finding 7): the
        # delivery's new cmake file is none, and neither is a build file of the original that the selection
        # left out, whose options were all "only in the original" before.
        self.assertEqual((found["status"], found["only_in_original"], found["only_in_delivery"], found["build_files"]),
                         ("differ", ["--use_fast_math", "-DENABLE_BF16", "-O3"], ["-O2"],
                          {"original": 1, "delivery": 2, "compared": 1}))
        self.assertIn("does not see a build file one tree alone has, the list of sources", found["note"])
        self.assertTrue(found["note"].startswith("A hint and no gap."))
        wider = self.tree("wider", {"setup.py": self.SETUP % "'-O3', '-DENABLE_BF16', '--use_fast_math'", "ext/op.cu": "// kernel\n",
                                    "docs/Makefile": "CFLAGS = -O0 -DDOCS\n", "projects/Panoptic-DeepLab/setup.py": "x = 1\n"})
        self.assertEqual(carried_joins.compile_options(plan, same, wider)["status"], "same")
        # A define is a word of its own: the name of a directory in a path is none.
        named = self.tree("named", {"setup.py": "SOURCES = ['projects/Panoptic-DeepLab/op.cu']\n", "ext/op.cu": "// kernel\n"})
        self.assertEqual(carried_joins.compile_options(plan, named, named)["only_in_original"], [])
        self.assertEqual(carried_joins._marks(named, ["setup.py"]), set())
        self.assertIsNone(carried_joins.compile_options(plan, self.tree("none", {"ext/op.cu": "// kernel\n"}), original))
        # Only for a job that keeps a source a compiler reads, and only with the original's tree to hold it against.
        self.assertIsNone(carried_joins.compile_options(PLAN, changed, original))
        self.assertIsNone(carried_joins.compile_options(plan, changed, None))

class PythonRecordTests(Case):
    def test_a_job_that_keeps_only_python_files_has_the_record_it_had_key_for_key(self):
        # Pinned before the node reading came: the record of the all-Python fixture, whole.
        found = carried_joins.check(PLAN, self.candidate(), self.original)
        self.assertEqual(found, {
            "checked_files": 2, "imports": 6, "undecided": 0, "omitted": 0, "not_read": 0, "status": "failed",
            "guards": carried_joins.GUARDS, "missing": [
                {"carried_file": "pkg/backend.py", "imports_from": "pkg/core.py", "module": "pkg.core", "name": "LIMIT"},
                {"carried_file": "pkg/backend.py", "imports_from": "pkg/core.py", "module": "pkg.core", "name": "helper"},
                {"carried_file": "pkg/backend.py", "imports_from": "pkg/util.py", "module": "pkg.util", "name": None,
                 "left_out": True},
                {"carried_file": "pkg/vendor.py", "imports_from": "pkg/core.py", "module": "pkg.core", "name": "helper"}]})


# A TypeScript project: a kept backend and a kept declaration file, beside code an author rewrites.
NODE_BACKEND = ('import Engine, { run, LIMIT } from "./core.js";\nimport type { Opts } from "./core";\n'
                'import { helper } from "./index";\nimport * as legacy from "./legacy.cjs";\nimport "./side";\n'
                'import { z } from "zod";\nconst late = () => import("./lazy");\nexport const go = () => run(LIMIT);\n')
NODE_ORIGINAL = {
    "src/core.ts": ("export function run(v: number) { return v; }\nexport const LIMIT = 3;\n"
                    "export interface Opts { a: number }\nexport default class Engine {}\n"),
    "src/index.ts": 'export * from "./core";\nexport { helper } from "./util";\n',
    "src/util.ts": "export function helper() { return 1; }\n",
    "src/legacy.cjs": "module.exports = { old: 1 };\n",
    "src/side.ts": "console.log(1);\n",
    "src/lazy.ts": "export const x = 1;\n",
    "src/backend.ts": NODE_BACKEND,
    "src/types.d.ts": 'import type { Opts } from "./core";\nexport declare function make(o: Opts): void;\n',
    "native/op.go": "package native\n"}
NODE_PLAN = {"manifest": {"carry": ["src/backend.ts", "src/types.d.ts", "native/op.go"]}, "selection": {"kept": ["core", "backend"]},
             "capabilities": [{"id": "core", "files": ["src/core.ts", "src/index.ts", "src/util.ts", "src/legacy.cjs",
                                                       "src/side.ts", "src/lazy.ts"]},
                              {"id": "backend", "files": ["src/backend.ts", "src/types.d.ts", "native/op.go"]}]}


class NodeCase(Case):
    def node(self, name, changed=None, original=None):
        """A candidate of NODE_PLAN: the original's files with ``changed`` (None: the file is not there)."""
        files = {**(original or NODE_ORIGINAL), **(changed or {})}
        return self.tree(name, {path: text for path, text in files.items() if text is not None})


class NodeTests(NodeCase):

    def test_every_name_a_kept_typescript_file_imports_from_rewritten_files_is_looked_for(self):
        # Before: a kept .ts file was not read, and a job that kept no Python file had no record at all.
        original = self.node("node-original")
        candidate = self.node("node-candidate", {
            "src/core.ts": "export function run(v: number) { return v; }\nexport default class Engine {}\n",
            "src/util.ts": "export function assist() { return 1; }\n", "src/side.ts": None})
        found = carried_joins.check(NODE_PLAN, candidate, original)
        self.assertEqual(found["missing"], [
            {"carried_file": "src/backend.ts", "imports_from": "src/core.ts", "module": "src/core.ts", "name": "LIMIT"},
            {"carried_file": "src/backend.ts", "imports_from": "src/core.ts", "module": "src/core.ts", "name": "Opts",
             "type_only": True},
            # Through the barrel's re-export to the file that no longer has it.
            {"carried_file": "src/backend.ts", "imports_from": "src/index.ts", "module": "src/index.ts", "name": "helper"},
            {"carried_file": "src/backend.ts", "imports_from": "src/side.ts", "module": "src/side.ts", "name": None},
            {"carried_file": "src/types.d.ts", "imports_from": "src/core.ts", "module": "src/core.ts", "name": "Opts",
             "type_only": True}])
        # Decided: Engine, run, LIMIT, Opts, helper, the side-effect import, the declaration's Opts. Undecided: the
        # namespace import of a CommonJS module. Not counted: the package, import() at run time.
        self.assertEqual({key: found[key] for key in ("checked_files", "imports", "undecided", "omitted", "not_read", "status")},
                         {"checked_files": 2, "imports": 7, "undecided": 1, "omitted": 0, "not_read": 0, "status": "failed"})
        self.assertEqual(found["by_ecosystem"], {"node": {"checked_files": 2, "imports": 7, "undecided": 1, "not_read": 0,
                                                          "type_only": 2, "incomplete": 0, "missing": 5}})
        # A kept source of a language neither reader knows is named, not passed over.
        self.assertEqual(found["not_compared"], {"files": 1, "listed": ["native/op.go"]})
        self.assertIn("ES-module reader", found["guards"])
        # The author of the rewritten file is told, by file.
        self.assertEqual([(item["module"], item["names"]) for item in carried_joins.for_author(NODE_PLAN, found, ["core"])],
                         [("src/core.ts", ["LIMIT", "Opts"]), ("src/index.ts", ["helper"]), ("src/side.ts", []),
                          ("src/core.ts", ["Opts"])])

    def test_a_candidate_that_exports_the_names_another_way_passes(self):
        kept = NODE_BACKEND.replace('import * as legacy from "./legacy.cjs";\n', "").replace('"./core.js"', '"./core"')
        original = self.node("pass-original", {"src/legacy.cjs": None, "src/backend.ts": kept})
        # The core moved into a directory (the same specifier names its index: "./core.js" would not), a name
        # comes through export *,
        # one through a list, the default through a re-export.
        candidate = self.node("pass", {
            "src/core.ts": None, "src/legacy.cjs": None, "src/backend.ts": kept,
            "src/core/index.ts": ('export * from "./impl";\nexport { default } from "./engine";\n'
                                  "const LIMIT = 3;\nexport { LIMIT };\nexport type Opts = { a: number };\n"),
            "src/core/impl.ts": "export const run = (v: number) => v;\n",
            "src/core/engine.ts": "export default class Engine {}\n", "src/side.ts": ""})
        found = carried_joins.check(NODE_PLAN, candidate, original)
        self.assertEqual((found["status"], found["missing"], found["imports"], found["undecided"]), ("passed", [], 7, 0))

    def test_what_the_reader_cannot_decide_is_undecided_never_passed(self):
        cases = {
            "export * from a package": 'export * from "some-package";\nexport default class Engine {}\n',
            "a file not read to its end": "export default class Engine {}\nconst s = `never closed\nexport const run = 1;\n",
            "module.exports given a value": "module.exports = make();\n"}
        kept = 'import { run } from "./core";\n'
        original = self.node("open-original", {"src/backend.ts": kept})
        for number, (label, core) in enumerate(cases.items()):
            with self.subTest(case=label):
                found = carried_joins.check(NODE_PLAN, self.node("open%d" % number, {"src/core.ts": core, "src/backend.ts": kept}),
                                            original)
                # run of the backend, and Opts of the kept declaration file.
                self.assertEqual((found["status"], found["missing"], found["undecided"]), ("undecided", [], 2))
        # A kept file the reader cannot read to its end may import more than it lists: not passed.
        cut = kept + "const s = 'never closed\n"
        found = carried_joins.check(NODE_PLAN, self.node("cut", {"src/backend.ts": cut}), self.node("cut-original", {"src/backend.ts": cut}))
        self.assertEqual((found["status"], found["imports"], found["by_ecosystem"]["node"]["incomplete"]), ("undecided", 2, 1))

    def test_only_what_the_rewrite_took_away_is_reported_and_without_the_original_the_plans_files_are_the_project(self):
        # The original's core never exported never_there: no doing of the rewrite.
        kept = 'import { run, never_there } from "./core";\n'
        original = self.node("never-original", {"src/backend.ts": kept})
        found = carried_joins.check(NODE_PLAN, self.node("never", {"src/backend.ts": kept}), original)
        self.assertEqual((found["status"], found["missing"]), ("passed", []))
        # Without the original's tree, the plan's files say what is the project's, and the candidate alone decides.
        found = carried_joins.check(NODE_PLAN, self.node("never-alone", {"src/backend.ts": kept}))
        self.assertEqual([item["name"] for item in found["missing"]], ["never_there"])

    def test_a_job_that_keeps_only_source_of_another_language_says_not_checked(self):
        plan = {**NODE_PLAN, "manifest": {"carry": ["native/op.go", "native/op.c", "data/table.json"]}}
        found = carried_joins.check(plan, self.node("other"), self.node("other-original"))
        self.assertEqual((found["status"], found["checked_files"], found["missing"], found["not_compared"]),
                         ("not_checked", 0, [], {"files": 2, "listed": ["native/op.c", "native/op.go"]}))
        self.assertNotIn("by_ecosystem", found)
        # Beside kept Python files, Python's record stays as it was and names what was not compared.
        mixed = {**PLAN, "manifest": {"carry": ["pkg/backend.py", "pkg/vendor.py", "native/op.rs"]}}
        found = carried_joins.check(mixed, self.candidate(), self.original)
        python = carried_joins.check(PLAN, self.candidate("again"), self.original)
        self.assertEqual(found, {**python, "not_compared": {"files": 1, "listed": ["native/op.rs"]}})


SMALL_PLAN = {"manifest": {"carry": ["src/k.ts"]}, "selection": {"kept": ["core", "kept"]},
              "capabilities": [{"id": "core", "files": ["src/a.ts", "src/c.ts"]}, {"id": "kept", "files": ["src/k.ts"]}]}


class ValueTests(Case):
    """A value import needs a value (review finding M1): an author must not satisfy it with a type or a declaration."""

    A = "export function foo() { return 1; }\nexport class Foo {}\nexport class C {}\n"

    def found(self, name, kept, candidate, original=None):
        before = {"src/k.ts": kept, "src/a.ts": original or self.A, "src/c.ts": "export class C {}\n"}
        after = {**before, **candidate}
        return carried_joins.check(SMALL_PLAN, self.tree(name, {path: text for path, text in after.items() if text is not None}),
                                   self.tree(name + "-original", before))

    def test_a_value_import_that_the_candidate_gives_only_as_a_type_or_a_declaration_is_missing_where_it_is_called(self):
        call_foo, new_foo, new_c = ('import { foo } from "./a";\nfoo();\n', 'import { Foo } from "./a";\nnew Foo();\n',
                                    'import { C } from "./a";\nnew C();\n')
        cases = {"a .d.ts that replaced the .ts": (call_foo, {"src/a.ts": None, "src/a.d.ts": "export declare function foo(): number;\n"}),
                 "declare in a .ts": (call_foo, {"src/a.ts": "export declare function foo(): number;\n"}),
                 "a signature without a body": (call_foo, {"src/a.ts": "export function foo(): number;\n"}),
                 "an interface": (new_foo, {"src/a.ts": "export interface Foo {}\n"}),
                 "export type from": (new_c, {"src/a.ts": 'export type { C } from "./c";\n'})}
        for number, (label, (kept, candidate)) in enumerate(cases.items()):
            with self.subTest(case=label):
                found = self.found("value%d" % number, kept, candidate)
                self.assertEqual((found["status"], [item["name"] for item in found["missing"]]), ("failed", [kept.split()[2]]))

    def test_where_the_reader_cannot_tell_a_value_use_it_is_undecided_and_a_type_import_is_satisfied_by_a_type(self):
        # Imported without `type`, used where the reader does not see whether as a value: the original gave a value, so
        # a type in its place is missing (second review, finding 4); without the original's tree it is undecided.
        found = self.found("unseen", 'import { Foo } from "./a";\nlet x: Foo | undefined;\n', {"src/a.ts": "export interface Foo {}\n"})
        self.assertEqual((found["status"], [item["name"] for item in found["missing"]]), ("failed", ["Foo"]))
        alone = carried_joins.check(SMALL_PLAN, self.tree("unseen-alone", {
            "src/k.ts": 'import { Foo } from "./a";\nlet x: Foo | undefined;\n', "src/a.ts": "export interface Foo {}\n"}))
        self.assertEqual((alone["status"], alone["missing"], alone["undecided"]), ("undecided", [], 1))
        # A type-only import, or a name the original gave as a type too: a type is all it needs.
        typed = self.found("typed", 'import type { Foo } from "./a";\nlet x: Foo | undefined;\n', {"src/a.ts": "export interface Foo {}\n"})
        self.assertEqual((typed["status"], typed["imports"]), ("passed", 1))
        same = self.found("same", 'import { Foo } from "./a";\nnew Foo();\n', {}, original="export interface Foo {}\n")
        self.assertEqual(same["status"], "passed")
        # A .d.ts beside the JavaScript file it describes may stand for its values: undecided.
        beside = self.found("beside", 'import { foo } from "./a.js";\nfoo();\n',
                            {"src/a.ts": None, "src/a.d.ts": "export declare function foo(): number;\n", "src/a.js": "export function foo() {}\n"})
        self.assertEqual((beside["status"], beside["missing"]), ("undecided", []))

    def test_a_value_the_original_gave_and_the_candidate_only_declares_is_missing_whatever_the_use(self):
        # Second review, finding 4: only a call or new was closed; every other value use came out undecided.
        values = ("export function foo(x: number) { return x; }\nexport const CFG = { timeout: 1 };\n"
                  "export class Base {}\n")
        cases = {"a callback": ('import { foo } from "./a";\n[1].map(foo);\n', "export declare function foo(x: number): number;\n"),
                 "a property read": ('import { CFG } from "./a";\nconst t = CFG.timeout;\n', "export declare const CFG: { timeout: number };\n"),
                 "an interface read": ('import { CFG } from "./a";\nconst t = CFG.timeout;\n', "export interface CFG { timeout: number }\n"),
                 "a spread": ('import { CFG } from "./a";\nconst c = { ...CFG };\n', "export declare const CFG: any;\n"),
                 "extends": ('import { Base } from "./a";\nclass K extends Base {}\n', "export interface Base {}\n"),
                 "instanceof": ('import { Base } from "./a";\nconst b = (x: unknown) => x instanceof Base;\n',
                                "export declare class Base {}\n"),
                 "a namespace member": ('import * as ns from "./a";\nconst t = ns.CFG.timeout;\n', "export declare const CFG: any;\n")}
        for number, (label, (kept, candidate)) in enumerate(cases.items()):
            with self.subTest(case=label):
                found = self.found("use%d" % number, kept, {"src/a.ts": candidate}, original=values)
                name = {"a callback": "foo", "extends": "Base", "instanceof": "Base"}.get(label, "CFG")
                self.assertEqual((found["status"], [item["name"] for item in found["missing"]]), ("failed", [name]))
        # A type-only import is satisfied by the declaration.
        typed = self.found("use-typed", 'import { type CFG } from "./a";\nlet c: CFG;\n', {"src/a.ts": "export interface CFG {}\n"},
                           original=values)
        self.assertEqual(typed["status"], "passed")


    def test_the_members_a_kept_file_takes_of_a_namespace_are_names_it_imports(self):
        # Review finding W3: ns.foo was never looked for, and a candidate without foo passed.
        gone = {"src/a.ts": "export class Foo {}\nexport class C {}\n"}
        for number, kept in enumerate(['import * as ns from "./a";\nns.foo();\n', 'import a = require("./a");\nconst v = a?.foo;\n']):
            with self.subTest(kept=kept):
                found = self.found("members%d" % number, kept, gone)
                self.assertEqual((found["status"], [item["name"] for item in found["missing"]]), ("failed", ["foo"]))
                self.assertEqual(self.found("kept%d" % number, kept, {})["status"], "passed")
        # A namespace handed on as a whole: what is taken of it is not seen, so it is undecided, never passed.
        found = self.found("handed", 'import * as ns from "./a";\nregister(ns);\nns.foo();\n', {})
        self.assertEqual((found["status"], found["imports"], found["undecided"]), ("undecided", 1, 1))
        self.assertIn("checked by the members the kept file takes of it", found["guards"])


    def test_a_declaration_exported_by_its_own_statement_or_an_imported_type_exported_again_is_no_value(self):
        # Third review, finding 1: the binding an export statement names decides, not the export's own line.
        foo = 'import { foo } from "./a";\nfoo();\n'
        cases = {"declare, then export { foo }": (foo, "export function foo() {}\n",
                                                  {"src/a.ts": "declare const foo: () => void;\nexport { foo };\n"}, "foo"),
                 "declare, then export default": ('import A from "./a";\nA();\n', "export default function A() {}\n",
                                                  {"src/a.ts": "declare const _d: () => void;\nexport default _d;\n"}, "default"),
                 "an interface imported and exported again": (
                     foo, "export function foo() {}\n",
                     {"src/a.ts": 'import { foo } from "./c";\nexport { foo };\n', "src/c.ts": "export interface foo {}\n"}, "foo")}
        for number, (label, (kept, original, candidate, name)) in enumerate(cases.items()):
            with self.subTest(case=label):
                found = self.found("bound%d" % number, kept, candidate, original=original)
                self.assertEqual((found["status"], [item["name"] for item in found["missing"]]), ("failed", [name]))
        # Finding 5, as ruled: the guards say why a class used only as a type, imported without type, is missing.
        self.assertIn("the candidate must keep a value of that name or the kept file's import must say type", found["guards"])
        # The controls: a value bound and exported by another statement, and one imported and exported again.
        for number, candidate in enumerate([{"src/a.ts": "const foo = () => 1;\nexport { foo };\n"},
                                            {"src/a.ts": 'import { foo } from "./c";\nexport { foo };\n',
                                             "src/c.ts": "export function foo() {}\n"}]):
            with self.subTest(control=number):
                self.assertEqual(self.found("value%d" % number, foo, candidate, original="export function foo() {}\n")["status"],
                                 "passed")

    def test_the_members_a_kept_file_takes_of_a_required_module_are_names_it_imports(self):
        # Second review, finding 5: const m = require("./a"); m.foo() passed with foo gone.
        kept = 'const m = require("./a");\nm.foo(1);\n'
        found = self.found("required", kept, {"src/a.ts": "export class Foo {}\nexport class C {}\n"})
        self.assertEqual((found["status"], [item["name"] for item in found["missing"]]), ("failed", ["foo"]))
        self.assertEqual(self.found("required-kept", kept, {})["status"], "passed")
        # Destructured, or not bound to a name: only the file is checked, and the guards say so.
        for number, other in enumerate(['const { foo } = require("./a");\nfoo();\n', 'require("./a").foo();\n']):
            with self.subTest(kept=other):
                found = self.found("unbound%d" % number, other, {"src/a.ts": "export class Foo {}\n"})
                self.assertEqual((found["status"], found["imports"]), ("passed", 1))
        self.assertIn("a require bound to no name (only its file is checked)", found["guards"])

    def test_a_name_two_export_stars_give_from_two_places_is_undecided_and_one_the_barrel_exports_itself_is_there(self):
        kept = 'import { foo } from "./a";\nfoo();\n'
        both = {"src/a.ts": 'export * from "./b";\nexport * from "./c";\n', "src/b.ts": "export function foo() {}\n",
                "src/c.ts": "export function foo() {}\n"}
        found = self.found("ambiguous", kept, both)
        self.assertEqual((found["status"], found["missing"], found["undecided"]), ("undecided", [], 1))
        # Two paths to one declaration (a diamond) are one place; a name the barrel exports itself hides the stars.
        diamond = {**both, "src/c.ts": 'export * from "./b";\n'}
        self.assertEqual(self.found("diamond", kept, diamond)["status"], "passed")
        shadow = {**both, "src/a.ts": both["src/a.ts"] + "export function foo() {}\n"}
        self.assertEqual(self.found("shadow", kept, shadow)["status"], "passed")

    def test_a_re_export_through_a_file_that_is_gone_is_missing(self):
        # Review finding W4: the barrel's line is still there, the file it names is not.
        found = self.found("through", 'import { C } from "./a";\nnew C();\n',
                           {"src/a.ts": 'export { C } from "./c";\n', "src/c.ts": None}, original='export { C } from "./c";\n')
        self.assertEqual((found["status"], [item["name"] for item in found["missing"]]), ("failed", ["C"]))

    def test_a_name_imported_as_a_type_and_as_a_value_is_missing_as_a_value(self):
        found = self.found("twice", 'import { foo } from "./a";\nimport type { foo as f } from "./a";\nfoo();\n',
                           {"src/a.ts": "export class Foo {}\nexport class C {}\n"})
        self.assertEqual(found["missing"], [{"carried_file": "src/k.ts", "imports_from": "src/a.ts", "module": "src/a.ts",
                                             "name": "foo"}])

    def test_a_file_is_read_once_across_checks_while_it_does_not_change(self):
        # The mainline asks before every decision: the same files are not read again.
        from unittest import mock

        from nanolize import es_modules
        candidate = self.tree("once", {"src/k.ts": 'import { foo } from "./a";\nfoo();\n', "src/a.ts": self.A,
                                       "src/c.ts": "export class C {}\n"})
        carried_joins.check(SMALL_PLAN, candidate)
        with mock.patch.object(es_modules, "read", side_effect=AssertionError("read again")):
            self.assertEqual(carried_joins.check(SMALL_PLAN, candidate)["status"], "passed")
        (candidate / "src/a.ts").write_text("export class Foo {}\n")
        self.assertEqual(carried_joins.check(SMALL_PLAN, candidate)["missing"][0]["name"], "foo")
        # Second review, finding 6: a rewrite of the same size within the same second (times with whole seconds) is
        # read again: the cache is keyed by the bytes.
        import os
        (candidate / "src/a.ts").write_text(self.A)
        self.assertEqual(carried_joins.check(SMALL_PLAN, candidate)["status"], "passed")
        before = (candidate / "src/a.ts").stat()
        (candidate / "src/a.ts").write_text(self.A.replace("function foo", "function bar"))
        os.utime(candidate / "src/a.ts", ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(carried_joins.check(SMALL_PLAN, candidate)["missing"][0]["name"], "foo")


class DeliveredTests(NodeCase):
    """What a delivery's result and its event say (job_tools.joins.delivered), without a job."""

    def delivered(self, plan, worktree_files, name, original=None):
        """joins.delivered of a job whose worktree is the original (NODE_ORIGINAL, or ``original``: {path: text})
        with ``worktree_files``: (its record, the event's words)."""
        from unittest import mock

        from nanolize.job_tools import joins
        job = self.base / name
        self.node(name + "/worktree", worktree_files, original)
        result, said = {}, []
        with mock.patch.object(joins.ex, "_event", lambda job_dir, stage, words, **_: said.append(words)):
            joins.delivered({"root": str(self.node(name + "-original", None, original))}, job, plan, result)
        return result.get("carried_joins"), said

    def test_a_type_only_import_of_a_file_the_selection_leaves_out_is_no_gap_and_is_named_apart(self):
        # The hosted job on a TypeScript repository: kept modules that its vitest configuration loads import types of
        # files of capabilities the selection leaves out. Those files are in no edition; nothing needs them at run time.
        original = {"src/k.ts": 'import type { T } from "./a";\nimport { type U } from "./a";\nexport const k = 1;\n',
                    "src/a.ts": "export interface T {}\nexport interface U {}\nexport function foo() {}\n"}
        left_out = {**SMALL_PLAN, "selection": {"kept": ["kept"]}}
        read, said = self.delivered(left_out, {"src/a.ts": None}, "absent", original)
        self.assertEqual((read["status"], read["missing"], read["type_only_absent"]),
                         ("passed", [], {"files": 1, "imports": 2, "listed": [
                             {"carried_file": "src/k.ts", "imports_from": "src/a.ts"},
                             {"carried_file": "src/k.ts", "imports_from": "src/a.ts"}]}))
        self.assertIn("The edition's kept files name 2 types of 1 file that is not in this edition (their capabilities are "
                      "left out), by type-only imports: nothing needs them at run time and they are no gap, but the edition "
                      "does not type-check as a whole.", said[0])
        # A value import of a file that is not in the edition stays missing.
        value = {**original, "src/k.ts": 'import { foo } from "./a";\nfoo();\n'}
        read, _ = self.delivered(left_out, {"src/a.ts": None}, "absent-value", value)
        self.assertEqual((read["status"], read["missing"], "type_only_absent" in read),
                         ("failed", [{"carried_file": "src/k.ts", "imports_from": "src/a.ts", "name": None, "left_out": True}],
                          False))
        # A type-only import of a file an author rewrote, which no longer exports the type, is missing as before.
        read, _ = self.delivered(SMALL_PLAN, {"src/a.ts": "export function foo() {}\nexport interface U {}\n"}, "absent-rewritten",
                                 original)
        self.assertEqual((read["status"], read["missing"]),
                         ("failed", [{"carried_file": "src/k.ts", "imports_from": "src/a.ts", "name": "T", "type_only": True}]))

    def test_a_python_project_says_what_it_said_and_counts_only_kept_source_of_a_language_that_imports(self):
        # Review finding W6: a kept shell script or stylesheet is no source with imports; a kept .go file is counted,
        # and the event of a Python project says what it said before. .vue and .svelte files are counted.
        plain, said = self.delivered(PLAN, {"pkg/core.py": "def run(value):\n    return value\n"}, "py", ORIGINAL)
        scripts = {**PLAN, "manifest": {"carry": ["pkg/backend.py", "pkg/vendor.py", "scripts/run.sh", "web/app.css"]}}
        self.assertEqual(self.delivered(scripts, {"pkg/core.py": "def run(value):\n    return value\n"}, "sh", ORIGINAL),
                         (plain, said))
        go = {**PLAN, "manifest": {"carry": ["pkg/backend.py", "pkg/vendor.py", "native/op.go"]}}
        read, words = self.delivered(go, {"pkg/core.py": "def run(value):\n    return value\n"}, "go", ORIGINAL)
        self.assertEqual((read, words), ({**plain, "not_compared": {"files": 1, "listed": ["native/op.go"]}}, said))
        self.assertEqual(carried_joins._other_files(["a.vue", "b.svelte", "c.astro", "d.sh", "e.css", "f.json", "g.rs"]),
                         ["a.vue", "b.svelte", "c.astro", "g.rs"])

    def test_the_mixed_sentence_says_which_misses_are_the_selections_doing(self):
        plan = {**NODE_PLAN, "selection": {"kept": ["backend"]}}  # core is left out: no author writes it
        read, said = self.delivered(plan, {"src/core.ts": "export default class Engine {}\nexport const run = 1;\n"}, "out")
        self.assertIn("3 are missing, so the kept code that imports them fails where it is imported, and the delivery says so "
                      "as a gap (3 of them from a capability the selection leaves out, which no author writes).", said[0])

    def test_the_event_names_what_was_read_by_ecosystem_and_what_was_not_compared(self):
        read, said = self.delivered(NODE_PLAN, {"src/core.ts": "export default class Engine {}\nexport const run = 1;\n"}, "mixed")
        self.assertEqual((read["status"], read["missing_total"], read["not_compared"]),
                         ("failed", 3, {"files": 1, "listed": ["native/op.go"]}))
        self.assertIn({"carried_file": "src/types.d.ts", "imports_from": "src/core.ts", "name": "Opts", "type_only": True},
                      read["missing"])
        self.assertEqual(read["by_ecosystem"]["node"]["checked_files"], 2)
        self.assertEqual(said, [
            "The names that 2 kept TypeScript or JavaScript files import from rewritten files were read in the delivered "
            "candidate's source (nothing was imported or run). Of the 7 that could be decided (2 of them type-only imports "
            "of TypeScript), 3 are missing, so the kept code that imports them fails where it is imported, and the delivery "
            "says so as a gap. 1 name is undecided: neither missing nor found. Not compared: 1 kept file of a language "
            "neither reader knows (native/op.go) was not read for the names it imports from rewritten code."])

    def test_a_job_that_keeps_only_source_of_another_language_says_so(self):
        # Before: no record and no event.
        read, said = self.delivered({**NODE_PLAN, "manifest": {"carry": ["native/op.go"]}}, {}, "other")
        self.assertEqual((read["status"], read["checked_files"], read["not_compared"]),
                         ("not_checked", 0, {"files": 1, "listed": ["native/op.go"]}))
        self.assertEqual(said, ["No name was compared: the 1 kept file of a language neither reader knows (native/op.go) was "
                                "not read for the names it imports from rewritten code."])


if __name__ == "__main__":
    unittest.main()
