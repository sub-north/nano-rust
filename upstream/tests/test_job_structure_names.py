# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which names of a file an author is told that other capabilities import from it: a name the
file has, never a submodule of a package that has no source file (a compiled extension).

The import table alone is asked here (job_structure._imported and relied_on on what it gives):
no structure index, no store and no binding report are needed for what a ``from`` statement
imports.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import job_structure
from nanolize.capabilities import plan_capabilities

# A package with a compiled extension beside it, and a module of another capability that imports the
# extension and a function through the package: ``from pkg import _C`` is how detectron2 imports its own.
EXTENSION = {
    "pkg/__init__.py": "from .core import run\n",
    "pkg/core.py": "def run():\n    return 1\n",
    "pkg/fast.py": "from pkg import _C\nfrom pkg import run\n\n\ndef go():\n    return _C.f() + run()\n",
    "tests/test_pkg.py": "import pkg\n\n\ndef test_run():\n    assert pkg.run() == 1\n",
    ".gitignore": "*.so\n",
}

# Every way a package's file has a name, and the ways it has none.
PACKAGE = '''"""A package."""
import os.path as osp
from . import tools
from .core import helper as assist
from .core import run
from .listed import *
from .plain import *

LIMIT = 3
first, (second, *rest) = 1, (2, 3)
if LIMIT:
    def late():
        return LIMIT
try:
    from ._speed import fast
except ImportError as problem:
    fast = None
for counter in range(2):
    pass
with open(__file__) as stream:
    pass


class Kept:
    inside = 1

    def method(self):
        local = 2
        return local


def function():
    hidden = 1
    return hidden
'''
NAMES = {
    "pkg/__init__.py": PACKAGE,
    "pkg/core.py": "SETTING = 1\n\n\ndef run():\n    return 1\n\n\ndef helper():\n    return 2\n",
    "pkg/tools.py": "def tool():\n    return 3\n",
    # A star import takes what __all__ lists, also a name with a leading underscore, and nothing else.
    "pkg/listed.py": "__all__ = ['shown', '_listed']\n\n\ndef shown():\n    return 4\n\n\n_listed = 5\nunlisted = 6\n",
    # Without __all__ it takes every name without a leading underscore, also one the module itself got by a star.
    "pkg/plain.py": "from .deeper import *\n\nopen_name = 7\n_private = 8\n",
    "pkg/deeper.py": "from .plain import *\n\n\ndef deep():\n    return 9\n",
    # A module that answers for names it never binds, one whose star import leads out of the tree, and one whose
    # __all__ is computed: what they have cannot be read from their text.
    "lazy/__init__.py": "def __getattr__(name):\n    return name\n",
    "outer/__init__.py": "from os.path import *\n",
    "computed/__init__.py": "from .made import *\n",
    "computed/made.py": "_under = 1\nover = 2\n__all__ = [name for name in dir() if name != 'nothing']\n",
    # __getattr__ that is no definition of the file (the idiom of a lazy loader), and code that fills the
    # module's own namespace: the text cannot say either.
    "shim/__init__.py": "from ._lazy import attach\n\n__getattr__, __dir__, __all__ = attach(__name__, ['core'])\n",
    "shim/_lazy.py": "def attach(name, modules):\n    return None, None, []\n",
    "filled/__init__.py": "for word in ('run', 'stop'):\n    globals()[word] = word\n",
    # An __all__ that a decorator fills while the module runs is no list to read.
    "decorated/__init__.py": "from .core import *\n",
    "decorated/core.py": ("__all__ = []\n\n\ndef export(function):\n    __all__.append(function.__name__)\n"
                          "    return function\n\n\n@export\ndef run():\n    return 1\n"),
    # A name the package's file binds to something else than its submodule of that name; side is that submodule.
    "named/__init__.py": "from . import side\nfrom .main import main\n",
    "named/main.py": "def main():\n    return 1\n",
    "named/side.py": "VALUE = 1\n",
    # A star import of a package takes the submodules that the package's own imports left as its attributes.
    "outerpkg/__init__.py": "from .sub import *\n",
    "outerpkg/sub/__init__.py": "from .mod import f\n",
    "outerpkg/sub/mod.py": "def f():\n    return 1\n",
    # An assignment expression in a comprehension and a name a function declares global are the module's.
    "runtime/__init__.py": "values = [last := n for n in range(3)]\n\n\ndef setup():\n    global ready\n    ready = True\n",
    # A package with a module of its own name: what is imported from the package is not that module's.
    "plugins/__init__.py": "from .registry import register\n",
    "plugins/plugins.py": "def load():\n    return 1\n",
    "plugins/registry.py": "def register():\n    return 1\n",
    "app/use.py": (
        "from pkg import (run, assist, helper, tools, LIMIT, first, second, rest, late, fast, osp, problem, counter,\n"
        "                 stream, Kept, function, shown, _listed, unlisted, open_name, _private, deep, _C, generated,\n"
        "                 inside, method, local, hidden)\n"
        "from pkg.core import SETTING, run as again, nothing_there\n"
        "from lazy import anything, _C as lazy_extension\n"
        "from outer import join, _C as outer_extension\n"
        "from computed import over, _under, absent\n"
        "from shim import run as shim_run, _C as shim_extension\n"
        "from filled import stop, _C as filled_extension\n"
        "from decorated import run as decorated_run, absent as decorated_absent, _hidden\n"
        "from named import main, side, VALUE\n"
        "from outerpkg import f, mod, sub, _mod\n"
        "from runtime import last, ready, n as runtime_n, _C as runtime_extension\n"
        "from plugins import plugins, registry, register, _C as plugins_extension\n"
        "from plugins.plugins import load\n"),
    "tests/test_pkg.py": "import pkg\n\n\ndef test_run():\n    assert pkg.run() == 1\n",
    ".gitignore": "*.so\n",
}


class Project(unittest.TestCase):
    def project(self, files):
        """``files`` as a repository with one commit, and a built extension beside the package ``pkg`` that Git ignores."""
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-names-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve() / "project"
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        for arguments in (["init", "--quiet"], ["add", "--all"],
                          ["-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                           "-c", "commit.gpgsign=false", "commit", "--quiet", "--message", "One"]):
            subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)
        if (root / "pkg").is_dir():
            (root / "pkg" / "_C.so").write_bytes(b"\x7fELF")
        return root

    def names(self, root, inventory):
        """{file: the names the import table says others import from it}."""
        found = {}
        for item in job_structure._imported(root, inventory):
            found.setdefault(item["to"], set()).update(item.get("names", ()))
        return {name: sorted(names) for name, names in found.items() if names}


class ExtensionTests(Project):
    def test_a_submodule_without_a_source_file_is_no_name_of_the_packages_file(self):
        root = self.project(EXTENSION)
        manifest = {"schema_version": 1, "name": "pkg", "goal": "Run.", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["pkg/__init__.py", "pkg/core.py"]},
            {"id": "fast", "label": "Fast path", "required": True, "paths": ["pkg/fast.py"], "depends_on": ["core"]}],
            "checks": [{"name": "tests", "argv": [sys.executable, "-m", "pytest", "-q"], "capabilities": ["core", "fast"]}]}
        plan = plan_capabilities(root, manifest)
        references = job_structure._imported(root, plan["inventory"])
        # Both statements are references to the package's file, as they were: the place stays told.
        self.assertEqual([(item["from"], item["to"], item["line"], item["name"], item.get("names")) for item in references], [
            ("pkg/__init__.py", "pkg/core.py", 1, "from .core import run", ["run"]),
            ("pkg/fast.py", "pkg/__init__.py", 1, "from pkg import _C", None),
            ("pkg/fast.py", "pkg/__init__.py", 2, "from pkg import run", ["run"])])
        # The call that writes the package's file is told to keep run, which the file passes on, and not _C:
        # the import system finds pkg._C beside the file, and a name _C bound in the file would stand in its way.
        record = {"references": references}
        self.assertEqual(job_structure.relied_on(record, plan, {"pkg/__init__.py", "pkg/core.py"}, ["core"]),
                         ([{"file": "pkg/__init__.py", "names": [{"name": "run", "used_by": ["fast"]}]}], 0))
        # The package's file binds the extension itself: then it is a name of the file, to be kept there.
        (root / "pkg" / "__init__.py").write_text("from . import _C\nfrom .core import run\n")
        plan = plan_capabilities(root, manifest)
        self.assertEqual(self.names(root, plan["inventory"])["pkg/__init__.py"], ["_C", "run"])


class NameTests(Project):
    def setUp(self):
        self.root = self.project(NAMES)
        manifest = {"schema_version": 1, "name": "pkg", "goal": "Run.", "capabilities": [
            {"id": "all", "label": "Everything", "required": True, "paths": sorted({name.split("/")[0] for name in NAMES
                                                                                      if name.endswith(".py")} - {"tests"})}],
            "checks": [{"name": "tests", "argv": [sys.executable, "-m", "pytest", "-q"], "capabilities": ["all"]}]}
        self.inventory = plan_capabilities(self.root, manifest)["inventory"]

    def test_a_name_counts_for_a_packages_file_where_the_file_has_it(self):
        names = self.names(self.root, self.inventory)
        # What the file's own top-level code binds: an import under the name it is bound to (assist, not
        # helper; osp), an assignment and its unpacked targets, a definition (also under an if), the names
        # of a try, a loop and a with. tools is a module of the inventory, told as the file it is.
        own = ["Kept", "LIMIT", "assist", "counter", "fast", "first", "function", "late", "osp", "problem", "rest",
               "run", "second", "stream"]
        # What its star imports hand on: the names an __all__ lists, the public names of a module without
        # one, also those that module got by a star itself (the two modules import each other: no loop).
        starred = ["_listed", "deep", "open_name", "shown"]
        self.assertEqual(names["pkg/__init__.py"], sorted(own + starred))
        # Not: a submodule that has no source file (_C, generated), a name bound under another one
        # (helper), what a star import leaves behind (unlisted, _private) and what a class or a function
        # binds inside itself (inside, method, local, hidden).
        for name in ("_C", "generated", "helper", "unlisted", "_private", "inside", "method", "local", "hidden", "tools"):
            self.assertNotIn(name, names["pkg/__init__.py"])
        # A module that is no package has no submodules: every name imported from it is one of its own,
        # also one that only an assignment binds and one the text does not show at all.
        self.assertEqual(names["pkg/core.py"], ["SETTING", "helper", "nothing_there", "run"])
        # Where the text cannot say, every name is told as before: a file with __getattr__, a star import of
        # a module that is no file of the tree. With a computed __all__, what the module binds may be taken.
        self.assertEqual(names["lazy/__init__.py"], ["_C", "anything"])
        self.assertEqual(names["outer/__init__.py"], ["_C", "join"])
        self.assertEqual(names["computed/__init__.py"], ["_under", "over"])
        # Also where __getattr__ is no definition of the file, and where code fills the module's namespace.
        self.assertEqual(names["shim/__init__.py"], ["_C", "run"])
        self.assertEqual(names["filled/__init__.py"], ["_C", "stop"])
        # An __all__ that code fills is not read as a list: what the module binds may be taken, nothing else.
        self.assertEqual(names["decorated/__init__.py"], ["run"])
        # A name the file binds to something else than its submodule is the file's, also beside a module of
        # that name; the submodule it imports as itself (side) and a name inside that one (VALUE) are not.
        self.assertEqual(names["named/__init__.py"], ["main"])
        # A star import of a package takes its public names and the submodules its own imports touched (mod),
        # not the package itself (sub is a module of the inventory) and no name with a leading underscore.
        self.assertEqual(names["outerpkg/__init__.py"], ["f", "mod"])
        self.assertEqual(names["runtime/__init__.py"], ["last", "ready"])
        # What is imported from a package is told for the package's file, never for the module that has the
        # package's name; what is imported from that module is told for it.
        self.assertEqual((names["plugins/__init__.py"], names["plugins/plugins.py"]), (["register"], ["load"]))

    def test_a_file_that_cannot_be_read_as_the_plan_names_it_is_asked_nothing(self):
        # The package's file changes after the plan: it is no file of the plan's original, and nothing is
        # told of it at all, as before.
        (self.root / "pkg" / "__init__.py").write_text(PACKAGE + "\n_C = None\n")
        self.assertNotIn("pkg/__init__.py", self.names(self.root, self.inventory))
        (self.root / "pkg" / "__init__.py").write_text(PACKAGE)
        # A star import of a file that changed since: what it hands on is not known, so the name stays.
        (self.root / "pkg" / "listed.py").write_text("__all__ = []\n")
        self.assertIn("unlisted", self.names(self.root, self.inventory)["pkg/__init__.py"])
        (self.root / "pkg" / "listed.py").write_text(NAMES["pkg/listed.py"])
        # A file that cannot be read once the snapshot has read it, or whose bytes are not the ones the
        # snapshot hashed by then: nothing is known of it, and every name is told as before.
        before = self.names(self.root, self.inventory)["pkg/__init__.py"]
        real, package = Path.open, self.root / "pkg" / "__init__.py"
        for later in (OSError("gone"), self.root / "pkg" / "core.py"):
            opened = []

            def read(path, *arguments, **options):
                if path == package and arguments[:1] == ("rb",):
                    opened.append(path)
                    if len(opened) > 1:  # the first read is the snapshot's
                        if isinstance(later, OSError):
                            raise later
                        path = later
                return real(path, *arguments, **options)
            with self.subTest(later=str(later)), patch.object(Path, "open", read):
                names = self.names(self.root, self.inventory)["pkg/__init__.py"]
                self.assertEqual(len(opened), 2)
                self.assertEqual(sorted(set(names) - set(before)), ["_C", "_private", "generated", "helper", "hidden",
                                                                     "inside", "local", "method", "unlisted"])

    def test_a_packages_file_is_read_only_as_the_ordinary_file_the_snapshot_hashed(self):
        from nanolize.capabilities import _source_inventory, _static_evidence
        from nanolize.repository import collect_snapshot
        snapshot, package = collect_snapshot(self.root), "pkg/__init__.py"
        same, entry = set(_source_inventory(snapshot)), snapshot["files"][package]
        rows = _static_evidence(snapshot, same, None)["static_evidence"]["imports"]

        def unknown(files=None):
            """Whether nothing is known of the package's file, so that it is said to have any name."""
            taken = snapshot if files is None else {**snapshot, "files": {**snapshot["files"], **files}}
            return job_structure._binds(self.root, taken, same, rows)[0](package, "_C")

        self.assertFalse(unknown())
        # No more is read than the snapshot read, a link is not followed, and an entry that is a link is not read.
        self.assertTrue(unknown({package: {**entry, "size": 3}}))
        self.assertTrue(unknown({package: {**entry, "symlink_target": "elsewhere.py"}}))
        copy = self.root.parent / "copy.py"
        copy.write_text(PACKAGE)
        (self.root / package).unlink()
        (self.root / package).symlink_to(copy)
        self.assertTrue(unknown())
        (self.root / package).unlink()
        (self.root / package).mkdir()
        self.assertTrue(unknown())

    def test_a_web_of_star_imports_is_walked_once_for_a_name(self):
        # Seven modules that each import every other one with a star, and a package that imports them all.
        files = {"web/__init__.py": "".join("from .m%d import *\n" % number for number in range(7)),
                 "app/use.py": "from web import x6, nothing\n", "tests/test_web.py": "def test_it():\n    pass\n"}
        for number in range(7):
            files["web/m%d.py" % number] = "".join("from .m%d import *\n" % other for other in range(7) if other != number) \
                + "x%d = %d\n" % (number, number)
        root = self.project(files)
        manifest = {"schema_version": 1, "name": "web", "goal": "Run.", "capabilities": [
            {"id": "all", "label": "Everything", "required": True, "paths": ["web", "app"]}],
            "checks": [{"name": "tests", "argv": [sys.executable, "-m", "pytest", "-q"], "capabilities": ["all"]}]}
        inventory = plan_capabilities(root, manifest)["inventory"]
        asked = []

        class Counted(dict):
            def __getitem__(self, key):
                asked.append(key)
                return super().__getitem__(key)

        real = job_structure._top_level
        with patch.object(job_structure, "_top_level", lambda tree: Counted(real(tree))):
            self.assertEqual(self.names(root, inventory)["web/__init__.py"], ["x6"])
        # Each of the eight files is asked for its star imports at most once for each of the two names.
        self.assertLessEqual(asked.count("stars"), 16)

    def test_what_a_modules_text_says_of_its_names(self):
        import ast

        def read(text):
            facts = job_structure._top_level(ast.parse(text))
            return sorted(facts["names"]), facts["stars"], facts["dynamic"], facts["public"], facts["exports"]

        def dynamic(text):
            return job_structure._top_level(ast.parse(text))["dynamic"]

        self.assertEqual(read("import a.b\nimport c.d as e\nfrom f import g, h as i\n"), (["a", "e", "g", "i"], [], False, True, None))
        self.assertEqual(read("x = 1\nfrom m import *\nif x:\n    from n import *\n"), (["x"], [2, 4], False, True, None))
        self.assertEqual(read("class A:\n    def __getattr__(self, name):\n        return 1\n"), (["A"], [], False, True, None))
        # A module whose code can bind names its text does not show: it binds __getattr__, in whatever way,
        # or names its own namespace at the top level (also in a comprehension, not in a function).
        for text in ("try:\n    pass\nexcept ImportError:\n    def __getattr__(name):\n        return 1\n",
                     "async def __getattr__(name):\n    return 1\n", "from ._lazy import __getattr__\n",
                     "__getattr__, __dir__, __all__ = attach(__name__, [])\n", "import x\n__getattr__ = x.find\n",
                     "globals().update(a=1)\n", "__all__ = [name for name in globals() if name[0] != '_']\n",
                     "vars()['a'] = 1\n", "locals()['a'] = 1\n", "exec('a = 1')\n",
                     "import sys\nsys.modules[__name__] = object()\n", "import sys\nsetattr(sys.modules[__name__], 'a', 1)\n"):
            with self.subTest(text=text):
                self.assertTrue(dynamic(text))
        for text in ("def f():\n    return globals()\n", "class A:\n    names = vars()\n", "f = lambda: locals()\n",
                     "import sys\nprint(sys.path)\n", "import os\nmodules = os.modules\n"):
            with self.subTest(text=text):
                self.assertFalse(dynamic(text))
        # The name a statement binds to the submodule itself is told apart from one it binds to something else,
        # and the submodules that relative imports of names leave behind are known.
        facts = job_structure._top_level(ast.parse(
            "from . import a, b as c, d as d, e\nfrom .e import e\nfrom .g.h import i\nfrom ..j import k\nfrom m.n import o\n"))
        self.assertEqual((sorted(facts["names"]), sorted(facts["objects"]), sorted(facts["touched"])),
                         (["a", "c", "d", "e", "i", "k", "o"], ["c", "e", "i", "k", "o"], ["e", "g"]))
        # An assignment expression binds in the module, also inside a comprehension; a function may bind the
        # names it declares global.
        self.assertEqual(read("values = [last := n for n in range(3)]\nif (found := 1):\n    pass\n")[0], ["found", "last", "values"])
        self.assertEqual(read("def setup():\n    global ready, steady\n    ready = True\n")[0], ["ready", "setup", "steady"])
        # __all__: written once as a list or a tuple of strings; anything else is not read as a list.
        self.assertEqual(read("__all__ = ['a', 'b']\n")[3:], (False, {"a", "b"}))
        self.assertEqual(read("__all__: list = ('a',)\n")[3:], (False, {"a"}))
        for text in ("__all__ = ['a']\n__all__ += ['b']\n", "__all__ = ['a']\n__all__.append('b')\n", "__all__ = names()\n",
                     "__all__ = ['a', 1]\n", "__all__ = ['a']\n__all__ = ['b']\n", "__all__: list\n",
                     "__all__ = other = ['a']\n", "del __all__\n",
                     # filled where the module's own text does not run it, or written only on a condition
                     "__all__ = []\n\n\ndef export(f):\n    __all__.append(f.__name__)\n    return f\n",
                     "__all__ = ['a']\n\n\nclass A:\n    names = __all__\n",
                     "import sys\nif sys.platform == 'win32':\n    __all__ = ['win']\n",
                     "try:\n    __all__ = ['a']\nexcept NameError:\n    pass\n"):
            with self.subTest(text=text):
                self.assertEqual(read(text)[3:], (False, None))
        # The variables of a comprehension and of a lambda are their own; a match binds its captures.
        self.assertEqual(read("squares = [n * n for n in range(3)]\nf = lambda y: y\n")[0], ["f", "squares"])
        self.assertEqual(read("match value:\n    case [a, *b]:\n        pass\n    case {'k': c, **d}:\n        pass\n"
                              "    case str() as e:\n        pass\n")[0], ["a", "b", "c", "d", "e"])
        # An expression nested deeper than Python recurses is walked all the same.
        self.assertEqual(read("total = " + " + ".join("1" * 1200) + "\n")[0], ["total"])


if __name__ == "__main__":
    unittest.main()
