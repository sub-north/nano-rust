# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scope baseline's own parts: which files a selection removes, the imports that are stripped
from kept files, the tree, and what its comparison is read for. No job runs here (test_scope_baseline_job)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from nanolize import scope_baseline

# A made-up package that holds every case: whole statements, parts of statements, a literal __all__ in its
# four forms, star imports both ways, a guarded import, several statements on a line, a used name, a package
# that loses only its __init__.py, a package's own ``from . import sub``.
FILES = {
    "pkg/__init__.py": '''"""doc"""
from __future__ import annotations
import os, pkg.gone_mod, sys
import pkg.gone_pkg.deep as deep
from .kept import a, b
from .gone import (   # a comment inside
    g1,
    g2 as g_two,
)
from .gone import g3; from .kept import c
from .mixed import m_kept, m_gone
from .star_gone import *
from .star_kept import *
try:
    from .gone import opt
except ImportError:
    opt = None
if True:
    from .gone import only_in_block
from . import gone_sub, kept_sub
from .ns import data, thing


def f():
    from .gone import lazy
    return lazy()


def g():
    from .gone import lazy2
    return 1


__all__ = ["a", "b", "g1", "g_two", "m_kept", "m_gone", "sg1",
           "c", "sk1"]
__all__ += ["g3", "f"]
__all__.extend(["only_in_block", "kept_sub"])
__all__.append("gone_sub")
''',
    "pkg/uses.py": '''from .gone import used_name
from pkg import g1
import pkg.gone_mod
X = used_name + 1
Y = pkg.gone_mod.value
''',
    "pkg/reexport_only.py": '''from pkg import g1, a
from pkg.star_kept import sk1, sk_local
''',
    "pkg/kept.py": "a = b = c = 1\n",
    "pkg/mixed.py": "from .gone import g1 as m_gone\nm_kept = 1\n",
    "pkg/star_gone.py": "__all__ = ['sg1']\nsg1 = 1\n_hidden = 2\n",
    "pkg/star_kept.py": "from .gone2 import *\nsk_local = 1\n",
    "pkg/gone.py": "g1 = g2 = g3 = opt = only_in_block = used_name = 1\ndef lazy(): return 1\ndef lazy2(): return 2\n",
    "pkg/gone2.py": "sk1 = 1\n",
    "pkg/gone_mod.py": "value = 1\n",
    "pkg/gone_pkg/__init__.py": "",
    "pkg/gone_pkg/deep.py": "",
    "pkg/gone_sub.py": "",
    "pkg/kept_sub.py": "",
    "pkg/ns/__init__.py": "from .data import d\nthing = 1\n",
    "pkg/ns/data.py": "d = 1\n",
}
REMOVED = {"pkg/star_gone.py", "pkg/gone.py", "pkg/gone2.py", "pkg/gone_mod.py", "pkg/gone_pkg/__init__.py",
           "pkg/gone_pkg/deep.py", "pkg/gone_sub.py", "pkg/ns/__init__.py"}
STRIPPED_INIT = '''"""doc"""
from __future__ import annotations
import os, pkg, sys
pass
from .kept import a, b



pass
pass; from .kept import c
from .mixed import m_kept
pass
from .star_kept import *
try:
    from .gone import opt
except ImportError:
    opt = None
if True:
    pass
from . import kept_sub
from .ns import data


def f():
    from .gone import lazy
    return lazy()


def g():
    pass
    return 1


__all__ = ['a', 'b', 'm_kept', 'c']

__all__ += ['f']
__all__.extend(['kept_sub'])
pass
'''
PROBE = r'''
import importlib, json
out = {}
for name in ("pkg", "pkg.uses", "pkg.reexport_only", "pkg.mixed", "pkg.star_kept", "pkg.ns", "pkg.ns.data"):
    try:
        importlib.import_module(name); out[name] = "ok"
    except Exception as error:
        out[name] = type(error).__name__ + ": " + str(error)
if out["pkg"] == "ok":
    import pkg
    out["__all__"] = pkg.__all__
    try:
        exec("from pkg import *", {}); out["star"] = "ok"
    except Exception as error:
        out["star"] = type(error).__name__ + ": " + str(error)
    for call in ("f", "g"):
        try:
            out[call + "()"] = repr(getattr(pkg, call)())
        except Exception as error:
            out[call + "()"] = type(error).__name__ + ": " + str(error)
    out["opt"] = repr(pkg.opt)
print(json.dumps(out))
'''


def write(root, files):
    for name, text in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def stripped(root, files, removed):
    """(project, {kept file: record}, {kept file: new text}) for ``files`` written under ``root``."""
    write(root, files)
    project = scope_baseline.Project(root, removed, [name for name in files if name.endswith(".py")])
    records, texts = {}, {}
    for name in sorted(set(files) - set(removed)):
        new, record = scope_baseline.strip_file(project, name)
        records[name] = record
        if new is not None:
            texts[name] = new.decode()
    return project, records, texts


def probe(root):
    done = subprocess.run([sys.executable, "-B", "-c", PROBE], cwd=root, capture_output=True, text=True, timeout=60)
    return json.loads(done.stdout)


class StripTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.project, self.records, self.texts = stripped(self.root / "original", FILES, REMOVED)

    def edits(self, name):
        return [(edit["line"], edit["kind"], edit["names"], edit["after"]) for edit in self.records[name]["edits"]]

    def test_every_statement_of_the_package_is_removed_shortened_or_left_as_the_rule_says(self):
        self.assertEqual(self.edits("pkg/__init__.py"), [
            (3, "names_removed", ["pkg.gone_mod"], "import os, pkg, sys"),            # a plain import keeps its kept part
            (4, "statement_removed", ["deep"], "pass"),                               # import a.b.c as n
            (6, "statement_removed", ["g1", "g_two"], "pass"),                        # a statement of several lines
            (10, "statement_removed", ["g3"], "pass"),                                # one of two statements on a line
            (11, "names_removed", ["m_gone"], "from .mixed import m_kept"),           # a name a kept module re-exports
            (12, "statement_removed", ["*"], "pass"),                                 # a star import of a removed module
            (19, "statement_removed", ["only_in_block"], "pass"),                     # the only statement of a block
            (20, "names_removed", ["gone_sub"], "from . import kept_sub"),            # a package's own from . import sub
            (21, "names_removed", ["thing"], "from .ns import data"),                 # bound by a removed __init__.py
            (30, "statement_removed", ["lazy2"], "pass"),                             # unused, inside a function
            (34, "all_entries_removed", ["g1", "g_two", "m_gone", "sg1", "sk1"], "['a', 'b', 'm_kept', 'c']"),
            (36, "all_entries_removed", ["g3"], "['f']"),
            (37, "all_entries_removed", ["only_in_block"], "['kept_sub']"),
            (38, "all_entry_removed", ["gone_sub"], "pass")])
        self.assertEqual(self.texts["pkg/__init__.py"], STRIPPED_INIT)
        self.assertEqual(self.edits("pkg/mixed.py"), [(1, "statement_removed", ["m_gone"], "pass")])
        self.assertEqual(self.edits("pkg/reexport_only.py"), [
            (1, "names_removed", ["g1"], "from pkg import a"),
            (2, "names_removed", ["sk1"], "from pkg.star_kept import sk_local")])       # lost through a kept star import
        self.assertEqual(self.edits("pkg/star_kept.py"), [(1, "statement_removed", ["*"], "pass")])

    def test_a_name_kept_code_uses_is_never_stripped_and_is_reported_with_where_it_is_used(self):
        record = self.records["pkg/__init__.py"]
        self.assertEqual([(item["line"], item["name"], item["removed_module"], item["used_at_lines"],
                           item["uses_only_inside_functions"]) for item in record["violations"]],
                         [(25, "lazy", "pkg.gone", [26], True)])
        self.assertIn("    from .gone import lazy\n", self.texts["pkg/__init__.py"])
        uses = self.records["pkg/uses.py"]
        self.assertEqual([(item["line"], item["name"], item["removed_module"], item["used_at_lines"],
                           item["uses_only_inside_functions"]) for item in uses["violations"]],
                         [(1, "used_name", "pkg.gone", [4], False), (3, "pkg.gone_mod", "pkg.gone_mod", [5], False)])
        # The unused import beside them goes; the two used ones stay as they are.
        self.assertEqual(self.edits("pkg/uses.py"), [(2, "statement_removed", ["g1"], "pass")])
        self.assertEqual(self.texts["pkg/uses.py"].splitlines()[::2], ["from .gone import used_name", "import pkg.gone_mod",
                                                                      "Y = pkg.gone_mod.value"])

    def test_a_guarded_import_is_left_alone_and_a_star_import_of_a_kept_module_stays_without_what_it_lost(self):
        record = self.records["pkg/__init__.py"]
        self.assertEqual([(item["line"], item["why"], item["names"]) for item in record["left_alone"]],
                         [(15, "guarded", ["opt"])])
        self.assertEqual([(item["line"], item["names"], item["used"]) for item in record["star_losses"]],
                         [(13, ["sk1"], {})])
        self.assertIn("from .star_kept import *\n", self.texts["pkg/__init__.py"])

    def test_a_package_that_loses_only_its_init_stays_importable_and_binds_nothing(self):
        self.assertEqual(self.project.namespaces, ["pkg.ns"])
        self.assertEqual(self.project.status("pkg.ns"), "kept")
        self.assertEqual(self.project.resolve("pkg.ns", "data"), ("kept", "pkg.ns.data"))
        self.assertEqual(self.project.resolve("pkg.ns", "thing"), ("removed", "pkg.ns"))

    def test_every_line_keeps_its_number(self):
        for name, text in self.texts.items():
            self.assertEqual(text.count("\n"), FILES[name].count("\n"), name)
        self.assertNotIn("line_numbers_kept", self.records["pkg/__init__.py"])

    def test_the_stripped_tree_imports_where_the_tree_without_the_files_does_not(self):
        for tree in ("naive", "stripped"):
            write(self.root / tree, {name: text for name, text in FILES.items() if name not in REMOVED})
        write(self.root / "stripped", self.texts)
        naive, done = probe(self.root / "naive"), probe(self.root / "stripped")
        self.assertEqual(set(naive.values()), {"ModuleNotFoundError: No module named 'pkg.gone_mod'"})
        self.assertEqual({name: done[name] for name in ("pkg", "pkg.reexport_only", "pkg.mixed", "pkg.star_kept", "pkg.ns",
                                                         "pkg.ns.data", "star", "g()", "opt")},
                         {"pkg": "ok", "pkg.reexport_only": "ok", "pkg.mixed": "ok", "pkg.star_kept": "ok", "pkg.ns": "ok",
                          "pkg.ns.data": "ok", "star": "ok", "g()": "1", "opt": "None"})
        self.assertEqual(done["__all__"], ["a", "b", "m_kept", "c", "f", "kept_sub"])
        # The two violations fail where they were reported: at the import of the module, and when the function runs.
        self.assertEqual(done["pkg.uses"], "ModuleNotFoundError: No module named 'pkg.gone'")
        self.assertEqual(done["f()"], "ModuleNotFoundError: No module named 'pkg.gone'")


class LayoutTests(unittest.TestCase):
    def strip(self, files, removed):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return stripped(Path(temporary.name), files, removed)

    def test_an_absolute_import_is_read_from_where_the_package_tree_starts(self):
        """``src/app/__init__.py`` imports ``app.extra`` by its name from ``src``: the file is found."""
        _, records, texts = self.strip({
            "src/app/__init__.py": "from app.extra import helper\nfrom app import core\nimport app.extra\n",
            "src/app/core.py": "value = 1\n", "src/app/extra.py": "def helper(): return 1\n"}, {"src/app/extra.py"})
        self.assertEqual(texts["src/app/__init__.py"], "pass\nfrom app import core\nimport app\n")

    def test_a_name_two_package_trees_share_names_neither(self):
        project, records, texts = self.strip({
            "one/app/__init__.py": "", "one/app/extra.py": "x = 1\n",
            "two/app/__init__.py": "", "two/app/extra.py": "x = 2\n",
            "two/main.py": "from app.extra import x\n"}, {"one/app/extra.py"})
        self.assertEqual(project.status("app.extra"), "external")
        self.assertEqual(texts, {})

    def test_a_file_that_is_no_python_of_this_interpreter_is_left_as_it_is_and_said(self):
        _, records, texts = self.strip({"pkg/__init__.py": "from .gone import x\nprint 'old'\n", "pkg/gone.py": "x = 1\n"},
                                       {"pkg/gone.py"})
        self.assertEqual(records["pkg/__init__.py"].get("unread"), True)
        self.assertEqual(texts, {})

    def test_statements_that_cannot_keep_their_lines_are_written_where_they_began(self):
        _, records, texts = self.strip({
            "pkg/__init__.py": "a = 1; from .gone import (\n    x,\n)\nb = 2\n", "pkg/gone.py": "x = 1\n"}, {"pkg/gone.py"})
        self.assertEqual(texts["pkg/__init__.py"], "a = 1; pass\nb = 2\n")
        self.assertIs(records["pkg/__init__.py"]["line_numbers_kept"], False)

    def test_a_plain_import_is_used_wherever_its_name_stands_and_keeps_what_is_kept_of_it(self):
        _, records, texts = self.strip({
            "pkg/__init__.py": "", "pkg/kept.py": "x = 1\n", "pkg/sub/__init__.py": "", "pkg/sub/gone.py": "y = 1\n",
            "gone.py": "z = 1\n", "gone2.py": "w = 1\n",
            # ``gone`` is passed on as a value (no attribute of it is read): used. ``gone2`` is not used.
            # ``pkg.sub.gone`` is not used, and ``pkg.kept`` is read through the name the same statement binds.
            "main.py": "import gone\nimport gone2\nimport pkg.kept, pkg.sub.gone\nprint(repr(gone), pkg.kept.x)\n"},
            {"gone.py", "gone2.py", "pkg/sub/gone.py"})
        self.assertEqual(texts["main.py"], "import gone\npass\nimport pkg.kept, pkg.sub\nprint(repr(gone), pkg.kept.x)\n")
        self.assertEqual([(item["line"], item["name"]) for item in records["main.py"]["violations"]], [(1, "gone")])

    def test_an_alias_with_a_name_of_its_own_does_not_stand_for_the_kept_part(self):
        _, records, texts = self.strip({
            "a/__init__.py": "", "a/b/__init__.py": "", "a/b/c.py": "x = 1\n",
            "main.py": "import a.b as q, a.b.c\nprint(q, a.b)\n"}, {"a/b/c.py"})
        self.assertEqual(texts["main.py"], "import a.b as q, a.b\nprint(q, a.b)\n")  # ``a`` stays bound

    def test_a_name_a_star_import_no_longer_brings_fails_where_it_is_used(self):
        files = {"pkg/__init__.py": "", "pkg/hub.py": "from .gone import *\n", "pkg/gone.py": "helper = 1\n",
                 "pkg/late.py": "from .hub import *\ndef f():\n    return helper\n",
                 "pkg/early.py": "from .hub import *\nVALUE = helper\n"}
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        write(temporary.name, files)
        made = plan({"core": [name for name in files if name != "pkg/gone.py"], "gone": ["pkg/gone.py"]}, ["core"], ["gone"])
        _, _, report, _ = scope_baseline.strip(temporary.name, list(files), made)
        # The star import itself still works: only the module that uses the name while it is imported is blocked.
        self.assertEqual({(item["path"], item["name"]): item["at_import"] for item in report["violations"]},
                         {("pkg/late.py", "helper"): False, ("pkg/early.py", "helper"): True})
        self.assertEqual(report["blocking"], {"pkg/early.py": ["pkg.gone"]})

    def test_a_name_that_is_bound_again_or_is_a_functions_own_is_no_use_of_the_import(self):
        # Before: every ast.Name of that spelling was a use, whatever it did and whose it was. Each of the first
        # three files was a boundary violation that fails at import, and one such file makes a tree attribute nothing.
        unused = {
            "pkg/local.py": "from .gone import config\ndef load():\n    config = {'a': 1}\n    return config\n",
            "pkg/parameter.py": "from .gone import config\ndef load(config=None):\n    return [config for _ in (1,)]\n",
            "pkg/nested.py": "from .gone import config\ndef outer():\n    config = 1\n    return lambda: config + 1\n"}
        used = {
            "pkg/reads.py": "from .gone import config\ndef load():\n    return config\n",                      # no name of its own
            "pkg/declared.py": "from .gone import config\ndef load():\n    global config\n    config = config or {}\n",
            # A function that has the name for its own, and one inside it that declares it global and reads the module's.
            "pkg/nested_global.py": ("from .gone import config\ndef outer(config):\n    def inner():\n        global config\n"
                                     "        return config\n    return inner()\n"),
            # The module binds the name again at its own level: the name stays the module's, for other files to take.
            "pkg/rebound.py": "import sys\nif sys.version_info > (3,):\n    from .gone import config\nelse:\n    config = None\n",
            "pkg/loop.py": "from .gone import config\nfor config in (1, 2):\n    pass\n",
            "pkg/default.py": "from .gone import config\ndef load(config=config):\n    return config\n",   # read where it is defined
            "pkg/decorated.py": "from .gone import config\n@config\ndef config():\n    return 1\n",
            "pkg/augmented.py": "from .gone import config\nconfig += 1\n",                                   # read before it is bound
            "pkg/deleted.py": "from .gone import config\ndel config\n",
            # A comprehension's own variable is not looked for: its use counts (the safe side).
            "pkg/comprehension.py": "from .gone import config\nVALUES = [config for config in (1, 2)]\n"}
        files = {"pkg/__init__.py": "", "pkg/gone.py": "config = 1\n", **unused, **used}
        _, records, texts = self.strip(files, {"pkg/gone.py"})
        self.assertEqual({name: [edit["kind"] for edit in records[name]["edits"]] for name in unused},
                         dict.fromkeys(unused, ["statement_removed"]))
        self.assertEqual({name: records[name]["violations"] for name in unused}, dict.fromkeys(unused, []))
        self.assertEqual({name: [(item["line"], item["used_at_lines"], item["uses_only_inside_functions"])
                                 for item in records[name]["violations"]] for name in used},
                         {"pkg/reads.py": [(1, [3], True)], "pkg/declared.py": [(1, [4], True)],
                          "pkg/nested_global.py": [(1, [5], True)],
                          "pkg/rebound.py": [(3, [5], False)], "pkg/loop.py": [(1, [2], False)],
                          "pkg/default.py": [(1, [2], False)], "pkg/decorated.py": [(1, [2], False)],
                          "pkg/augmented.py": [(1, [2], False)], "pkg/deleted.py": [(1, [2], False)],
                          "pkg/comprehension.py": [(1, [2], False)]})
        self.assertEqual(sorted(texts), sorted(unused))
        # The stripped files import without the removed module, and their functions do what they did.
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        write(temporary.name, {"pkg/__init__.py": "", **texts})
        done = subprocess.run([sys.executable, "-B", "-c", "from pkg import local, parameter, nested\n"
                               "print(local.load(), parameter.load(2), nested.outer()())"],
                              cwd=temporary.name, capture_output=True, text=True, timeout=60)
        self.assertEqual((done.returncode, done.stdout), (0, "{'a': 1} [2] 2\n"), done.stderr)

    def test_a_name_the_module_binds_again_is_not_stripped_from_under_the_files_that_take_it(self):
        # One branch takes the name from removed code, the other binds it itself, and another kept file takes it
        # from the module. Stripping the import and its ``__all__`` entry (the name is read nowhere in the file)
        # would leave a module that imports and lacks the name on the branch that ran: the other file fails with
        # a NameError in a tree that is called sound, and every check that imports it is attributed to the scope.
        files = {"pkg/__init__.py": "", "pkg/gone.py": "encode = 'c-encode'\n",
                 "pkg/a.py": ("import importlib.util\nif importlib.util.find_spec('pkg.gone') is not None:\n"
                              "    from .gone import encode\nelse:\n    encode = 'python-encode'\n__all__ = ['encode']\n"),
                 "pkg/b.py": "from .a import *\nVALUE = encode\n"}
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        write(temporary.name, files)
        made = plan({"core": [name for name in files if name != "pkg/gone.py"], "gone": ["pkg/gone.py"]}, ["core"], ["gone"])
        _, edits, report, _ = scope_baseline.strip(temporary.name, list(files), made)
        self.assertEqual((edits, report["blocking"], report["sound"]), ({}, {"pkg/a.py": ["pkg.gone"]}, False))
        self.assertEqual([(item["path"], item["line"], item["name"], item["at_import"]) for item in report["violations"]],
                         [("pkg/a.py", 3, "encode", True)])
        # The tree without the removed file does what the report says: the unstripped module still works there.
        (Path(temporary.name) / "pkg/gone.py").unlink()
        done = subprocess.run([sys.executable, "-B", "-c", "from pkg import b; print(b.VALUE)"], cwd=temporary.name,
                              capture_output=True, text=True, timeout=60)
        self.assertEqual((done.returncode, done.stdout), (0, "python-encode\n"), done.stderr)

    def test_a_statement_under_the_main_guard_runs_when_the_file_is_run_and_not_when_it_is_imported(self):
        files = {"pkg/__init__.py": "", "pkg/gone.py": "def run():\n    return 1\nhelper = 1\n",
                 "pkg/hub.py": "from .gone import *\n",
                 # Before: a statement at the level of the module, so the file blocked the tree.
                 "pkg/tool.py": "def main():\n    return 0\nif __name__ == \"__main__\":\n    from pkg.gone import run\n    run()\n",
                 "pkg/unused.py": "if '__main__' == __name__:\n    from pkg.gone import run\n",
                 "pkg/star.py": "from .hub import *\nif __name__ == '__main__':\n    print(helper)\n",
                 # The other branch runs when the module is imported, and so does another test of the name.
                 "pkg/other.py": "if __name__ == '__main__':\n    pass\nelse:\n    from pkg.gone import run\n    run()\n",
                 "pkg/not_main.py": "if __name__ != '__main__':\n    from pkg.gone import run\n    run()\n"}
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        write(temporary.name, files)
        made = plan({"core": [name for name in files if name != "pkg/gone.py"], "gone": ["pkg/gone.py"]}, ["core"], ["gone"])
        _, edits, report, _ = scope_baseline.strip(temporary.name, list(files), made)
        self.assertEqual({(item["path"], item["name"]): (item["level"], item["at_import"]) for item in report["violations"]},
                         {("pkg/tool.py", "run"): ("main", False), ("pkg/star.py", "helper"): ("module", False),
                          ("pkg/other.py", "run"): ("module", True), ("pkg/not_main.py", "run"): ("module", True)})
        self.assertEqual(report["blocking"], {"pkg/other.py": ["pkg.gone"], "pkg/not_main.py": ["pkg.gone"]})
        self.assertEqual(edits["pkg/unused.py"], b"if '__main__' == __name__:\n    pass\n")
        # A file no candidate may change keeps such a statement, and is no file that cannot be imported for it.
        _, _, kept, _ = scope_baseline.strip(temporary.name, list(files), made, protected=["pkg/unused.py"])
        self.assertEqual((kept["refused"], "pkg/unused.py" in kept["blocking"]), ([{"path": "pkg/unused.py", "edits": 1}], False))

    def test_a_file_that_begins_with_a_byte_order_mark_is_stripped_and_keeps_it(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        write(root, {"pkg/gone.py": "x = 1\n"})
        (root / "pkg/__init__.py").write_bytes(b"\xef\xbb\xbffrom .gone import x\ny = 2\n")
        project = scope_baseline.Project(root, {"pkg/gone.py"}, ["pkg/__init__.py", "pkg/gone.py"])
        new, record = scope_baseline.strip_file(project, "pkg/__init__.py")
        self.assertEqual(new, b"\xef\xbb\xbfpass\ny = 2\n")

    def test_an_import_under_type_checking_is_left_alone(self):
        _, records, texts = self.strip({
            "pkg/__init__.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .gone import T\n",
            "pkg/gone.py": "T = int\n"}, {"pkg/gone.py"})
        self.assertEqual(texts, {})
        self.assertEqual([item["why"] for item in records["pkg/__init__.py"]["left_alone"]], ["type_checking"])


def plan(capabilities, kept, removed, *, carry=(), configuration=()):
    """A plan as far as the scope baseline reads one: who owns which source file, what is selected,
    what is carried and which files the size measurement counts as configuration."""
    source = sorted({path for files in capabilities.values() for path in files})
    return {"capabilities": [{"id": name, "files": list(files)} for name, files in capabilities.items()],
            "selection": {"kept": list(kept), "removed": list(removed)},
            "manifest": {"carry": list(carry)}, "inventory": source,
            "size_measurement": {"inventory": {**{path: {"category": "source"} for path in source},
                                               **{path: {"category": "configuration"} for path in configuration}}}}


class ListsTests(unittest.TestCase):
    def test_a_file_goes_only_when_every_owner_is_removed_and_nothing_keeps_it_in_a_candidate(self):
        made = plan({"core": ["pkg/core.py", "pkg/shared.py"], "extra": ["pkg/extra.py", "pkg/shared.py", "pkg/kept.c"],
                     "more": ["pkg/more.py", "pkg/frozen.py"]}, ["core"], ["extra", "more"], carry=["pkg/kept.c"])
        self.assertTrue(scope_baseline.applies(made))
        found = scope_baseline.lists(made, protected=["pkg/frozen.py"])
        self.assertEqual(found["source"], {"pkg/extra.py": ["extra"], "pkg/more.py": ["more"]})
        self.assertEqual(found["untouched"], ["pkg/frozen.py", "pkg/kept.c"])
        self.assertEqual(found["remove"], ["pkg/extra.py", "pkg/more.py"])

    def test_a_selection_that_removes_nothing_or_no_source_file_of_its_own_makes_no_scope_baseline(self):
        self.assertFalse(scope_baseline.applies(plan({"core": ["a.py"], "extra": ["b.py"]}, ["core", "extra"], [])))
        self.assertFalse(scope_baseline.applies(plan({"core": ["a.py"], "group": []}, ["core"], ["group"])))
        self.assertFalse(scope_baseline.applies(plan({"core": ["a.py"], "extra": ["a.py"]}, ["core"], ["extra"])))
        self.assertFalse(scope_baseline.applies(plan({"core": ["a.py"], "extra": ["b.c"]}, ["core"], ["extra"], carry=["b.c"])))

    def test_a_resource_file_goes_where_the_lending_rule_gives_it_to_removed_capabilities_alone(self):
        made = plan({"core": ["pkg/core.py"], "zoo": ["zoo/models.py"], "both": ["mix/a.py"], "gone": ["mix/b.py"]},
                    ["core", "both"], ["zoo", "gone"],
                    configuration=["zoo/base.yaml", "zoo/deep/more.yaml", "pkg/data.json", "mix/shared.txt", "setup.cfg",
                                   "zoo/carried.yaml"],
                    carry=["zoo/carried.yaml"])
        found = scope_baseline.lists(made)
        # Beside removed source alone: gone. Beside kept source, at the top, or carried: they stay.
        self.assertEqual(found["resources"], {"zoo/base.yaml": ["zoo"], "zoo/deep/more.yaml": ["zoo"]})
        self.assertEqual(found["remove"], ["mix/b.py", "zoo/base.yaml", "zoo/deep/more.yaml", "zoo/models.py"])

    def test_a_carried_file_that_left_with_its_capability_is_out_of_the_tree_as_it_is_out_of_every_candidate(self):
        # Before: a table that a kept script loads lay under a removed capability's path and was carried. The plan
        # left it out of the edition with its capability (selection.carry_left_out), so no candidate held it; the
        # tree kept it, being measured as carried and so none of the resources. Every check passed in the tree
        # and failed on every candidate, and neither a trial nor the scope baseline named what to keep.
        made = plan({"core": ["pkg/core.py"], "tools": ["tools/build.py"]}, ["core"], ["tools"],
                    carry=["tools/codes.json", "pkg/table.json"], configuration=["tools/notes.yaml"])
        made["capabilities"][1]["paths"] = ["tools"]
        made["selection"]["carry_left_out"] = ["tools/codes.json"]
        found = scope_baseline.lists(made)
        self.assertEqual(found["resources"], {"tools/codes.json": ["tools"], "tools/notes.yaml": ["tools"]})
        self.assertEqual(found["remove"], ["tools/build.py", "tools/codes.json", "tools/notes.yaml"])
        self.assertEqual(found["untouched"], ["pkg/table.json"])  # the carried file that stays is not touched
        # A plan that leaves no carried file out reads as it did.
        made["selection"].pop("carry_left_out")
        self.assertEqual(scope_baseline.lists(made)["resources"], {"tools/notes.yaml": ["tools"]})
        # A capability that holds tables alone and no source: its carried table leaves with it, and that is
        # reason enough for a tree (before, no tree was made and the same failure came back unnamed).
        tables = plan({"core": ["pkg/core.py"], "codes": []}, ["core"], ["codes"], carry=["codes/table.json"])
        tables["capabilities"][1]["paths"] = ["codes"]
        self.assertFalse(scope_baseline.applies(tables))  # carried and in every candidate: nothing to leave out
        tables["selection"]["carry_left_out"] = ["codes/table.json"]
        self.assertTrue(scope_baseline.applies(tables))
        self.assertEqual((scope_baseline.lists(tables)["remove"], scope_baseline.lists(tables)["resources"]),
                         (["codes/table.json"], {"codes/table.json": ["codes"]}))

    def kept_whole(self, removed=("gone",)):
        """A plan that keeps the capability ``whole`` as the original's (both of its source files carried, its
        empty __init__.py not), writes ``core`` and ``half`` (half of whose files are carried) and removes ``gone``."""
        made = plan({"core": ["pkg/core.py"], "whole": ["lib/a.py", "lib/__init__.py", "mix/w.py"],
                     "half": ["half/x.py", "half/y.py"], "gone": ["gone/g.py", "mix/g.py"]},
                    ["core", "whole", "half", *(name for name in ("gone",) if name not in removed)], list(removed),
                    carry=["lib/a.py", "mix/w.py", "half/x.py", "lib/carried.json"],
                    configuration=["lib/table.json", "lib/deep/more.json", "lib/carried.json", "lib/frozen.json", "pkg/data.json",
                                   "half/half.json", "mix/shared.txt", "gone/gone.yaml", "top.cfg", "lone/notes.yaml"])
        made["inventory"] = {path: {"lines": 0 if path == "lib/__init__.py" else 3} for path in made["inventory"]}
        return made

    def test_a_file_beside_capabilities_kept_whole_goes_where_no_author_is_lent_it(self):
        # Before: kept whole as the original's, a capability has no author, so nobody is lent the files beside its
        # source and no candidate holds them; the tree kept them. A check of the kept code that reads its table
        # passed in the tree and in a trial and failed on every candidate.
        made = self.kept_whole()
        self.assertEqual(scope_baseline.kept_whole(made), {"whole"})  # half has a file left to write: it has an author
        found = scope_baseline.lists(made, protected=["lib/frozen.json"])
        self.assertEqual(found["kept"], {
            "lib/__init__.py": ["whole"],     # its own file that holds nothing and is not carried: nobody writes it
            "lib/deep/more.json": ["whole"],  # below its source, in a directory without source of its own
            "lib/table.json": ["whole"],      # beside its source
            "mix/shared.txt": ["whole"]})     # beside its source and a removed capability's: no author is lent it either
        # What stays: what is carried or the verifier's, what lies beside source an author writes, and what no rule
        # hands out (a file at the top, a directory without source above it: the scope check's own class).
        self.assertEqual(found["resources"], {"gone/gone.yaml": ["gone"]})
        self.assertEqual(found["source"], {"gone/g.py": ["gone"], "mix/g.py": ["gone"]})
        self.assertEqual(found["remove"], ["gone/g.py", "gone/gone.yaml", "lib/__init__.py", "lib/deep/more.json",
                                           "lib/table.json", "mix/g.py", "mix/shared.txt"])
        for stays in ("lib/carried.json", "lib/frozen.json", "pkg/data.json", "half/half.json", "top.cfg", "lone/notes.yaml"):
            self.assertNotIn(stays, found["remove"])
        # It is reason enough for a tree, also where the selection removes nothing.
        all_kept = self.kept_whole(removed=())
        self.assertTrue(scope_baseline.applies(all_kept))
        self.assertEqual(scope_baseline.lists(all_kept)["remove"], ["lib/__init__.py", "lib/deep/more.json", "lib/frozen.json",
                                                                    "lib/table.json"])
        # Carried with their capability, the files are in every candidate: nothing is left out, and no tree is made.
        all_kept["manifest"]["carry"] += ["lib/__init__.py", "lib/deep/more.json", "lib/frozen.json", "lib/table.json"]
        self.assertEqual((scope_baseline.kept_alone(all_kept), scope_baseline.applies(all_kept)), ({}, False))
        # Whether a tree is made is one answer with what it would leave out: asked with the seal's files, a file
        # beside kept code that the seal keeps in every candidate makes none. (Before, the plan's own answer was
        # taken, and a tree that left nothing out was built, prepared and run.) The files are asked for only
        # where they decide it.
        sealed = ["lib/__init__.py", "lib/deep/more.json", "lib/frozen.json", "lib/table.json"]
        only_kept = self.kept_whole(removed=())
        self.assertEqual((scope_baseline.applies(only_kept), scope_baseline.applies(only_kept, sealed),
                          scope_baseline.applies(only_kept, lambda: sealed), scope_baseline.applies(only_kept, sealed[:3]),
                          scope_baseline.lists(only_kept, sealed)["remove"]), (True, False, False, True, []))
        asked = []
        self.assertTrue(scope_baseline.applies(self.kept_whole(), lambda: asked.append(1) or sealed))  # something is removed
        self.assertEqual(asked, [])
        # A plan that keeps no capability whole reads as it did: the key is there and empty.
        plain = plan({"core": ["pkg/core.py"], "zoo": ["zoo/models.py"]}, ["core"], ["zoo"], configuration=["zoo/base.yaml"])
        self.assertEqual(scope_baseline.lists(plain), {"source": {"zoo/models.py": ["zoo"]}, "resources": {"zoo/base.yaml": ["zoo"]},
                                                       "kept": {}, "remove": ["zoo/base.yaml", "zoo/models.py"], "untouched": []})

    def test_what_lies_under_a_kept_capability_s_own_paths_goes_whatever_kind_of_file_it_is(self):
        # The lending rule hands out counted resource files beside source, and never one in a directory whose
        # name starts with a dot; a document, an image and a launcher's file below the top are not counted at
        # all. Under a capability an author writes that is the author's matter. Under one kept whole nobody
        # brings them: before, they stayed in the tree and were in no candidate.
        made = self.kept_whole()
        for node, paths in zip(made["capabilities"], (["pkg"], ["lib", "mix/w.py"], ["half"], ["gone", "mix/g.py"])):
            node["paths"] = paths
        made["size_measurement"]["inventory"].update({name: {"category": "configuration"} for name in (
            "lib/.cache/codes.json", "pkg/.cache/codes.json", "lib/pytest.ini")})
        made["size_measurement"]["excluded_files"] = {
            "lib/schema.md": {"category": "documentation"}, "lib/icon.png": {"category": "binary_asset"},
            "lib/Makefile": {"category": "launcher_configuration"}, "lib/hook.py": {"category": "tool_file"},
            "lib/test_a.py": {"category": "test"}, "lib/package.json": {"category": "verifier_configuration"},
            "pkg/schema.md": {"category": "documentation"}, "README.md": {"category": "documentation"},
            "gone/schema.md": {"category": "documentation"}}
        found = scope_baseline.kept_alone(made)
        self.assertEqual({name: found[name] for name in found if name not in (
            "lib/__init__.py", "lib/deep/more.json", "lib/frozen.json", "lib/table.json", "mix/shared.txt")}, {
            "lib/.cache/codes.json": ["whole"], "lib/Makefile": ["whole"], "lib/hook.py": ["whole"],
            "lib/icon.png": ["whole"], "lib/schema.md": ["whole"]})
        # Not a test, not a file that is the verifier's by its own name (both are in every candidate), and nothing
        # under a capability an author writes, under a removed one or under none.
        for stays in ("lib/test_a.py", "lib/package.json", "lib/pytest.ini", "pkg/schema.md", "pkg/.cache/codes.json",
                      "README.md", "gone/schema.md"):
            self.assertNotIn(stays, found)
        self.assertEqual(scope_baseline.kept_alone(made, spared=["lib/Makefile"]).get("lib/Makefile"), None)  # the seal's
        # A broader path of a capability an author writes over the same directory: the file is under its paths too.
        made["capabilities"][0]["paths"] = ["."]
        self.assertNotIn("lib/schema.md", scope_baseline.kept_alone(made))

    def test_what_lies_under_a_removed_capability_s_own_paths_leaves_with_it_whatever_kind_of_file_it_is(self):
        # The tree left out a removed capability's source and the resource files beside it. A document, an image,
        # a launcher's file below the top or a counted file in a directory whose name starts with a dot stayed,
        # and no candidate holds one: nobody writes for a capability that is not in the edition.
        made = plan({"core": ["pkg/core.py"], "gone": ["gone/g.py"], "docs": []}, ["core"], ["gone", "docs"],
                    configuration=["gone/data.yaml", "gone/.cache/codes.json", "pkg/.cache/codes.json", "gone/pytest.ini",
                                   "manual/terms.yaml"])
        for node, paths in zip(made["capabilities"], (["pkg"], ["gone"], ["manual", "pkg/guide.md"])):
            node["paths"] = paths
        made["size_measurement"]["excluded_files"] = {
            "gone/schema.md": {"category": "documentation"}, "gone/icon.png": {"category": "binary_asset"},
            "gone/Makefile": {"category": "launcher_configuration"}, "gone/hook.py": {"category": "tool_file"},
            "gone/test_g.py": {"category": "test"}, "gone/package.json": {"category": "verifier_configuration"},
            "manual/index.md": {"category": "documentation"}, "pkg/guide.md": {"category": "documentation"},
            "pkg/schema.md": {"category": "documentation"}, "README.md": {"category": "documentation"}}
        found = scope_baseline.lists(made)
        self.assertEqual(found["source"], {"gone/g.py": ["gone"]})
        self.assertEqual(found["resources"], {
            "gone/data.yaml": ["gone"],          # beside its source: as it always went
            "gone/.cache/codes.json": ["gone"],  # counted, and never handed out by place
            "gone/Makefile": ["gone"], "gone/hook.py": ["gone"], "gone/icon.png": ["gone"], "gone/schema.md": ["gone"],
            # A capability of documents alone: nothing of it is source, and all of it leaves with it.
            "manual/index.md": ["docs"], "manual/terms.yaml": ["docs"]})
        # What stays: a test and the verifier's own files (in every candidate), a file under the paths of a kept
        # capability too (the guide the removed one names lies in the core's directory), and what lies under no
        # capability's paths.
        for stays in ("gone/test_g.py", "gone/package.json", "gone/pytest.ini", "pkg/guide.md", "pkg/schema.md",
                      "pkg/.cache/codes.json", "README.md"):
            self.assertNotIn(stays, found["remove"])
        self.assertEqual(found["remove"], sorted([*found["source"], *found["resources"]]))
        # Where a file lies decides before whose paths it is under: a table under a removed capability's path
        # that lies beside source an author writes is lent to that author, and stays.
        placed = plan({"core": ["pkg/core.py", "store/s.py"], "tables": []}, ["core"], ["tables"],
                      configuration=["store/tables/t.yaml", "store/tables/.hidden/u.yaml"])
        for node, paths in zip(placed["capabilities"], (["pkg", "store/s.py"], ["store/tables"])):
            node["paths"] = paths
        self.assertEqual(scope_baseline.lists(placed)["remove"], ["store/tables/.hidden/u.yaml"])  # which the place hands to nobody
        # Documents and images leave a tree that is made, and make none by themselves: a tree costs a run of every
        # retained check, and hardly any check reads one. A counted file under those paths does make one; asked
        # with the seal's files, one that the seal keeps makes none.
        only_docs = plan({"core": ["pkg/core.py"], "docs": []}, ["core"], ["docs"])
        only_docs["capabilities"][1]["paths"] = ["manual"]
        self.assertFalse(scope_baseline.applies(only_docs))  # nothing lies there
        only_docs["size_measurement"]["excluded_files"] = {"manual/index.md": {"category": "documentation"},
                                                           "manual/logo.png": {"category": "binary_asset"}}
        self.assertEqual((scope_baseline.applies(only_docs), scope_baseline.lists(only_docs)["remove"]),
                         (False, ["manual/index.md", "manual/logo.png"]))
        # Quiet are documents and pictures, by their kind. Any other file the measurement leaves out as a binary
        # asset makes a tree as a counted file does: kept code loads a shared object, a WebAssembly module or a
        # font by design, no author can write one, and without a tree its check's failure on every candidate
        # read as the candidates'. (The whole class was quiet.)
        for name, makes in (("manual/logo.png", False), ("manual/Photo.JPG", False), ("manual/icon.ico", False),
                            ("manual/_speed.so", True), ("manual/native.wasm", True), ("manual/font.woff2", True),
                            ("manual/manual.pdf", True), ("manual/clip.mp4", True)):
            loaded = plan({"core": ["pkg/core.py"], "docs": []}, ["core"], ["docs"])
            loaded["capabilities"][1]["paths"] = ["manual"]
            loaded["size_measurement"]["excluded_files"] = {"manual/index.md": {"category": "documentation"},
                                                            name: {"category": "binary_asset"}}
            self.assertEqual((scope_baseline.applies(loaded), scope_baseline.lists(loaded)["remove"]),
                             (makes, sorted(["manual/index.md", name])), name)
        only_docs["size_measurement"]["inventory"]["manual/.terms/t.yaml"] = {"category": "configuration"}
        self.assertEqual((scope_baseline.applies(only_docs), scope_baseline.applies(only_docs, ["manual/.terms/t.yaml"]),
                          scope_baseline.lists(only_docs)["remove"]),
                         (True, False, ["manual/.terms/t.yaml", "manual/index.md", "manual/logo.png"]))

    def test_who_gets_a_resource_file_is_what_the_calls_are_lent_and_the_place_only_where_no_call_can_be_read(self):
        # Who gets a resource file in the first implementation is what the calls of the plan's scopes are lent
        # (source_reference.lent, which asks the lending for each scope): one call names a hundred of them, so
        # of 103 tables beside the source an author writes three are lent to none of those calls. The tree does
        # not ask the calls: a repair that names fewer capabilities has room for other files, so a table beside
        # source an author writes stays, also where kept-whole source lies beside it too, and one beside
        # kept-whole source alone goes, which no call of any kind is lent. (When the first calls decided, the
        # three left the tree, and a table of a kept-whole dependency that the first call was lent stayed.)
        from unittest.mock import patch
        from nanolize.source_reference import MAX_RESOURCES, describe, lent
        tables = ["mix/t%03d.json" % number for number in range(MAX_RESOURCES + 3)]
        made = plan({"core": ["mix/core.py"], "whole": ["mix/w.py", "lib/l.py"]}, ["core", "whole"], [],
                    carry=["mix/w.py", "lib/l.py"], configuration=[*tables, "lib/own.json"])
        made["inventory"] = {path: {"lines": 3} for path in made["inventory"]}
        self.assertEqual(lent(made), set(tables[:MAX_RESOURCES]))
        # The seal's file is lent to nobody, and takes its place among the hundred all the same: as the call names them.
        self.assertEqual(lent(made, withheld=tables[:1]), set(tables[1:MAX_RESOURCES]))
        self.assertEqual(scope_baseline.kept_alone(made), {"lib/own.json": ["whole"]})
        # What a call is lent, of any kind: the tables beside the source its author writes, never the one beside
        # the kept-whole capability alone, whether the call names that capability, depends on it or names nothing.
        made["manifest"]["capabilities"] = [{"id": "core", "depends_on": ["whole"]}, {"id": "whole"}]
        seal = {"protected_files": [], "frozen_test_modules": []}
        self.assertEqual(describe(made, ["core"], sealed=seal)["resources"], tables[:MAX_RESOURCES])
        for names in (["core"], ["whole"], ["core", "whole"], None):
            self.assertNotIn("lib/own.json", (describe(made, names, sealed=seal) or {}).get("files") or (), names)
        self.assertEqual(scope_baseline.kept_alone(made), {"lib/own.json": ["whole"]})  # with the dependency too
        # A plan whose scopes cannot be read cannot say its calls. For it the place answers: what lies beside
        # source an author writes counts as lent and stays in the tree, which is the side that claims nothing.
        with patch("nanolize.scopes.partition", side_effect=KeyError("tokens")):
            self.assertEqual(lent(made), set(tables))
            self.assertEqual(lent(made, withheld=tables[:1]), set(tables[1:]))
            self.assertEqual(scope_baseline.kept_alone(made), {"lib/own.json": ["whole"]})

    def test_a_missing_file_that_goes_with_kept_code_is_named_with_the_capabilities_it_goes_with(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        made = self.kept_whole()
        files = [*(name for node in made["capabilities"] for name in node["files"]), *made["size_measurement"]["inventory"]]
        write(temporary.name, {name: "" for name in files})
        found, _, report, project = scope_baseline.strip(temporary.name, sorted(set(files)), made)
        self.assertEqual(report["totals"]["kept_files_left_out"], 5)  # with lib/frozen.json, which no seal spares here
        said = scope_baseline.missing("FileNotFoundError: [Errno 2] No such file or directory: '/job/tree/lib/table.json'",
                                      project, found, made)
        # The capability is kept already: what a candidate lacks is the file, and that is what is said. (The path is
        # the tree's own, as an interpreter writes it: before, only a path from the top of the tree, or the end of
        # one, was read, and a file that could not be opened was named by nothing.)
        self.assertEqual(said, {"file": "lib/table.json", "capabilities": [], "kept_with": ["whole"]})
        self.assertEqual(scope_baseline.missing("could not read deep/more.json", project, found, made),
                         {"file": "lib/deep/more.json", "capabilities": [], "kept_with": ["whole"]})
        # A path that ends with the whole path of no file the tree leaves out names nothing.
        self.assertIsNone(scope_baseline.missing("No such file: '/job/tree/other/place/g.py'", project, found, made))
        # A removed capability's file is named as it was.
        self.assertEqual(scope_baseline.missing("open('gone/gone.yaml') failed", project, found, made),
                         {"file": "gone/gone.yaml", "capabilities": ["gone"]})

    def test_a_runner_file_is_the_verifiers_whole_only_where_its_section_is_all_it_holds(self):
        # What integration keeps of a shared runner file is its test runner's section. Where the file holds
        # nothing else, every candidate holds all of it; where it holds other settings, a candidate holds the
        # section alone, so the file is not kept and the tree holds what integration writes.
        for name, text, more in (
                ("setup.cfg", "[tool:pytest]\naddopts = -q\n", False),
                ("setup.cfg", "# the runner's settings\n\n; and nothing else\n[tool:pytest]\naddopts = -q\n", False),
                ("setup.cfg", "[metadata]\nname = lib\n\n[tool:pytest]\naddopts = -q\n", True),
                ("tox.ini", "[pytest]\naddopts = -q\n", False),
                ("tox.ini", "[pytest]\naddopts = -q\n\n[flake8]\nmax-line-length = 100\n", True),
                ("pyproject.toml", '[tool.pytest.ini_options]\naddopts = "-q"\n', False),
                ("pyproject.toml", '[project]\nname = "lib"\n\n[tool.pytest.ini_options]\naddopts = "-q"\n', True)):
            self.assertEqual(scope_baseline._beyond_section(name, text.encode()), more, (name, text))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        write(temporary.name, {"lib/a.py": "A = 1\n", "pkg/core.py": "C = 1\n", "lib/tox.ini": "[pytest]\naddopts = -q\n",
                               "lib/setup.cfg": "[metadata]\nname = lib\n\n[tool:pytest]\naddopts = -q\n",
                               "pkg/setup.cfg": "[metadata]\nname = pkg\n\n[tool:pytest]\naddopts = -q\n"})
        made = plan({"core": ["pkg/core.py"], "whole": ["lib/a.py"]}, ["core", "whole"], [], carry=["lib/a.py"],
                    configuration=["lib/tox.ini", "lib/setup.cfg", "pkg/setup.cfg"])
        made["inventory"], made["root"] = {path: {"lines": 3} for path in made["inventory"]}, temporary.name
        keeps = scope_baseline.verifier_keeps(made)
        self.assertEqual([keeps(name) for name in ("lib/tox.ini", "lib/setup.cfg", "lib/a.py")], [True, False, False])
        self.assertEqual((keeps.part("lib/tox.ini"), keeps.part("lib/setup.cfg"), keeps.part("lib/a.py")),
                         (None, "[tool:pytest]\naddopts = -q\n", None))
        found = scope_baseline.lists(made)
        # Beside the kept-whole capability: left out but for its section, and reason enough for a tree. Beside
        # source an author writes the same file is the author's matter and stays as it is.
        self.assertEqual((found["kept"], found["sections"], scope_baseline.applies(made)),
                         ({"lib/setup.cfg": ["whole"]}, {"lib/setup.cfg": "[tool:pytest]\naddopts = -q\n"}, True))
        # The tree's files: the section in the file's place, and the file is none of those taken out.
        lists, edits, report, _ = scope_baseline.strip(temporary.name, sorted(
            ["lib/a.py", "pkg/core.py", "lib/tox.ini", "lib/setup.cfg", "pkg/setup.cfg"]), made)
        self.assertEqual((lists["remove"], edits, report["totals"]["sections_kept"]),
                         ([], {"lib/setup.cfg": b"[tool:pytest]\naddopts = -q\n"}, 1))
        # A plan without such a file has no such key, and its lists read as they did.
        made["size_measurement"]["inventory"].pop("lib/setup.cfg")
        self.assertEqual(scope_baseline.lists(made), {"source": {}, "resources": {}, "kept": {}, "remove": [], "untouched": ["lib/a.py"]})

    def test_the_rule_is_asked_and_its_limit_for_one_call_cuts_no_answer(self):
        from nanolize.source_reference import MAX_RESOURCES, resources
        files = ["zoo/%03d.yaml" % number for number in range(MAX_RESOURCES + 30)]
        made = plan({"core": ["pkg/core.py"], "zoo": ["zoo/models.py"]}, ["core"], ["zoo"], configuration=files)
        self.assertEqual(len(resources(made, ["zoo"])), MAX_RESOURCES)  # one call names so many and no more
        self.assertEqual(sorted(scope_baseline.lists(made)["resources"]), files)
        # And it is the rule's answer, file by file, where one call is not cut.
        small = plan({"core": ["pkg/core.py"], "zoo": ["zoo/models.py"]}, ["core"], ["zoo"], configuration=files[:7])
        self.assertEqual(sorted(scope_baseline.lists(small)["resources"]), resources(small, ["zoo"]))
        # One place says who a file lies beside (beside), and what a call is lent is read off it.
        from nanolize.source_reference import beside
        self.assertEqual(beside(small), {name: {"zoo"} for name in files[:7]})
        self.assertEqual(beside(made), {name: {"zoo"} for name in files})  # every file: nothing is cut there
        self.assertEqual([name for name, near in beside(made).items() if "zoo" in near][:MAX_RESOURCES], resources(made, ["zoo"]))


def repository(root, files):
    write(root, files)
    for arguments in (["init", "--quiet", "--initial-branch=main"], ["add", "--all"],
                      ["-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "--quiet", "-m", "original"]):
        subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True)
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


class TreeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve() / "repo"
        self.files = {**FILES, "pkg/data/zoo.yaml": "a: 1\n", "tests/test_pkg.py": "import pkg.gone\n", "README.md": "x\n"}
        self.commit = repository(self.root, self.files)
        self.plan = plan({"core": sorted(set(FILES) - REMOVED), "gone": sorted(REMOVED) + ["pkg/data/models.py"]},
                         ["core"], ["gone"], configuration=["pkg/data/zoo.yaml"])

    def test_the_tree_lacks_a_carried_file_that_left_with_its_capability(self):
        # A table under the removed capability's path, carried, and left out of the edition with it: the tree is
        # what a candidate holds of the original, so it lacks the table too (before, the tree kept it).
        (self.root / "pkg/data/table.json").write_text("{}\n")
        for arguments in (["add", "--all"], ["-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "--quiet", "-m", "table"]):
            subprocess.run(["git", "-C", str(self.root), *arguments], check=True, capture_output=True)
        commit = subprocess.run(["git", "-C", str(self.root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        made = {**self.plan, "manifest": {"carry": ["pkg/data/table.json"]},
                "selection": {**self.plan["selection"], "carry_left_out": ["pkg/data/table.json"]}}
        tree = self.root.parent / "scope-baseline-left"
        found, _, _ = scope_baseline.build(self.root, commit, tree, made)
        self.addCleanup(scope_baseline.remove, self.root, tree)
        self.assertFalse((tree / "pkg/data/table.json").exists())
        self.assertIn("pkg/data/table.json", found["remove"])
        # The same plan without the note of what was left out keeps it, as a carried file that every candidate holds.
        made["selection"].pop("carry_left_out")
        kept = self.root.parent / "scope-baseline-kept"
        scope_baseline.build(self.root, commit, kept, made)
        self.addCleanup(scope_baseline.remove, self.root, kept)
        self.assertTrue((kept / "pkg/data/table.json").exists())

    def test_the_tree_is_a_worktree_of_the_repository_with_the_removed_files_out_and_one_clean_commit(self):
        tree = self.root.parent / "scope-baseline"
        found, report, project = scope_baseline.build(self.root, self.commit, tree, self.plan)
        self.addCleanup(scope_baseline.remove, self.root, tree)
        held = sorted(path.relative_to(tree).as_posix() for path in tree.rglob("*") if path.is_file() and path.name != ".git")
        # A test and a document stay, whatever they import; the data file beside removed source alone goes with it.
        self.assertEqual(held, sorted(set(self.files) - REMOVED - {"pkg/data/zoo.yaml"}))
        self.assertEqual(found["resources"], {"pkg/data/zoo.yaml": ["gone"]})
        self.assertEqual((tree / "pkg/__init__.py").read_text(), STRIPPED_INIT)
        self.assertFalse((tree / "pkg/gone_pkg").exists())  # a directory that holds nothing any more
        git = lambda *arguments: subprocess.run(["git", "-C", str(tree), *arguments], capture_output=True, text=True).stdout
        self.assertEqual(git("status", "--porcelain"), "")
        self.assertEqual(git("rev-parse", "HEAD~1").strip(), self.commit)
        self.assertEqual(report["head"], git("rev-parse", "HEAD").strip())
        self.assertEqual(git("rev-parse", "--git-common-dir").strip(), str(self.root / ".git"))
        totals = report["totals"]
        self.assertEqual((totals["files_changed"], totals["statements_removed"], totals["statements_shortened"],
                          totals["all_edits"], totals["violations"], totals["violations_at_import"], totals["removed_source"],
                          totals["removed_resources"]),
                         (5, 9, 6, 4, 3, 2, 8, 1))
        self.assertEqual([(item["path"], item["line"], item["name"], item["capabilities"], item["at_import"])
                          for item in report["violations"]],
                         [("pkg/__init__.py", 25, "lazy", ["gone"], False), ("pkg/uses.py", 1, "used_name", ["gone"], True),
                          ("pkg/uses.py", 3, "pkg.gone_mod", ["gone"], True)])
        self.assertEqual(report["namespaces"], ["pkg.ns"])
        # One kept file still imports removed code where it is imported: it cannot be imported in this tree,
        # so what fails in it cannot be said to fail for the scope, check by check.
        self.assertEqual((report["blocking"], report["sound"]), ({"pkg/uses.py": ["pkg.gone", "pkg.gone_mod"]}, False))
        # The original's own checkout is as it was.
        self.assertTrue((self.root / "pkg/gone.py").is_file())
        scope_baseline.remove(self.root, tree)
        self.assertFalse(tree.exists())
        self.assertNotIn("scope-baseline", subprocess.run(["git", "-C", str(self.root), "worktree", "list"],
                                                          capture_output=True, text=True).stdout)

    def test_removing_the_tree_leaves_every_other_worktree_of_the_repository_listed(self):
        # The repository is the user's. A worktree of theirs whose folder is not there at the moment (a disk that
        # is not mounted) is still theirs. Before: ``remove`` ran ``git worktree prune``, which dropped it: with
        # its folder back, Git no longer knew it ("not a git repository"), its HEAD and its index gone.
        git = lambda *arguments, cwd=self.root: subprocess.run(["git", "-C", str(cwd), *arguments], capture_output=True, text=True)
        theirs, away = self.root.parent / "users-worktree", self.root.parent / "not-mounted"
        self.assertEqual(git("worktree", "add", "--quiet", "--detach", str(theirs)).returncode, 0)
        theirs.rename(away)
        tree = self.root.parent / "scope-baseline"
        scope_baseline.remove(self.root, tree)  # a tree that is not there: what every run begins with
        scope_baseline.build(self.root, self.commit, tree, self.plan)
        scope_baseline.remove(self.root, tree)
        listed = git("worktree", "list", "--porcelain").stdout
        self.assertIn("worktree " + str(theirs) + "\n", listed)
        self.assertNotIn("scope-baseline", listed)
        away.rename(theirs)
        self.assertEqual((git("status", "--porcelain", cwd=theirs).returncode, git("rev-parse", "HEAD", cwd=theirs).stdout.strip()),
                         (0, self.commit))
        # The job's own tree whose folder went without Git (a job directory that was cleared): removed by its
        # path, with what Git kept of it, and made again in its place. Neither needs a prune.
        scope_baseline.build(self.root, self.commit, tree, self.plan)
        import shutil
        shutil.rmtree(tree)
        self.assertIn("scope-baseline", git("worktree", "list", "--porcelain").stdout)
        scope_baseline.remove(self.root, tree)
        self.assertNotIn("scope-baseline", git("worktree", "list", "--porcelain").stdout)
        scope_baseline.build(self.root, self.commit, tree, self.plan)
        shutil.rmtree(tree)  # and where nothing removed it first, the build takes the place of what Git still lists
        scope_baseline.build(self.root, self.commit, tree, self.plan)
        self.assertEqual(git("status", "--porcelain", cwd=tree).returncode, 0)
        scope_baseline.remove(self.root, tree)
        self.assertEqual(git("worktree", "list", "--porcelain").stdout.count("worktree "), 2)  # the repository and theirs
        # A plain folder at the path, which is no worktree of the repository, goes too.
        tree.mkdir()
        (tree / "left").write_text("x\n")
        scope_baseline.remove(self.root, tree)
        self.assertFalse(tree.exists())
        # A link at the path is no tree of the job: the link goes, and the worktree it leads to stays as it is.
        # (Git, asked to remove the path, follows the link and removes that worktree with what is in it.)
        (theirs / "not-committed").write_text("theirs\n")
        tree.symlink_to(theirs)
        scope_baseline.remove(self.root, tree)
        self.assertFalse(tree.is_symlink())
        self.assertEqual((theirs / "not-committed").read_text(), "theirs\n")
        self.assertIn("worktree " + str(theirs) + "\n", git("worktree", "list", "--porcelain").stdout)

    def test_the_trees_commit_starts_none_of_gits_maintenance_in_the_users_repository(self):
        # A repository that is over Git's own threshold for tidying up after a commit (two packs, a limit of
        # one), and whose settings drop at once what Git finds stale. Before: the commit of the tree started
        # that maintenance, which packed the user's objects again and pruned the worktree whose folder is away.
        git = lambda *arguments: subprocess.run(["git", "-C", str(self.root), *arguments], capture_output=True, text=True)
        packs = lambda: sorted(path.name for path in (self.root / ".git" / "objects" / "pack").glob("*.pack"))
        git("repack", "-q")
        git("-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "--quiet", "--allow-empty", "-m", "later")
        git("repack", "-q")
        before = packs()
        self.assertEqual(len(before), 2)
        for key, value in (("gc.autoPackLimit", "1"), ("gc.autoDetach", "false"), ("gc.worktreePruneExpire", "now")):
            git("config", key, value)
        theirs = self.root.parent / "users-worktree"
        git("worktree", "add", "--quiet", "--detach", str(theirs))
        theirs.rename(self.root.parent / "not-mounted")
        tree = self.root.parent / "scope-baseline"
        scope_baseline.build(self.root, self.commit, tree, self.plan)
        scope_baseline.remove(self.root, tree)
        self.assertIn("worktree " + str(theirs) + "\n", git("worktree", "list", "--porcelain").stdout)
        self.assertEqual(packs(), before)

    def test_a_carried_or_verifier_owned_file_is_neither_left_out_nor_edited(self):
        tree = self.root.parent / "scope-baseline"
        found, report, _ = scope_baseline.build(self.root, self.commit, tree, self.plan,
                                                protected=["pkg/gone_sub.py", "pkg/mixed.py"])
        self.addCleanup(scope_baseline.remove, self.root, tree)
        self.assertTrue((tree / "pkg/gone_sub.py").is_file())
        self.assertEqual((tree / "pkg/mixed.py").read_text(), FILES["pkg/mixed.py"])
        self.assertEqual(report["refused"], [{"path": "pkg/mixed.py", "edits": 1}])
        # It still imports the removed module where it is imported, like the file that uses a removed name there:
        # neither can be imported in the tree, so a check that fails with that module says nothing of its needs.
        self.assertEqual(report["blocking"], {"pkg/mixed.py": ["pkg.gone"], "pkg/uses.py": ["pkg.gone", "pkg.gone_mod"]})
        self.assertIn("from . import gone_sub, kept_sub\n", (tree / "pkg/__init__.py").read_text())


def row(name, then, now, status="regressed", ended="failed", exit_code=1, **more):
    return {"name": name, "scope": "retained", "status": status, "baseline": {"case_status": then},
            "current": {"status": ended, "exit_code": exit_code, "case_status": now, "stdout": more.pop("stdout", ""),
                        "stderr": more.pop("stderr", "")}, **more}


class ReadingTests(unittest.TestCase):
    def test_what_fails_in_the_tree_is_the_criteria_that_regressed_with_the_cases_they_lost(self):
        report = {"checks": [
            row("a", {"t::one": "passed", "t::two": "passed", "t::three": "failed"}, {"t::one": "passed", "t::two": "failed"}),
            row("b", None, None, stderr="Error"),
            row("c", {"t::x": "passed"}, {"t::x": "passed"}, status="passed"),
            row("d", {"t::x": "passed"}, {}, status="unverified", reason="verification_output_incomplete"),
            row("e", {"t::x": "passed"}, {}, status="preexisting_failure", criterion=False),
            {**row("f", {"t::x": "passed"}, {}), "scope": "retired"},
            # Regressed without a verdict of the run: out of time, not started, the verifier's cases held back.
            row("g", {"t::x": "passed"}, {}, ended="timed_out", exit_code=None),
            row("h", {"t::x": "passed"}, {}, ended="execution_failed", exit_code=None),
            row("i", {"t::x": "passed"}, {"t::x": "passed"}, ended="passed", exit_code=0, reason="check_report_not_trusted")]}
        failed, undecided = scope_baseline.failing(report)
        self.assertEqual({name: (item["cases"], item["exit_code"]) for name, item in failed.items()},
                         {"a": (["t::two"], 1), "b": (None, 1)})
        self.assertEqual(undecided, ["d", "g", "h", "i"])
        self.assertEqual(scope_baseline.passing(report), {"c"})

    def test_a_scenarios_run_is_read_by_what_its_cases_showed_in_place_of_the_originals(self):
        # Such a run prints nothing itself: what names the missing module is what a case showed.
        scenario = row("s", {"s::one": "passed"}, {"s::one": "failed"})
        scenario["current"]["case_assertions"] = {"s::one": "expected returns 1 / got raises ModuleNotFoundError: "
                                                            "No module named 'pkg.gone'"}
        failed, _ = scope_baseline.failing({"checks": [scenario]})
        self.assertIn("No module named 'pkg.gone'", failed["s"]["output"])

    def test_what_the_unchanged_original_shows_too_is_not_the_scopes(self):
        found = {"a": {"cases": ["one", "two"], "output": ""}, "b": {"cases": None, "output": ""},
                 "c": {"cases": ["one"], "output": ""}, "d": {"cases": ["one"], "output": ""}}
        control = {"a": {"cases": ["two"], "output": ""}, "b": {"cases": None, "output": ""},
                   "c": {"cases": ["one", "other"], "output": ""}}
        left, other = scope_baseline.confirmed(found, control)
        self.assertEqual({name: item["cases"] for name, item in left.items()}, {"a": ["one"], "d": ["one"]})
        self.assertEqual(other, ["b", "c"])
        # A check whose run on the unchanged original gave no verdict (it ran out of time there) is not confirmed.
        left, other = scope_baseline.confirmed(found, control, ["d"])
        self.assertEqual((sorted(left), other), (["a"], ["b", "c", "d"]))

    def test_what_fails_in_the_tree_once_and_not_twice_is_not_the_scopes(self):
        # Before: one run in the tree. A check that failed there once for the machine, and passed on the
        # unchanged original, was the scope's for the whole job.
        one = lambda cases, exit_code=1, digests=("a", "b"): {"cases": cases, "exit_code": exit_code,
                                                              "digests": list(digests) if digests else None, "output": ""}
        found = {"twice": one(["x", "y"]), "once": one(["x"]), "other-cases": one(["x"]), "whole": one(None),
                 "whole-once": one(None), "another-exit": one(None), "printed": one(None, 0), "printed-other": one(None, 0),
                 "no-verdict": one(["x"]), "no-case-lost": one([]), "no-case-another-exit": one([]),
                 "cases-once": one(["x"]), "other-output": one(None, 1, ("a", "b"))}
        again = {"twice": one(["y", "z"]), "other-cases": one(["z"]), "whole": one(None), "another-exit": one(None, 2),
                 "printed": one(None, 0), "printed-other": one(None, 0, ("a", "c")), "no-case-lost": one([]),
                 "no-case-another-exit": one([], 2), "cases-once": one([]), "other-output": one(None, 1, ("a", "c"))}
        left, other = scope_baseline.repeated(found, again, ["no-verdict"])
        # Not shown twice the same way: it passed the second time, lost other cases, ended with another exit status,
        # or ended with 0 and printed something else. (Before the correction the last was kept as attributed, with
        # nothing a candidate could equal, and a check that lost no case in either run was kept whatever its ends.)
        self.assertEqual(other, ["another-exit", "cases-once", "no-case-another-exit", "once", "other-cases",
                                 "printed-other", "whole-once"])
        # Of a check that lost cases, the cases both runs lose; of one that lost none, what both runs printed.
        self.assertEqual({name: (item["cases"], item["digests"]) for name, item in left.items()},
                         {"twice": (["y"], ["a", "b"]), "whole": (None, ["a", "b"]), "printed": (None, ["a", "b"]),
                          "no-case-lost": ([], ["a", "b"]), "other-output": (None, None)})
        # A second run without a verdict says nothing of the check: it is neither kept nor called a chance failure.
        self.assertNotIn("no-verdict", [*left, *other])

    def test_an_output_check_that_ends_with_exit_status_0_in_the_tree_excuses_only_the_same_output(self):
        # The original prints A; the tree prints B and ends with 0 (a listing that lacks what the removed capability
        # registered). Before: the record kept the exit status alone, and a candidate that printed anything else and
        # ended with 0 was excused: an author's own wrong output was the scope's.
        def printed(stdout, exit_code=0, ended="passed"):
            made = row("listing", None, None, ended=ended, exit_code=exit_code)
            made["current"].update(stdout_sha256=stdout, stderr_sha256="e" * 64)
            return made
        entry = {"cases": None, "exit_code": 0, "output_sha256": ["b" * 64, "e" * 64]}
        self.assertTrue(scope_baseline.explains(entry, printed("b" * 64)))    # what the tree printed
        self.assertFalse(scope_baseline.explains(entry, printed("c" * 64)))   # its own wrong output
        self.assertFalse(scope_baseline.explains(entry, printed("b" * 64, 1, "failed")))
        # An entry that keeps no digests (an earlier version's record, a tree that printed two things) excuses none.
        self.assertFalse(scope_baseline.explains({"cases": None, "exit_code": 0}, printed("b" * 64)))
        self.assertFalse(scope_baseline.explains({"cases": None, "exit_code": 0, "output_sha256": None}, printed("b" * 64)))
        # The rule for a run that failed is as it was: the exit status alone (its output holds paths).
        self.assertTrue(scope_baseline.explains({"cases": None, "exit_code": 1}, printed("c" * 64, 1, "failed")))
        # What a comparison's row says is read with its digests, and a run that kept none has none.
        failed, _ = scope_baseline.failing({"checks": [printed("b" * 64), row("plain", None, None)]})
        self.assertEqual({name: item["digests"] for name, item in failed.items()},
                         {"listing": ["b" * 64, "e" * 64], "plain": None})

    def test_a_candidates_failure_is_the_scopes_only_while_it_loses_nothing_beyond_what_the_tree_loses(self):
        then = {"one": "passed", "two": "passed", "three": "passed"}
        by_cases = lambda *cases: {"cases": list(cases), "exit_code": 1}
        self.assertTrue(scope_baseline.explains(by_cases("one", "two"), row("a", then, {"one": "failed", "three": "passed"})))
        self.assertFalse(scope_baseline.explains(by_cases("one"), row("a", then, {"two": "passed"})))  # three is its own
        self.assertFalse(scope_baseline.explains(by_cases("one"), row("a", then, dict(then))))        # it lost no case
        # A check without cases to tell apart: the candidate's run must have ended as the tree's did.
        whole = {"cases": None, "exit_code": 1}
        self.assertTrue(scope_baseline.explains(whole, row("a", None, None)))
        self.assertFalse(scope_baseline.explains(whole, row("a", None, None, exit_code=2)))
        self.assertFalse(scope_baseline.explains(whole, row("a", then, {"one": "failed"})))             # it lost a case
        # No verdict of the candidate's run is ever the scope's: out of time, not started, cases held back.
        for ended, exit_code, reason in (("timed_out", None, None), ("execution_failed", None, None),
                                         ("failed", 1, "check_report_not_trusted")):
            lost = row("a", then, {"one": "failed"}, ended=ended, exit_code=exit_code, **({"reason": reason} if reason else {}))
            self.assertFalse(scope_baseline.explains(by_cases("one"), lost), ended)
            self.assertFalse(scope_baseline.explains(whole, row("a", None, None, ended=ended, exit_code=exit_code,
                                                                **({"reason": reason} if reason else {}))), ended)

    def test_what_is_missing_is_read_from_the_interpreters_message_or_a_path_the_output_writes(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        made = plan({"core": sorted(set(FILES) - REMOVED), "gone": sorted(REMOVED), "zoo": ["zoo/models.py"]},
                    ["core"], ["gone", "zoo"], configuration=["zoo/COCO/base.yaml", "zoo/LVIS/base.yaml", "zoo/one.yaml"])
        write(temporary.name, {**FILES, "zoo/models.py": ""})
        found, _, _, project = scope_baseline.strip(temporary.name, [*FILES, "zoo/models.py", "zoo/COCO/base.yaml",
                                                                    "zoo/LVIS/base.yaml", "zoo/one.yaml"], made)
        read = lambda text: scope_baseline.missing(text, project, found, made)
        self.assertEqual(read("ModuleNotFoundError: No module named 'pkg.gone'"), {"module": "pkg.gone", "capabilities": ["gone"]})
        self.assertEqual(read("ImportError: cannot import name 'g1' from 'pkg' (/x/pkg/__init__.py)"),
                         {"module": "pkg", "name": "g1", "capabilities": ["gone"]})
        self.assertEqual(read("RuntimeError: COCO/base.yaml not available in Model Zoo!"),
                         {"file": "zoo/COCO/base.yaml", "capabilities": ["zoo"]})
        self.assertEqual(read("RuntimeError: zoo/one.yaml not available"), {"file": "zoo/one.yaml", "capabilities": ["zoo"]})
        # Several things named: the first, how many more, and the capabilities of all of them.
        self.assertEqual(read("No module named 'pkg.gone'\nLVIS/base.yaml not available\n./zoo/one.yaml not available"),
                         {"module": "pkg.gone", "capabilities": ["gone", "zoo"], "more": 2})
        # A bare file name is no path: a log line may write the name of any file of that name.
        self.assertIsNone(read("RuntimeError: one.yaml not available"))
        self.assertIsNone(read("INFO pkg.mod:gone.py:12 loading"))
        # A long run of characters that is no path is read once (a pattern that walked back took minutes here).
        self.assertIsNone(read("A" * 200_000 + " " + "ab/" * 60_000))
        # A name two removed files end with, a module that is not the project's, a message without a name: nothing.
        self.assertIsNone(read("RuntimeError: base.yaml not available"))
        self.assertIsNone(read("ModuleNotFoundError: No module named 'yaml'"))
        self.assertIsNone(read("KeyError: 'coco_2017_val_100'"))

    def test_what_a_report_shows_names_no_check_and_no_case(self):
        record = {"status": "failed", "tree": {"removed_source": 3, "files_changed": 1},
                  "checks": {"secret-check-name": {"cases": ["tests/test_x.py::test_secret"], "batch": "original",
                                                   "attributed": True,
                                                   "missing": {"module": "pkg.gone", "capabilities": ["gone"]}},
                             "other-check": {"cases": None, "batch": "designed", "attributed": True, "missing": None}},
                  "violations": [{"path": "pkg/uses.py", "line": 1, "name": "used_name", "removed_module": "pkg.gone",
                                  "capabilities": ["gone"], "at_import": True, "level": "module", "used_at_lines": [4]}]}
        shown = scope_baseline.summary(record, {"secret-check-name": "check-2", "other-check": "check-1"})
        self.assertEqual([item["check"] for item in shown["failing"]], ["check-1", "check-2"])
        self.assertEqual((shown["checks"], shown["attributed"], shown["cases_lost"], shown["removed_capabilities"]),
                         (2, 2, 1, ["gone"]))
        self.assertNotIn("secret", json.dumps(shown))


if __name__ == "__main__":
    unittest.main()
