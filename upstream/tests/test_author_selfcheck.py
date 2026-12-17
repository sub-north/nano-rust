# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An author can check its own drafts before handing them in: what compiles, and what the checks import."""
import ast
import importlib.util
import inspect
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_execution as fixture
from nanolize import author_selfcheck, carried_joins, execution, prompts, repository, rewrite, static_imports


def evidence(*imports):
    return {"checks": [{"name": "unit", "status": "inspected", "imports": [
        {"module": module, "paths": ["o/" + module + ".py"] if original else [], "conditional": conditional}
        for module, original, conditional in imports]}]}


class SelfCheckTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / ".nanolize-rewrite").mkdir()

    def write(self, name, text=""):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def run_check(self, *options):
        done = subprocess.run([sys.executable, "-B", str(self.root / ".nanolize-rewrite" / "selfcheck.py"), *options],
                              cwd=self.root, capture_output=True, text=True, env={"PATH": ""})  # nothing but Python
        return done.returncode, json.loads(done.stdout)

    def knowledge(self, *records):
        """The frozen knowledge's interface records, as the package words them: (path, declarations)."""
        directory = self.root / ".nanolize-rewrite" / "knowledge"
        directory.mkdir(exist_ok=True)
        rows = [{"id": "k-%d" % index, "kind": "interface", "capabilities": ["core"], "status": "reviewed",
                 "statement": "Original declaration/type inventory for " + path + ". Retain existing public callable "
                              "contracts. Exact declarations only, no implementation bodies:\n"
                              + "".join("Signature: " + item + "\n" for item in declarations)}
                for index, (path, declarations) in enumerate(records)]
        rows.append({"id": "k-b", "kind": "behavior", "capabilities": ["core"], "statement": "Signature: not_one(x)"})
        (directory / "contracts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_the_required_imports_are_the_interface_the_checks_use_and_name_no_test(self):
        found = static_imports.required_imports(evidence(
            ("pkg.boxes", True, False), ("pkg.boxes.Boxes", False, False), ("pkg.boxes.area", False, False),
            ("pkg.layers", True, False), ("pkg.optional", True, True), ("numpy", False, False), (".sibling", False, False)))
        self.assertEqual(found, [{"module": "pkg.boxes", "names": ["Boxes", "area"]}, {"module": "pkg.layers", "names": []}])
        self.assertEqual(static_imports.required_imports(None), [])

    def test_only_the_checks_a_selection_retains_ask_an_author_for_imports(self):
        # The scope evidence covers every declared check; one of a capability the selection left out,
        # or one that needs adapting first, is not run on a candidate and asks nothing of its author.
        checks = evidence(("pkg.kept", True, False))["checks"] + [
            {**evidence(("pkg." + name, True, False))["checks"][0], "name": name} for name in ("retired", "mixed", "whole")]
        plan = {"checks": {"retained": [{"name": "unit"}, {"name": "whole"}], "retired": [{"name": "retired"}],
                           "needs_adaptation": [{"name": "mixed"}]}}
        self.assertEqual(author_selfcheck.install(self.root, {"checks": checks}, plan), 2)
        self.assertEqual(json.loads((self.root / ".nanolize-rewrite" / "required-imports.json").read_text()),
                         [{"module": "pkg.kept", "names": []}, {"module": "pkg.whole", "names": []}])
        self.assertEqual(author_selfcheck.install(self.root, {"checks": checks}), 4)  # without a plan: every check

    def test_a_name_a_class_body_binds_by_assignment_is_offered_and_not_called_missing(self):
        author_selfcheck.install(self.root, evidence())
        self.knowledge(("pkg/bar.py", ["Bar.format_num(n)", "Bar.format_size(num, suffix='')", "Bar.status(self)",
                                       "Bar.lock.acquire(self)", "Bar.gone(self)", "Bar.pair(self)", "Bar.undecided(self)",
                                       "Bar.dumps(obj)", "Bar.fallback(self)", "Bar.first(self)", "Bar.rest(self)",
                                       "Bar.run(self, a)"]))
        self.write("pkg/__init__.py")
        self.write("pkg/bar.py", "def format_num(n):\n    return str(n)\n\n"
                                 "class Bar:\n    format_num = staticmethod(format_num)\n"
                                 "    format_size: object = staticmethod(lambda num, suffix='': '')\n"
                                 "    status, pair = property(lambda self: 0), None\n"
                                 "    lock = object()\n    undecided: int\n"
                                 "    from json import dumps\n"
                                 "    try:\n        import nothing\n    except ImportError:\n        fallback = None\n"
                                 "    first, *rest = (len, str, repr)\n"
                                 "    run = None\n    def run(self, a):\n        return a\n")
        code, report = self.run_check("--static")
        found = report["interface_differences"]
        # A name the class body binds without a def is offered, whatever binds it; one it neither
        # declares nor binds is still missing, and an annotation alone binds nothing. A def stands.
        self.assertEqual((code, found["missing_names"], found["changed_parameters"]),
                         (0, [{"file": "pkg/bar.py", "name": "Bar.gone"}, {"file": "pkg/bar.py", "name": "Bar.undecided"}], []))
        # What it holds cannot be read here, and the comparison counts each as a changed signature: said, not hidden.
        self.assertEqual([row["name"] for row in found["bound_not_compared"]],
                         ["Bar.dumps", "Bar.fallback", "Bar.first", "Bar.format_num", "Bar.format_size", "Bar.lock.acquire",
                          "Bar.pair", "Bar.rest", "Bar.status"])

    def test_the_script_reports_what_does_not_compile_and_what_is_missing_and_runs_no_code(self):
        self.assertEqual(author_selfcheck.install(self.root, evidence(
            ("pkg.boxes", True, False), ("pkg.boxes.Boxes", False, False), ("pkg.boxes.area", False, False),
            ("pkg.layers", True, False), ("pkg.star", True, False), ("pkg.star.anything", False, False))), 3)
        self.write("pkg/__init__.py")
        self.write("pkg/boxes.py", "raise SystemExit('this file was executed')\nclass Boxes: pass\n")
        self.write("pkg/star.py", "from ._impl import *\n")
        self.write("pkg/broken.py", "def (\n")
        code, report = self.run_check("--static")  # --static: none of the drafts' code is executed
        self.assertEqual(code, 1)
        self.assertEqual(report["do_not_compile"], [{"file": "pkg/broken.py", "line": 1, "error": "SyntaxError"}])
        self.assertEqual(report["missing_imports"], [{"module": "pkg.boxes", "names": ["area"]}, {"module": "pkg.layers", "names": []}])
        self.assertEqual(report["imports"], "not run (--static)")
        # Once the drafts provide them, nothing is reported.
        self.write("pkg/boxes.py", "class Boxes: pass\ndef area(): pass\n")
        self.write("pkg/layers.py")
        (self.root / "pkg" / "broken.py").unlink()
        self.assertEqual(self.run_check("--static"), (0, {
            "python_files": 4, "do_not_compile": [], "missing_imports": [], "required_modules": 3,
            "interface_differences": {"files_compared": 0, "records_read": 0, "records_not_read": 0, "missing_files": [], "missing_names": [], "changed_parameters": []},
            "imports": "not run (--static)"}))

    def test_a_module_at_a_carried_path_is_provided_and_not_the_author_s_to_write(self):
        # Review: a check imports pkg.lookup, the file is carried (the verifier puts it into every candidate
        # and refuses a draft at its path), and the script said missing_imports: pkg.lookup and exited 1: it
        # told the author to write what integrate refuses.
        author_selfcheck.install(self.root, evidence(
            ("pkg.lookup", True, False), ("pkg.lookup.find", False, False), ("pkg.consts", True, False),
            ("pkg.consts.LEVELS", False, False), ("pkg.layers", True, False)))
        self.write("pkg/__init__.py")
        self.knowledge(("pkg/lookup.py", ["find(key)"]), ("pkg/gone.py", ["made()"]))
        missing = [{"module": "pkg.consts", "names": []}, {"module": "pkg.layers", "names": []}, {"module": "pkg.lookup", "names": []}]
        code, report = self.run_check("--static")
        self.assertEqual((code, report["missing_imports"], report["interface_differences"]["missing_files"]),
                         (1, missing, ["pkg/gone.py", "pkg/lookup.py"]))  # no contract.json: nothing is carried
        (self.root / ".nanolize-rewrite" / "contract.json").write_text(json.dumps({"carried_files": {
            "paths": ["pkg/lookup.py", "pkg/consts/__init__.py", "data/table.json"], "names": {"pkg/lookup.py": ["TABLE"]}}}))
        code, report = self.run_check("--static")
        # What the drafts lack themselves is still missing; what is carried is not, whatever is imported from it.
        self.assertEqual((code, report["missing_imports"], report["interface_differences"]["missing_files"]),
                         (1, [{"module": "pkg.layers", "names": []}], ["pkg/gone.py"]))
        self.write("pkg/layers.py")
        self.assertEqual(self.run_check("--static")[0], 0)

    def test_every_kept_module_is_provided_also_where_the_contract_lists_only_some(self):
        # A contract of many kept files lists 2,000 of them. Read from that list, a kept module it had no room
        # for was a missing import, exit status 1: the author then writes the file, and the whole of its output
        # is refused for a file at a kept path. The script has every kept module from a file of its own.
        kept = ["kept/m%04d.py" % number for number in range(2500)]
        plan = {"manifest": {"carry": [*kept, "kept/table.json"]}, "selection": {}, "checks": {"retained": [{"name": "suite"}]}}
        scope = evidence(("kept.m0005", True, False), ("kept.m2400", True, False), ("pkg.layers", True, False))
        scope["checks"][0]["name"] = "suite"
        author_selfcheck.install(self.root, scope, plan)
        control = self.root / ".nanolize-rewrite"
        self.assertEqual(json.loads((control / "kept-modules.json").read_text()), kept)  # the Python files, all of them
        (control / "contract.json").write_text(json.dumps({"carried_files": {
            "paths": kept[:2000], "files": 2501, "paths_not_listed": 501, "names": {}}}))
        self.write("pkg/__init__.py")
        code, report = self.run_check("--static")
        self.assertEqual((code, report["missing_imports"]), (1, [{"module": "pkg.layers", "names": []}]))  # the author's own
        self.write("pkg/layers.py")
        self.assertEqual(self.run_check("--static")[0], 0)
        # The same workspace with the contract's list alone, as it was read before: the module the list leaves out
        # is called missing.
        (control / "kept-modules.json").unlink()
        code, report = self.run_check("--static")
        self.assertEqual((code, report["missing_imports"]), (1, [{"module": "kept.m2400", "names": []}]))
        # An installation without a plan cannot say which files are kept: it leaves no list of another plan's.
        author_selfcheck.install(self.root, scope, plan)
        self.assertTrue((control / "kept-modules.json").is_file())
        author_selfcheck.install(self.root, scope)
        self.assertFalse((control / "kept-modules.json").exists())

    def test_the_script_imports_every_public_module_and_says_which_import_fails_and_where(self):
        # Change 6.3: before, an import that fails when the module runs was found only by a comparison.
        author_selfcheck.install(self.root, evidence(("pkg.boxes", True, False), ("pkg.layers", True, False)))
        self.knowledge(("pkg/registered.py", ["build(cfg)"]), ("pkg/_private.py", ["helper()"]))
        self.write("pkg/__init__.py")
        self.write("pkg/boxes.py", "from pkg import layers\nVALUE = layers.SCALE * 2\n")
        self.write("pkg/layers.py", "SCALE = 2\n")
        self.write("pkg/registered.py", "def build(cfg):\n    return cfg\n")
        self.write("pkg/_private.py", "raise RuntimeError('private modules are not imported')\n")
        self.write("pkg/unlisted.py", "raise RuntimeError('neither required nor registered: not imported')\n")
        self.write("tools/train-net.py", "raise RuntimeError('no import statement names this file')\n")
        code, report = self.run_check()
        self.assertEqual((code, report["imports"]), (0, {"modules": 3, "failed": []}))
        self.assertFalse(list(self.root.rglob("__pycache__")))  # the imports leave nothing in the drafts
        # A name that does not exist at import time, a module of the drafts that is missing, an error raised while importing.
        self.write("pkg/boxes.py", "from pkg import layers\nVALUE = layers.MISSING\n")
        self.write("pkg/layers.py", "import pkg.gone\nSCALE = 2\n")
        self.write("pkg/registered.py", "def build(cfg):\n    return cfg\n\n\nraise ValueError('at import')\n")
        code, report = self.run_check()
        self.assertEqual(report["imports"]["failed"], [
            {"module": "pkg.boxes", "error": "ModuleNotFoundError", "at": "pkg/layers.py:1", "needs": "pkg.gone"},
            {"module": "pkg.layers", "error": "ModuleNotFoundError", "at": "pkg/layers.py:1", "needs": "pkg.gone"},
            {"module": "pkg.registered", "error": "ValueError", "at": "pkg/registered.py:5"}])
        # A failed import is for the author to look at; it does not decide the exit status, because
        # correct drafts fail to import too where an extension module is not built (before: exit 1).
        self.assertEqual(code, 0)
        self.assertIn("fix those your drafts cause", report["imports"]["note"])
        self.write("pkg/native.py", "from pkg import _C\nVALUE = _C.value\n")  # a compiled extension, not built here
        author_selfcheck.install(self.root, evidence(("pkg.native", True, False)))
        code, report = self.run_check()
        self.assertEqual((code, [item["module"] for item in report["imports"]["failed"] if item["module"] == "pkg.native"]),
                         (0, ["pkg.native"]))
        (self.root / "pkg" / "native.py").unlink()
        author_selfcheck.install(self.root, evidence(("pkg.boxes", True, False), ("pkg.layers", True, False)))
        # A dependency this interpreter does not have is listed apart: it is not the drafts' failure.
        self.write("pkg/layers.py", "import a_dependency_that_is_not_installed_here\nSCALE = 2\n")
        self.write("pkg/boxes.py", "VALUE = 1\n")
        self.write("pkg/registered.py", "def build(cfg):\n    return cfg\n")
        code, report = self.run_check()
        self.assertEqual((code, report["imports"]), (0, {"modules": 3, "failed": [], "dependencies_not_installed_here":
                                                         {"a_dependency_that_is_not_installed_here": 1}}))
        # An import that never returns ends the run, and the report says where.
        self.write("pkg/layers.py", "import time\ntime.sleep(60)\n")
        code, report = self.run_check("--import-timeout", "2")
        self.assertEqual((code, report["imports"]["ended_while_importing"]), (0, "pkg.layers"))

    def test_the_script_compares_public_names_and_parameters_with_what_the_knowledge_registers(self):
        author_selfcheck.install(self.root, evidence())
        self.knowledge(
            ("pkg/boxes.py", ["Boxes.__init__(self, tensor: torch.Tensor)", "Boxes.area(self) -> torch.Tensor",
                              "Boxes._private(self)", "pairwise_iou(boxes1: Boxes, boxes2: Boxes) -> torch.Tensor",
                              "_helper(x)", "clip(box, size, *, inplace=False, **options)"]),
            ("pkg/gone.py", ["build(cfg)"]), ("pkg/only_private.py", ["_internal()"]))
        self.write("pkg/__init__.py")
        same = ("class Boxes:\n    def __init__(self, tensor):\n        self.tensor = tensor\n"
                "    def area(self):\n        return 0\n\n"
                "def pairwise_iou(boxes1, boxes2):\n    return 0\n\n"
                "def clip(box, size, *, inplace=False, **options):\n    return box\n")
        self.write("pkg/boxes.py", same)
        self.write("pkg/gone.py", "def build(cfg):\n    return cfg\n")
        code, report = self.run_check("--static")
        # Annotations, defaults and private names are not compared: names and parameters are.
        self.assertEqual((code, report["interface_differences"]), (0, {
            "files_compared": 2, "records_read": 3, "records_not_read": 0, "missing_files": [], "missing_names": [],
            "changed_parameters": []}))
        self.write("pkg/boxes.py", "class Boxes:\n    def __init__(self, data):\n        self.tensor = data\n\n"
                                   "def pairwise_iou(boxes1, boxes2, eps=0.0):\n    return 0\n\n"
                                   "def clip(box, size, inplace=False):\n    return box\n")
        (self.root / "pkg" / "gone.py").unlink()
        code, report = self.run_check("--static")
        self.assertEqual(code, 0)  # for the author to confirm: the comparison counts them and does not fail on them
        self.assertEqual(report["interface_differences"], {
            "files_compared": 1, "records_read": 3, "records_not_read": 0, "missing_files": ["pkg/gone.py"],
            "missing_names": [{"file": "pkg/boxes.py", "name": "Boxes.area"}],
            "changed_parameters": [
                {"file": "pkg/boxes.py", "name": "Boxes.__init__", "registered": ["self", "tensor"], "found": ["self", "data"]},
                {"file": "pkg/boxes.py", "name": "clip", "registered": ["box", "size", "inplace", "**options"],
                 "found": ["box", "size", "inplace"]},
                {"file": "pkg/boxes.py", "name": "pairwise_iou", "registered": ["boxes1", "boxes2"],
                 "found": ["boxes1", "boxes2", "eps"]}]})

    def test_a_src_layout_and_a_name_a_package_hands_out_count(self):
        author_selfcheck.install(self.root, evidence(("pkg", True, False), ("pkg.config", True, False)))
        self.write("src/pkg/__init__.py", "from ._merged import config\n")
        self.write("src/pkg/_merged.py", "class config: pass\n")
        self.assertEqual(self.run_check()[0], 0)


    def test_the_script_never_reports_what_the_verifier_does_not(self):
        # Before: the script knew the src layout only. Under setuptools' package_dir, or any other
        # source directory, it reported modules as missing that the comparison found, and an author
        # was told to fix what was not broken.
        wanted = evidence(("pkg", True, False), ("pkg.boxes", True, False), ("pkg.boxes.Boxes", False, False),
                          ("pkg.boxes.area", False, False), ("pkg.layers", True, False), ("pkg.layers.nms", False, False),
                          ("pkg.loops", True, False), ("pkg.loops.index", False, False), ("pkg.loops.handle", False, False),
                          ("pkg.gone", True, False))
        loops = "for index in range(3):\n    pass\nwith open(__file__) as handle:\n    pass\n"
        layouts = {
            "flat": {"pkg/__init__.py": "", "pkg/boxes.py": "class Boxes: pass\n", "pkg/layers.py": "def nms(): pass\n",
                     "pkg/loops.py": loops},
            "src": {"src/pkg/__init__.py": "", "src/pkg/boxes.py": "class Boxes: pass\n", "src/pkg/layers.py": "def nms(): pass\n",
                    "src/pkg/loops.py": loops},
            "aliased": {"setup.py": "from setuptools import setup\nsetup(name='p', package_dir={'pkg': 'lib/code'})\n",
                        "lib/code/__init__.py": "", "lib/code/boxes.py": "class Boxes: pass\n",
                        "lib/code/layers.py": "def nms(): pass\n", "lib/code/loops.py": loops},
            "rooted": {"pyproject.toml": "[tool.setuptools.package-dir]\n\"\" = \"lib/python\"\n", "lib/python/pkg/__init__.py": "",
                       "lib/python/pkg/boxes.py": "class Boxes: pass\n", "lib/python/pkg/layers.py": "def nms(): pass\n",
                       "lib/python/pkg/loops.py": loops},
            # Layouts the verifier itself cannot place: it reports every module, the script less.
            "cfg": {"setup.cfg": "[options]\npackage_dir =\n    = lib/python\n", "lib/python/pkg/__init__.py": "",
                    "lib/python/pkg/boxes.py": "class Boxes: pass\n", "lib/python/pkg/layers.py": "def nms(): pass\n",
                    "lib/python/pkg/loops.py": loops},
            "undeclared": {"lib/python/pkg/__init__.py": "", "lib/python/pkg/boxes.py": "class Boxes: pass\n",
                           "lib/python/pkg/layers.py": "def nms(): pass\n", "lib/python/pkg/loops.py": loops},
            # A package under another name's directory, beside a directory whose path ends in the same
            # module name and lacks the names. Before: the script took the second for the module and
            # reported names the comparison found.
            "aliased beside a namesake": {
                "setup.py": "from setuptools import setup\nsetup(name='p', package_dir={'pkg': 'lib/code'})\n",
                "lib/code/__init__.py": "", "lib/code/boxes.py": "class Boxes: pass\ndef area(): pass\n",
                "lib/code/layers.py": "def nms(): pass\n", "lib/code/loops.py": loops, "lib/code/gone.py": "",
                "vendor/pkg/__init__.py": "", "vendor/pkg/boxes.py": "X = 1\n"},
            # A module larger than the comparison reads: it takes it to define anything, and so does the script.
            "large": {"pkg/__init__.py": "", "pkg/boxes.py": "class Boxes: pass\n" + "# padding\n" * 220000,
                      "pkg/layers.py": "def nms(): pass\n", "pkg/loops.py": loops},
        }
        reported = {}
        for layout, files in layouts.items():
            with self.subTest(layout=layout):
                directory = tempfile.TemporaryDirectory()
                self.addCleanup(directory.cleanup)
                self.root = Path(directory.name)
                (self.root / ".nanolize-rewrite").mkdir()
                author_selfcheck.install(self.root, wanted)
                for name, text in files.items():
                    self.write(name, text)
                verifier = {(item["module"], name) for item in static_imports.missing_imports(wanted, self.root)[0]
                            for name in item["names"] or [None]}
                script = {(item["module"], name) for item in self.run_check()[1]["missing_imports"] for name in item["names"] or [None]}
                # A module the verifier misses altogether covers every name of it.
                uncovered = {item for item in script if item not in verifier and (item[0], None) not in verifier}
                self.assertEqual(uncovered, set())
                reported[layout] = (script, verifier)
        # Where no packaging is declared and the layout is one the verifier reads, both find the same.
        everything = {("pkg.boxes", "area"), ("pkg.gone", None)}
        self.assertEqual((reported["flat"], reported["src"]), ((everything, everything), (everything, everything)))
        # Under a declared package_dir the script claims nothing about imports; the comparison still does.
        self.assertEqual(reported["rooted"], (set(), everything))
        self.assertEqual(reported["aliased"], (set(), everything))
        self.assertEqual(reported["aliased beside a namesake"], (set(), set()))
        self.assertEqual(reported["large"], ({("pkg.gone", None)}, {("pkg.gone", None)}))
        self.assertEqual(reported["cfg"][0], set())  # package_dir is declared there too (in setup.cfg)
        self.assertEqual(reported["undeclared"][0], everything)


class UndeliveredTests(unittest.TestCase):
    """Both scripts say which files lie where no candidate takes a file from, by a copy of the save's own
    names and rule: the copy is held against the save here."""

    setUp = SelfCheckTests.setUp
    write = SelfCheckTests.write
    run_check = SelfCheckTests.run_check
    SCRIPTS = (("python", None), ("node", {"selection": {"kept": ["app"]}, "capabilities": [{"id": "app", "files": ["src/a.ts"]}],
                                           "checks": {"retained": []}}))
    # Where a draft can lie: in directories of every kind the save knows, at the top and below it.
    PLACES = ("pkg/a.py", "vendor/lib.py", "pkg/vendor/deep/lib.py", "pkg/env/tool.py", "venv_like/env/tool.py",
              "pkg/build/made.py", "pkg/dist/made.js", "pkg/target/made.rs", "web/.next/page.js", "build/lib/made.py",
              "dist/made.js", "target/made.rs", ".next/page.js", "node_modules/dep/vendor/x.js", "pkg/__pycache__/a.pyc",
              ".venv/lib/build/x.py", "site-packages/dep/dist/x.py", "pkg/.nanolize-notes/build/x.py", "src/a.ts")

    def install(self, plan):
        author_selfcheck.install(self.root, evidence(), plan)
        return self.root / ".nanolize-rewrite" / "selfcheck.py"

    def test_the_copy_of_the_directories_is_the_saves_own_names_and_rule(self):
        self.write("venv_like/env/pyvenv.cfg", "home = /usr\n")
        for kind, plan in self.SCRIPTS:
            with self.subTest(script=kind):
                spec = importlib.util.spec_from_file_location("selfcheck_" + kind, self.install(plan))
                script = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(script)  # defines; main runs only for a script that is started
                self.assertEqual(script.NOT_COPIED, rewrite.SKIPPED)
                self.assertEqual(script.UNMEASURED, set(repository.UNMEASURED_DIRS))
                self.assertEqual(script.TOP_LEVEL_OUTPUT, set(rewrite.TOP_LEVEL_OUTPUT_DIRS))
                for name in (".git", ".nanolize-rewrite", ".nanolize", ".lma", ".nanolize-x", ".nanolizer", "nanolize", ".gitignore"):
                    self.assertEqual(script.private(name), rewrite._private_name(name), name)
                same = {"private": "apart", "runtime": "apart", "output": "output", "unmeasured": "unmeasured", "normal": "normal"}
                for place in self.PLACES:
                    parts = Path(place).parts[:-1]
                    for cut in range(len(parts) + 1):
                        self.assertEqual(script.directory_kind(list(parts[:cut])),
                                         same[rewrite._directory_kind(self.root, parts[:cut])], parts[:cut])

    def test_both_scripts_list_the_files_the_save_refuses_as_unmeasured_and_the_output_it_leaves_out(self):
        for name in self.PLACES:
            self.write(name, "VALUE = 1\n")
        self.write("venv_like/env/pyvenv.cfg", "home = /usr\n")  # a virtual environment: runtime state, not refused
        (self.root / "build" / "empty").mkdir()
        worktree = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, worktree, ignore_errors=True)
        with self.assertRaises(rewrite.GeneratedOutputRejected) as refused:
            rewrite.integrate(self.root, worktree, [])
        unmeasured = ["pkg/build/made.py", "pkg/dist/made.js", "pkg/env/tool.py", "pkg/target/made.rs",
                      "pkg/vendor/deep/lib.py", "vendor/lib.py", "web/.next/page.js"]
        self.assertEqual(refused.exception.reasons, {"unmeasured": unmeasured})
        # A link there is refused as a link, wherever it lies: no script lists it as a file of such a directory.
        (self.root / "pkg" / "vendor" / "link.py").symlink_to(self.root / "pkg" / "a.py")
        for kind, plan in self.SCRIPTS:
            with self.subTest(script=kind):
                self.install(plan)
                code, report = self.run_check("--static")
                self.assertEqual(code, 1)  # what the save refuses
                self.assertEqual(sorted(report["unmeasured_files"]), unmeasured)
                self.assertEqual(report["not_delivered"], [".next", "build", "dist", "target"])
                self.assertNotIn("unmeasured_files_not_listed", report)
        # With those files moved the save takes the drafts, and names the same output directories as left out.
        for name in unmeasured:
            (self.root / name).unlink()
        (self.root / "pkg" / "vendor" / "link.py").unlink()
        result = rewrite.integrate(self.root, worktree, [])
        for kind, plan in self.SCRIPTS:
            with self.subTest(script=kind, moved=True):
                self.install(plan)
                code, report = self.run_check("--static")
                self.assertEqual(code, 0)
                self.assertNotIn("unmeasured_files", report)
                self.assertLessEqual(set(report["not_delivered"]), set(result["ignored_runtime_directories"]))
        # A workspace with nothing there says nothing of it: the report is what it was.
        for name in ("build", "dist", "target", ".next"):
            shutil.rmtree(self.root / name)
        self.install(None)
        self.assertEqual(set(self.run_check("--static")[1]) & {"unmeasured_files", "not_delivered"}, set())

    def test_a_long_list_is_cut_and_counted(self):
        for index in range(103):
            self.write("vendor/f%03d.py" % index)
        self.install(None)
        code, report = self.run_check("--static")
        self.assertEqual((code, len(report["unmeasured_files"]), report["unmeasured_files_not_listed"]), (1, 100, 3))
        self.assertEqual(report["unmeasured_files"][0], "vendor/f000.py")


class ExtensionModuleTests(unittest.TestCase):
    """A compiled extension module is provided where it is built or declared and still buildable: the script
    holds the verifier's rule in a copy, and the two say the same of the same drafts. Before, correct drafts
    whose extension was declared and not built had exit status 1 and a missing import, by both."""

    setUp = SelfCheckTests.setUp
    write = SelfCheckTests.write
    run_check = SelfCheckTests.run_check
    # The checks import the package, its extension module, a module that uses it and a helper module.
    WANTED = evidence(("toy", True, False), ("toy._speed", False, False), ("toy.core", True, False),
                      ("toy.core.run", False, False), ("toy.helpers", True, False), ("toy.helpers.h", False, False))
    SETUP = ("from setuptools import Extension, setup\n"
             "setup(name='toy', packages=['toy'], ext_modules=[Extension('toy._speed', ['toy/_speed.c'])])\n")
    DRAFTS = {"setup.py": SETUP, "toy/__init__.py": "__version__ = '1'\n",
              "toy/core.py": "from toy import _speed\n\n\ndef run(x):\n    return _speed.fast(x)\n",
              "toy/helpers.py": "def h():\n    return 1\n", "toy/_speed.c": "/* never built here */\n"}
    SPEED, HELPERS = ("toy", "_speed"), ("toy.helpers", None)

    def both(self, files, python_path=None):
        """(the script's exit status, what it lists as missing, what the verifier lists) for drafts of ``files``."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / ".nanolize-rewrite").mkdir()
        author_selfcheck.install(self.root, self.WANTED)
        for name, text in files.items():
            self.write(name, text)
        done = subprocess.run([sys.executable, "-B", str(self.root / ".nanolize-rewrite" / "selfcheck.py"), "--static"],
                              cwd=self.root, capture_output=True, text=True,
                              env={"PATH": "", **({"PYTHONPATH": str(python_path)} if python_path else {})})
        script = {(item["module"], name) for item in json.loads(done.stdout)["missing_imports"] for name in item["names"] or [None]}
        verifier = {(item["module"], name) for item in static_imports.missing_imports(self.WANTED, self.root)[0]
                    for name in item["names"] or [None]}
        return done.returncode, script, verifier

    def drafts(self, *without, **more):
        return {**{name: text for name, text in self.DRAFTS.items() if name not in without}, **more}

    def test_the_script_and_the_verifier_say_the_same_of_an_extension_module(self):
        cython = "from setuptools import setup\nfrom Cython.Build import cythonize\nsetup(ext_modules=cythonize('toy/_speed.pyx'))\n"
        bare = "from setuptools import setup\nsetup(name='toy', packages=['toy'])\n"
        cases = {
            # Correct drafts: the extension is declared, its source is there, nothing is built.
            "declared, source there": (self.drafts(), set()),
            # The author deleted the C source and left the declaration: nothing can build the module.
            "declared, source deleted": (self.drafts("toy/_speed.c"), {self.SPEED}),
            "nothing declared": (self.drafts("toy/_speed.c", **{"setup.py": bare}), {self.SPEED}),
            # A built module lies at its place: it is a module, whatever declares it.
            "built, not declared": (self.drafts("toy/_speed.c", **{"setup.py": bare,
                                                                   "toy/_speed.cpython-311-x86_64-linux-gnu.so": ""}), set()),
            "built under src/": ({"src/" + name if name.startswith("toy/") else name: text
                                  for name, text in self.drafts("toy/_speed.c", **{"setup.py": bare, "toy/_speed.abi3.so": ""}).items()},
                                 set()),
            # A module the checks import is deleted and a binary of its name lies elsewhere: it stands in for
            # nothing. (A reading that took every end of a binary's path for a module was silent here.)
            "a binary elsewhere": (self.drafts("toy/helpers.py", **{"tools/toy/helpers.so": ""}), {self.HELPERS}),
            # Only a class of the packaging declares: a plug-in class whose name ends in Extension does not.
            "another class named Extension": (self.drafts("toy/_speed.c", **{"setup.py": (
                "from setuptools import setup\nfrom markdown_x import MarkdownExtension\n"
                "PLUGIN = MarkdownExtension('toy._speed')\nsetup(name='toy', packages=['toy'])\n")}), {self.SPEED}),
            "a class under an assigned name": (self.drafts(**{"setup.py": (
                "from setuptools import setup\nfrom torch.utils.cpp_extension import CppExtension, CUDAExtension\n"
                "extension = CUDAExtension if CUDA else CppExtension\n"
                "setup(name='toy', ext_modules=[extension('toy._speed', sorted(SOURCES))])\n")}), set()),
            "a derived class": (self.drafts("toy/_speed.c", **{"setup.py": (
                "from setuptools import Extension, setup\nclass CMakeExtension(Extension):\n    pass\n"
                "setup(name='toy', ext_modules=[CMakeExtension('toy._speed', 'native')])\n")}), set()),
            "cythonize of a literal path": (self.drafts("toy/_speed.c", **{"setup.py": cython, "toy/_speed.pyx": "def fast(x):\n    return x\n"}),
                                            set()),
            "cythonize, source deleted": (self.drafts("toy/_speed.c", **{"setup.py": cython}), {self.SPEED}),
            "pyproject, source there": (self.drafts("setup.py", **{"pyproject.toml": (
                '[[tool.setuptools.ext-modules]]\nname = "toy._speed"\nsources = ["toy/_speed.c"]\n')}), set()),
            "pyproject, source deleted": (self.drafts("setup.py", "toy/_speed.c", **{"pyproject.toml": (
                '[[tool.setuptools.ext-modules]]\nname = "toy._speed"\nsources = ["toy/_speed.c"]\n')}), {self.SPEED}),
            "maturin": (self.drafts("setup.py", "toy/_speed.c", **{"pyproject.toml": '[tool.maturin]\nmodule-name = "toy._speed"\n'}),
                        set()),
            # Builds that neither rule reads are still listed, by both: what the author is told may happen.
            "a pattern given to cythonize": (self.drafts("toy/_speed.c", **{"setup.py": cython.replace("toy/_speed.pyx", "toy/*.pyx"),
                                                                            "toy/_speed.pyx": ""}), {self.SPEED}),
            "a build no packaging file declares": (self.drafts("setup.py", **{"CMakeLists.txt": "add_library(_speed MODULE toy/_speed.c)\n",
                                                                              "meson.build": "py.extension_module('_speed', 'toy/_speed.c')\n"}),
                                                   {self.SPEED}),
        }
        for title, (files, missing) in cases.items():
            with self.subTest(drafts=title):
                self.assertEqual(self.both(files), (1 if missing else 0, missing, missing))

    def test_a_file_the_job_keeps_is_in_every_candidate_though_it_is_in_no_workspace(self):
        # The source file of a declared extension can be one the job keeps as the original's (a kernel that
        # carry keeps): it is no draft, and the verifier finds it in the candidate. The contract lists it.
        files = self.drafts("toy/_speed.c")
        self.assertEqual(self.both(files), (1, {self.SPEED}, {self.SPEED}))
        control = self.root / ".nanolize-rewrite"
        for carried in ({"paths": ["data/table.json", "toy/_speed.c"], "names": {}},
                        # A list that is cut names not every kept file: any source file may be one of the rest.
                        {"paths": ["data/table.json"], "files": 2501, "paths_not_listed": 2500, "names": {}}):
            (control / "contract.json").write_text(json.dumps({"carried_files": carried}))
            code, report = self.run_check("--static")
            self.assertEqual((code, report["missing_imports"]), (0, []))
        (control / "contract.json").write_text(json.dumps({"carried_files": {"paths": ["toy/other.c"], "names": {}}}))
        self.assertEqual(self.run_check("--static")[1]["missing_imports"], [{"module": "toy", "names": ["_speed"]}])
        # The candidate of these drafts holds the kept file, and the verifier says the same of it.
        self.write("toy/_speed.c", "/* the original's */\n")
        self.assertEqual(static_imports.missing_imports(self.WANTED, self.root), ([], 0))
        # A built module the job keeps is a module of every candidate too.
        (self.root / "toy" / "_speed.c").unlink()
        (control / "contract.json").write_text(json.dumps({"carried_files": {"paths": ["toy/_speed.abi3.so"], "names": {}}}))
        self.assertEqual(self.run_check("--static")[1]["missing_imports"], [])

    def kept_plan(self, **files):
        """A plan of a job that keeps ``files`` (name: text) as the original's, in a tree of its own."""
        import hashlib
        original = self.root.parent / (self.root.name + "-original")
        original.mkdir(exist_ok=True)
        self.addCleanup(shutil.rmtree, original, True)
        for name, said in files.items():
            (original / name).write_text(said)
        return original, {
            "root": str(original), "manifest": {"carry": sorted(files)}, "selection": {},
            "checks": {"retained": [{"name": check["name"]} for check in self.WANTED["checks"]]},
            "size_measurement": {"excluded_files": {name: {"sha256": hashlib.sha256(said.encode()).hexdigest()}
                                                    for name, said in files.items()}}}

    def test_what_the_packaging_the_job_keeps_declares_counts_though_the_file_is_in_no_workspace(self):
        # The setup.py that declares the extension can be a file the job keeps as the original's: it is in every
        # candidate and in no workspace, so the script could not read the declaration and listed the extension
        # as missing in correct drafts, where the verifier, which reads the candidate, listed nothing. The
        # installation reads what the kept file declares, from the plan's own tree, and the script holds it to
        # the rule it holds its own to.
        files = self.drafts()
        del files["setup.py"]  # kept: no draft
        self.assertEqual(self.both(files)[:2], (1, {self.SPEED}))  # what the script said before: missing
        original, plan = self.kept_plan(**{"setup.py": self.SETUP})
        author_selfcheck.install(self.root, self.WANTED, plan)
        control = self.root / ".nanolize-rewrite"
        self.assertEqual(self.run_check("--static")[1]["missing_imports"], [])
        self.assertEqual(json.loads((control / "kept-extensions.json").read_text()),
                         {"named": {"toy._speed": [["toy/_speed.c"]]}, "paths": [], "package_dir": False, "unread": []})
        # The candidate of these drafts holds the kept file, and the verifier says the same of it.
        self.write("setup.py", self.SETUP)
        self.assertEqual(static_imports.missing_imports(self.WANTED, self.root), ([], 0))
        (self.root / "setup.py").unlink()
        # The declaration is held to the same rule: with its source file gone the module is missing again.
        (self.root / "toy" / "_speed.c").unlink()
        self.assertEqual(self.run_check("--static")[1]["missing_imports"], [{"module": "toy", "names": ["_speed"]}])
        self.write("toy/_speed.c", "/* back */\n")
        # A kept file that is no longer the one the plan measured declares nothing, and neither does one
        # larger than the verifier reads of a candidate, which the verifier takes to declare nothing too:
        # the handed file names it as not read, which is what an author can tell it by. An installation
        # without a plan, or for a job that keeps no such file, leaves no list of another plan's.
        nothing = {"named": {}, "paths": [], "package_dir": False, "unread": ["setup.py"]}
        (original / "setup.py").write_text(self.SETUP + "# changed since\n")
        author_selfcheck.install(self.root, self.WANTED, plan)
        self.assertEqual(json.loads((control / "kept-extensions.json").read_text()), nothing)
        self.assertEqual(self.run_check("--static")[1]["missing_imports"], [{"module": "toy", "names": ["_speed"]}])
        large = self.SETUP + "#" * (2 * 1024 * 1024) + "\n"
        author_selfcheck.install(self.root, self.WANTED, self.kept_plan(**{"setup.py": large})[1])
        self.assertEqual(json.loads((control / "kept-extensions.json").read_text()), nothing)
        self.write("setup.py", large)
        self.assertEqual([(item["module"], item["names"]) for item in static_imports.missing_imports(self.WANTED, self.root)[0]],
                         [("toy", ["_speed"])])
        (self.root / "setup.py").unlink()
        # A root that no file system takes is a plan that cannot be read, not an installation that fails.
        author_selfcheck.install(self.root, self.WANTED, {**plan, "root": "/no\0where"})
        self.assertEqual(json.loads((control / "kept-extensions.json").read_text()), nothing)
        author_selfcheck.install(self.root, self.WANTED, {**plan, "manifest": {"carry": []}})
        self.assertFalse((control / "kept-extensions.json").exists())
        (control / "kept-extensions.json").write_text("{}")
        author_selfcheck.install(self.root, self.WANTED)
        self.assertFalse((control / "kept-extensions.json").exists())

    def test_a_kept_pyproject_and_a_kept_cythonize_path_count_as_a_kept_setup_does(self):
        # The two other shapes of a declaration, each in a file the job keeps: what the script says of the
        # drafts is what the verifier says of the candidate that holds the kept file.
        files = self.drafts()
        del files["setup.py"]
        pyproject = '[[tool.setuptools.ext-modules]]\nname = "toy._speed"\nsources = ["toy/_speed.c"]\n'
        cython = "from setuptools import setup\nfrom Cython.Build import cythonize\nsetup(ext_modules=cythonize('toy/_speed.pyx'))\n"
        for name, said, source, handed in (
                ("pyproject.toml", pyproject, "toy/_speed.c", {"named": {"toy._speed": [["toy/_speed.c"]]}, "paths": []}),
                ("setup.py", cython, "toy/_speed.pyx", {"named": {}, "paths": ["toy/_speed.pyx"]})):
            with self.subTest(kept=name, source=source):
                self.both(files)
                self.write(source, "# the extension's source\n")
                self.assertEqual(self.run_check("--static")[1]["missing_imports"], [{"module": "toy", "names": ["_speed"]}])
                author_selfcheck.install(self.root, self.WANTED, self.kept_plan(**{name: said})[1])
                self.assertEqual(self.run_check("--static")[1]["missing_imports"], [])
                self.assertEqual(json.loads((self.root / ".nanolize-rewrite" / "kept-extensions.json").read_text()),
                                 {**handed, "package_dir": False, "unread": []})
                self.write(name, said)
                self.assertEqual(static_imports.missing_imports(self.WANTED, self.root), ([], 0))
                (self.root / name).unlink()
                (self.root / source).unlink()

    def test_a_kept_packaging_file_that_puts_a_package_elsewhere_is_one_the_drafts_declare_it_in(self):
        # With package_dir a module can live under another name's directory. Declared in a draft, the script
        # reports no missing import at all; declared in a file the job keeps, the script could not know, and
        # listed every module of the renamed package as missing in correct drafts, where the verifier, which
        # reads the kept file in the candidate, lists nothing.
        files = {"python/__init__.py": "from .core import run\n", "python/core.py": "def run():\n    return 1\n"}
        wanted = evidence(("toy", True, False), ("toy.core", True, False), ("toy.core.run", False, False))
        control = self.root / ".nanolize-rewrite"

        def said(kept, text):
            """(the script's exit status, the modules it lists, whether it checked; what the verifier lists of the
            candidate that holds the kept file), for a job that keeps ``kept`` with ``text``."""
            author_selfcheck.install(self.root, wanted, self.kept_plan(**{kept: text})[1])
            status, report = self.run_check("--static")
            self.write(kept, text)
            verifier = sorted(item["module"] for item in static_imports.missing_imports(wanted, self.root)[0])
            (self.root / kept).unlink()
            return (status, sorted(item["module"] for item in report["missing_imports"]), "imports_not_checked" not in report), verifier
        for path, text in files.items():
            self.write(path, text)
        author_selfcheck.install(self.root, wanted)
        self.assertEqual(sorted(item["module"] for item in self.run_check("--static")[1]["missing_imports"]), ["toy", "toy.core"])
        renaming = {"setup.py": "from setuptools import setup\nsetup(name='toy', packages=['toy'], package_dir={'toy': 'python'})\n",
                    "pyproject.toml": '[tool.setuptools.package-dir]\ntoy = "python"\n'}
        for kept, text in renaming.items():
            with self.subTest(kept=kept):
                self.assertEqual(said(kept, text), ((0, [], False), []))
                self.assertIs(json.loads((control / "kept-extensions.json").read_text())["package_dir"], True)
        # A kept file that only says what the script reads anyway (the package under src/) leaves the script's
        # list as it is: what is truly missing there is listed, by the script as by the verifier.
        for path in files:
            (self.root / path).unlink()
        self.write("src/toy/__init__.py", "")
        under_src = "from setuptools import setup\nsetup(name='toy', packages=['toy'], package_dir={'': 'src'})\n"
        self.assertEqual(said("setup.py", under_src), ((1, ["toy.core"], True), ["toy.core"]))
        self.assertIs(json.loads((control / "kept-extensions.json").read_text())["package_dir"], False)
        # Only a package that is put elsewhere than the script reads sets the flag: a named package at its own
        # place, at the top or under src/, does not.
        for declared, flag in (("{'': 'src'}", False), ("{'': './src'}", False), ("{'toy': 'src/toy'}", False),
                               ("{'toy': 'toy'}", False), ("{'toy': 'python'}", True), ("{'': 'lib'}", True)):
            plan = self.kept_plan(**{"setup.py": "from setuptools import setup\nsetup(name='toy', package_dir=%s)\n" % declared})[1]
            self.assertIs(author_selfcheck._kept_packaging(plan)["package_dir"], flag, declared)
        # A kept setup.cfg is read by neither: both list what its package_dir would have found.
        (self.root / "src" / "toy" / "__init__.py").unlink()
        for path, text in files.items():
            self.write(path, text)
        self.assertEqual(said("setup.cfg", "[options]\npackage_dir =\n    toy = python\n"),
                         ((1, ["toy", "toy.core"], True), ["toy", "toy.core"]))
        self.assertFalse((control / "kept-extensions.json").exists())

    def test_the_scripts_copy_of_the_rule_is_the_verifiers_code(self):
        author_selfcheck.install(self.root, evidence())
        spec = importlib.util.spec_from_file_location("selfcheck_extensions", self.root / ".nanolize-rewrite" / "selfcheck.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)  # defines; main runs only for a script that is started
        self.assertEqual((script.EXTENSIONS, script.PACKAGING), (carried_joins.EXTENSIONS, static_imports.PACKAGING))

        def statements(source, name):
            """The function ``name`` of ``source`` without its docstrings: what it does, whatever it is told as."""
            found = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name)
            for node in ast.walk(found):
                if isinstance(node, ast.FunctionDef) and ast.get_docstring(node) is not None:
                    node.body = node.body[1:]
            return ast.dump(found)

        for module, name in ((carried_joins, "standin"), (static_imports, "declared_extensions")):
            with self.subTest(function=name):
                self.assertEqual(statements(author_selfcheck.SCRIPT, name), statements(inspect.getsource(module), name))
        for name in ("pkg/core.so", "core.cpython-311-x86_64-linux-gnu.so", "a/b/core.abi3.so", "core.cp311-win_amd64.pyd",
                     "pkg/core.py", "pkg/libcore.so.1", "pkg/.so", "pkg/core.pyx", "so", "pkg/core.dylib"):
            self.assertEqual(script.standin(name), carried_joins.standin(name), name)
        self.assertEqual([script.standin(name) for name in ("pkg/core.cpython-311-x86_64-linux-gnu.so", "core.pyd", "pkg/core.py")],
                         ["pkg/core.py", "core.py", None])

    def test_an_author_is_told_what_counts_as_provided_and_what_to_do_with_a_module_that_is_listed_all_the_same(self):
        counted = ("It counts a compiled extension module as provided where its built file (.so or .pyd) lies at its "
                   "place among your files, or where setup.py or pyproject.toml at the top of the workspace declares "
                   "it, unless every source file the declaration names is missing.")
        listed = ("It may still list as missing an extension module that is built another way, as missing_imports "
                  "in a feedback may, though nothing is wrong: write no Python file in its place (its first lines say "
                  "which declarations it reads).")
        python = rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json")
        node = rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json", ecosystem="node")
        for sentence in (counted, listed):
            self.assertIn(sentence, prompts.text("author.prompt.selfcheck"))
            # In the prompt as an author of Python source is given it, once, among the sentences of the script.
            self.assertEqual((python.count(sentence), node.count(sentence)), (1, 0))
        self.assertIn(" " + counted + " " + listed + " It also lists two kinds of files that no candidate takes: ", python)
        # The first lines of the script say which declarations it reads: every module of the code's table, the
        # two suffixes of a built file, and the two tables of a pyproject.toml.
        header = ast.get_docstring(ast.parse(author_selfcheck.SCRIPT))
        said = " ".join(header.split())
        for word in (*static_imports.PACKAGING, *carried_joins.EXTENSIONS, "[tool.setuptools] ext-modules",
                     "[tool.maturin] module-name", "(BuildExtension is none)", "a literal .pyx path given to Cython's cythonize",
                     "unless every source file its declaration names is missing (a carried file is not)",
                     "may be listed as missing though nothing is wrong: write no Python file in its place."):
            self.assertIn(word, said)
        for suffix in carried_joins.EXTENSIONS:
            self.assertIn(suffix, counted)
        # "which an interpreter older than Python 3.11 does not read": such an interpreter has no tomllib. The
        # script then lists the module a pyproject.toml declares, and does not fail.
        without = self.root / "no-tomllib"
        without.mkdir()
        (without / "tomllib.py").write_text("raise ImportError('this interpreter has none')\n")
        declared = self.drafts("setup.py", **{"pyproject.toml": '[tool.maturin]\nmodule-name = "toy._speed"\n'})
        self.assertEqual(self.both(declared), (0, set(), set()))
        self.assertEqual(self.both(declared, python_path=without), (1, {self.SPEED}, set()))


class WordingTests(SelfCheckTests):
    def test_one_public_name_by_its_dotted_name_is_compared_with_the_module_that_holds_it(self):
        # The other wording the understanding stage writes interface records in: one public callable or
        # class by its dotted name. Records in neither wording are counted, not silently skipped.
        author_selfcheck.install(self.root, evidence())
        directory = self.root / ".nanolize-rewrite" / "knowledge"
        directory.mkdir()
        statements = [
            "Public callable pkg.boxes.Boxes.area(self) -> torch.Tensor. Detailed behavior is undocumented.",
            "Public callable pkg.boxes.pairwise_iou(boxes1: List[Dict[str, torch.Tensor]], boxes2=(1, 2)). Undocumented.",
            "Public callable pkg.boxes.Boxes.clip(self, size). Undocumented.",
            "Public class pkg.boxes.Boxes. Declared base interfaces: object. A list of boxes.",
            "Public class pkg.masks.Missing. A mask.",
            "Public callable other.package.function(x). Undocumented.",
            "Public callable pkg.reexported(x). Undocumented.",
            "Public module surface for boxes: pkg.boxes, pkg.masks. Module names describe compatibility imports.",
            "Detailed typed public interfaces and original annotations are a knowledge gap."]
        rows = [{"id": "k-%d" % index, "kind": "interface", "capabilities": ["core"], "statement": text}
                for index, text in enumerate(statements)]
        (directory / "contracts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows)
                                                   + "[1, 2]\n\"a string\"\nnot json\n")  # lines that are no record
        self.write("pkg/__init__.py", "from .boxes import pairwise_iou as reexported\n")
        self.write("pkg/boxes.py", "class Boxes:\n    def area(self):\n        return 0\n\n"
                                   "def pairwise_iou(boxes1, extra):\n    return 0\n")
        self.write("pkg/masks.py", "VALUE = 1\n")
        code, report = self.run_check("--static")
        self.assertEqual(code, 0)
        self.assertEqual(report["interface_differences"], {
            "files_compared": 0, "records_read": 7, "records_not_read": 2, "missing_files": [],
            "missing_names": [{"module": None, "name": "other.package.function"},
                              {"file": "pkg/boxes.py", "name": "Boxes.clip"},
                              {"file": "pkg/masks.py", "name": "Missing"}],
            "changed_parameters": [{"file": "pkg/boxes.py", "name": "pairwise_iou", "registered": ["boxes1", "boxes2"],
                                    "found": ["boxes1", "extra"]}]})

    def test_a_dotted_name_is_reported_missing_only_where_the_module_itself_shows_it(self):
        # Before: a class a package hands out from another module, a name bound by an import or an
        # assignment, a module with a namesake elsewhere in the tree and a name without a module part
        # were all reported missing in drafts that offer them.
        author_selfcheck.install(self.root, evidence())
        directory = self.root / ".nanolize-rewrite" / "knowledge"
        directory.mkdir()
        statements = [
            "Public callable pkg.Boxes.area(self). Undocumented.",          # Boxes is handed out by pkg/__init__.py
            "Public class pkg.api.Boxes. A list of boxes.",                 # bound by an import in pkg/api.py
            "Public callable pkg.api.fast_iou(a, b). Undocumented.",        # bound by an assignment
            "Public callable pkg.star.anything(x). Undocumented.",          # a module that may bind any name
            "Public callable pkg.boxes.Boxes.area(self). Undocumented.",    # two draft files could be pkg.boxes
            "Public callable pkg.boxes.Boxes.clip(self, size). Undocumented.",  # only the namesake has it
            "Public callable main(argv). Undocumented.",                    # no module part
            "Public callable pkg.api.gone(x). Undocumented.",               # really missing
            "Original declaration/type inventory for pkg/api.py. Exact declarations only:\nSignature: gone(x)\n"]
        rows = [{"id": "k-%d" % index, "kind": "interface", "capabilities": ["core"], "statement": text}
                for index, text in enumerate(statements)]
        (directory / "contracts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.write("pkg/__init__.py", "from .boxes import Boxes\n")
        self.write("pkg/boxes.py", "class Boxes:\n    def area(self):\n        return 0\n")
        self.write("src/pkg/boxes.py", "class Boxes:\n    def clip(self, size):\n        return self\n")  # a namesake under src/
        self.write("pkg/api.py", "from .boxes import Boxes\nfrom . import boxes\nfast_iou = boxes.Boxes.area\n")
        self.write("pkg/star.py", "from .boxes import *\n")
        code, report = self.run_check("--static")
        self.assertEqual(code, 0)
        # Only what is really missing, and once: its file's inventory and its dotted name are one name.
        self.assertEqual(report["interface_differences"]["missing_names"], [{"file": "pkg/api.py", "name": "gone"}])
        self.assertEqual(report["interface_differences"]["changed_parameters"], [])

    def dotted(self, *statements):
        directory = self.root / ".nanolize-rewrite" / "knowledge"
        directory.mkdir(exist_ok=True)
        (directory / "contracts.jsonl").write_text("".join(
            json.dumps({"id": "k-%d" % index, "kind": "interface", "capabilities": ["core"], "statement": text}) + "\n"
            for index, text in enumerate(statements)))

    def test_a_module_under_another_source_root_is_not_called_missing(self):
        # Before: a dotted name was looked for only in the module this workspace imports a file as
        # (its path, or its path under src/), so every registered name of drafts laid out any other
        # way (lib/pkg/mod.py, a project directory, a package that is itself named src) was
        # reported missing. Which directory is a source root is the packaging's to say.
        author_selfcheck.install(self.root, evidence())
        self.dotted("Public callable pkg.mod.f(x). Undocumented.",                 # lib/pkg/mod.py
                    "Public class densepose.structures.Chart. A chart.",          # projects/DensePose/densepose/structures.py
                    "Public callable src.models.x.build(cfg). Undocumented.",     # a package named src
                    "Public callable nowhere.at_all.f(x). Undocumented.")         # no draft file could be it
        self.write("lib/pkg/__init__.py")
        self.write("lib/pkg/mod.py", "VALUE = 1\n")  # f is not here: it still cannot be told from this side
        self.write("projects/DensePose/densepose/__init__.py")
        self.write("projects/DensePose/densepose/structures.py", "class Chart:\n    pass\n")
        self.write("src/__init__.py")
        self.write("src/models/__init__.py")
        self.write("src/models/x.py", "def build(cfg):\n    return cfg\n")
        code, report = self.run_check("--static")
        self.assertEqual(code, 0)
        self.assertEqual(report["interface_differences"]["missing_names"], [{"module": None, "name": "nowhere.at_all.f"}])
        self.assertEqual(report["interface_differences"]["changed_parameters"], [])
        # Drafts that declare package_dir: a module may live under another name's directory, so no
        # name is called missing for want of its module.
        self.write("setup.cfg", "[options]\npackage_dir =\n    = python\n")
        code, report = self.run_check("--static")
        self.assertEqual((code, report["interface_differences"]["missing_names"]), (0, []))

    def test_nothing_is_said_of_a_module_that_may_bind_any_name(self):
        # Such a module may bind a name it lacks as it runs, and what it defines above may be bound
        # anew below (a def followed by a star import that supplies another): neither a missing name
        # nor a changed parameter can be told. (For one commit the parameters were compared.)
        author_selfcheck.install(self.root, evidence())
        self.dotted("Public callable pkg.api.C.set(self, key). Undocumented.",
                    "Public callable pkg.api.C.removed(self). Undocumented.",
                    "Public callable pkg.api.gone(x). Undocumented.",
                    "Public callable pkg.fast.fast(a, b). Undocumented.",
                    "Public callable pkg.plain.plain(a, b). Undocumented.")
        self.write("pkg/__init__.py")
        self.write("pkg/api.py", "class C:\n    def set(self, key, value):\n        setattr(self, key, value)\n")
        self.write("pkg/fast.py", "def fast(a):\n    return a\n\nfrom ._impl import *\n")
        self.write("pkg/_impl.py", "def fast(a, b):\n    return a + b\n")
        self.write("pkg/plain.py", "def plain(a):\n    return a\n")  # the control: a module that binds what it shows
        code, report = self.run_check("--static")
        self.assertEqual(code, 0)
        self.assertEqual(report["interface_differences"]["missing_names"], [])
        self.assertEqual(report["interface_differences"]["changed_parameters"], [
            {"file": "pkg/plain.py", "name": "plain", "registered": ["a", "b"], "found": ["a"]}])

    def test_a_part_of_a_package_that_lives_elsewhere_is_not_called_missing(self):
        # Before: once a draft package was a leading part of the name, the next part was looked for in
        # its __init__.py alone, so a subpackage under another source root (pkg/__init__.py and
        # lib/pkg/mod.py), or in a directory that package_dir names, was reported missing.
        author_selfcheck.install(self.root, evidence())
        self.dotted("Public callable pkg.mod.f(x). Undocumented.",                        # lib/pkg/mod.py
                    "Public callable pkg.projects.point.add_config(cfg). Undocumented.",  # a directory package_dir names
                    "Public callable pkg.really_gone(x). Undocumented.")
        self.write("pkg/__init__.py", "VALUE = 1\n")
        self.write("pkg/projects/__init__.py", "VALUE = 2\n")
        self.write("lib/pkg/mod.py", "def f(x):\n    return x\n")
        self.write("extra/Point/point/__init__.py", "def add_config(cfg):\n    return cfg\n")
        code, report = self.run_check("--static")
        self.assertEqual(code, 0)
        # Without a declared package_dir, what no draft file could be is still missing.
        self.assertEqual(report["interface_differences"]["missing_names"], [
            {"file": "pkg/projects/__init__.py", "name": "point.add_config"},
            {"file": "pkg/__init__.py", "name": "really_gone"}])
        self.write("setup.py", "from setuptools import setup\nsetup(package_dir={'pkg.projects.point': 'extra/Point/point'})\n")
        code, report = self.run_check("--static")
        self.assertEqual((code, report["interface_differences"]["missing_names"]), (0, []))

class WorkspaceTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def test_a_jobs_author_finds_the_check_in_its_workspace_and_can_run_it(self):
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_core.py"]
        # A check of the capability this job's selection leaves out: it imports a module no author of
        # the job has to offer, and the self-check installed in the workspace must not ask for it.
        (self.root / "tests" / "test_extra.py").write_text("from extra import export\nassert export(7) == '7'\n")
        self.git("add", "."); self.git("commit", "--quiet", "-m", "A test of the optional feature")
        self.manifest["checks"].append({
            "name": "extra-contract", "capabilities": ["extra"], "compare": "output", "inputs": ["tests/test_extra.py"],
            "test_nodes": ["tests/test_extra.py"],
            "argv": [sys.executable, "-B", "-c", "import runpy; runpy.run_path('tests/test_extra.py',run_name='__main__')"]})
        # The author runs the self-check on what it wrote and keeps the report; the drafts lack ``read`` at first.
        self.runner.write_text(
            "from pathlib import Path\nimport subprocess, sys\nroot, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "(root / 'core.py').write_text('VALUE = 1\\n'); (root / 'extra.py').unlink(missing_ok=True)\n"
            "first = subprocess.run([sys.executable, '-B', str(control / 'selfcheck.py')], cwd=root, capture_output=True, text=True)\n"
            f"(root / 'core.py').write_text({fixture.GOOD!r})\n"
            "second = subprocess.run([sys.executable, '-B', str(control / 'selfcheck.py')], cwd=root, capture_output=True, text=True)\n"
            "(control / 'selfcheck-seen.json').write_text('[' + first.stdout + ',' + second.stdout + ']')\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(json.loads(self.control(job, "required-imports.json").read_text()), [{"module": "core", "names": ["read"]}])
        first, second = json.loads(self.control(job, "selfcheck-seen.json").read_text())
        self.assertEqual(first["missing_imports"], [{"module": "core", "names": ["read"]}])  # found without a comparison
        self.assertEqual(second["missing_imports"], [])
        self.assertEqual(result["result"]["attempts"], 1)  # one author call was enough
        self.assertIn("selfcheck.py", self.control(job, "prompt-1").read_text() if self.control(job, "prompt-1").exists()
                      else execution.rewrite.runner_prompt(execution.rewrite.runner_paths(self.private(job, "authoring"))))
        self.assertFalse((self.private(job, "worktree") / ".nanolize-rewrite").exists())  # never part of a candidate


if __name__ == "__main__":
    unittest.main()
