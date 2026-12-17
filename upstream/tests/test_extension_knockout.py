# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The knockout of a compiled extension of a Python package (extension_knockout).

The captures build a real extension module with the C compiler of the machine and are skipped where there
is none, or no header of the interpreter: a module that only carries an extension's name shows nothing of
what a loader does with it."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_leaf_test_design as design_fixture
from nanolize import baseline_guard, capability_verification as scoped
from nanolize import effort_runner, leaf_test_design
from nanolize import leaf_test_validity as validity
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import build_agent_knowledge

POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 300, "strict": True, "knockout_scope": "declared"}
COMPILER = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
SUFFIX = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
PYTHON = [sys.executable, "-B", "-c"]
ENV = {"PYTHONPATH": "."}
# Two functions, one of them with a name that starts with an underscore. With WITH_CLASS a class that takes no
# other members (a static type; PUBLIC_LABEL: one that names the package as its home, as a C type often does),
# with WITH_HEAP a class that takes them and can be derived from (a method, a class method, a length, an
# attribute it computes) and one object of it, with WITH_SUB a submodule the extension makes itself.
SOURCE = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
static PyObject *add(PyObject *self, PyObject *args) {
    long a, b; if (!PyArg_ParseTuple(args, "ll", &a, &b)) return NULL; return PyLong_FromLong(a + b); }
static PyObject *hidden_mul(PyObject *self, PyObject *args) {
    long a, b; if (!PyArg_ParseTuple(args, "ll", &a, &b)) return NULL; return PyLong_FromLong(a * b); }
typedef struct { PyObject_HEAD long value; } Box;
static int Box_init(Box *self, PyObject *args, PyObject *kwds) {
    if (!PyArg_ParseTuple(args, "l", &self->value)) return -1; return 0; }
static PyObject *Box_scaled(Box *self, PyObject *args) {
    long by; if (!PyArg_ParseTuple(args, "l", &by)) return NULL; return PyLong_FromLong(self->value * by); }
static PyMethodDef Box_methods[] = {{"scaled", (PyCFunction)Box_scaled, METH_VARARGS, ""}, {NULL, NULL, 0, NULL}};
#ifdef WITH_CLASS
#ifdef PUBLIC_LABEL
#define BOX_NAME "toy.Box"
#else
#define BOX_NAME "toy._c.Box"
#endif
static PyTypeObject BoxType = {PyVarObject_HEAD_INIT(NULL, 0) .tp_name = BOX_NAME, .tp_basicsize = sizeof(Box),
    .tp_flags = Py_TPFLAGS_DEFAULT, .tp_new = PyType_GenericNew, .tp_init = (initproc)Box_init, .tp_methods = Box_methods};
#endif
#ifdef WITH_HEAP
static PyObject *Heap_make(PyObject *cls, PyObject *args) { return PyObject_CallObject(cls, args); }
static Py_ssize_t Heap_length(Box *self) { return (Py_ssize_t)self->value; }
static PyObject *Heap_twofold(Box *self, void *closure) { return PyLong_FromLong(2 * self->value); }
static PyGetSetDef Heap_computed[] = {{"twofold", (getter)Heap_twofold, NULL, "", NULL}, {NULL, NULL, NULL, NULL, NULL}};
static PyMethodDef Heap_methods[] = {{"scaled", (PyCFunction)Box_scaled, METH_VARARGS, ""},
                                     {"make", (PyCFunction)Heap_make, METH_VARARGS | METH_CLASS, ""}, {NULL, NULL, 0, NULL}};
static PyType_Slot Heap_slots[] = {{Py_tp_init, Box_init}, {Py_tp_methods, Heap_methods}, {Py_tp_new, PyType_GenericNew},
                                   {Py_sq_length, Heap_length}, {Py_tp_getset, Heap_computed}, {0, NULL}};
static PyType_Spec Heap_spec = {"toy._c.Heap", sizeof(Box), 0, Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, Heap_slots};
#endif
#ifdef WITH_SUB
static PyObject *twice(PyObject *self, PyObject *args) {
    long a; if (!PyArg_ParseTuple(args, "l", &a)) return NULL; return PyLong_FromLong(2 * a); }
static PyMethodDef sub_methods[] = {{"twice", twice, METH_VARARGS, ""}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef sub_module = {PyModuleDef_HEAD_INIT, "toy._c.sub", NULL, -1, sub_methods};
#endif
static PyMethodDef methods[] = {{"add", add, METH_VARARGS, ""}, {"_hidden_mul", hidden_mul, METH_VARARGS, ""},
                                {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_c", NULL, -1, methods};
PyMODINIT_FUNC PyInit__c(void) {
    PyObject *made = PyModule_Create(&module);
    if (made == NULL) return NULL;
#ifdef WITH_CLASS
    if (PyType_Ready(&BoxType) < 0) return NULL;
    Py_INCREF(&BoxType);
    if (PyModule_AddObject(made, "Box", (PyObject *)&BoxType) < 0) return NULL;
#endif
#ifdef WITH_HEAP
    PyObject *heap = PyType_FromSpec(&Heap_spec);
    if (heap == NULL || PyModule_AddObject(made, "Heap", heap) < 0) return NULL;
    PyObject *one = PyObject_CallFunction(heap, "l", 1L);
    if (one == NULL || PyModule_AddObject(made, "ONE", one) < 0) return NULL;
#endif
#ifdef WITH_SUB
    PyObject *sub = PyModule_Create(&sub_module);
    if (sub == NULL || PyModule_AddObject(made, "sub", sub) < 0) return NULL;
#endif
    return made;
}
"""
# A second extension module of the package, with one function.
SECOND = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
static PyObject *sub(PyObject *self, PyObject *args) {
    long a, b; if (!PyArg_ParseTuple(args, "ll", &a, &b)) return NULL; return PyLong_FromLong(a - b); }
static PyMethodDef methods[] = {{"sub", sub, METH_VARARGS, ""}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_d", NULL, -1, methods};
PyMODINIT_FUNC PyInit__d(void) { return PyModule_Create(&module); }
"""


def built(root, product="toy/_c" + SUFFIX, source="toy/_c.c", flags=()):
    """Build the extension as an owner's recipe would leave it, or skip the test where that cannot be done."""
    if COMPILER is None or not Path(sysconfig.get_paths()["include"], "Python.h").is_file():
        raise unittest.SkipTest("no C compiler or no header of the interpreter")
    made = subprocess.run([COMPILER, "-shared", "-fPIC", "-I" + sysconfig.get_paths()["include"], *flags,
                           *(["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else []), source,
                           "-o", product], cwd=root, capture_output=True, text=True)
    if made.returncode:
        raise unittest.SkipTest("the extension does not build here: " + made.stderr[-200:])
    return product


class Toy(unittest.TestCase):
    """A package ``toy`` whose ``__init__`` imports its extension ``toy._c`` at the top: the wrapper is one leaf
    (``toy/__init__.py``, ``toy/ops.py``), the extension's source another (``kernel``: ``toy/_c.c``)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "toy").mkdir()
        (self.root / ".gitignore").write_text("*.so\n*.pyd\n")
        (self.root / "toy/__init__.py").write_text("from . import _c\nfrom .ops import add, mul\n")
        (self.root / "toy/ops.py").write_text(
            "from . import _c\n\n\ndef add(a, b):\n    return _c.add(a, b)\n\n\n"
            "def mul(a, b):\n    return _c._hidden_mul(a, b)\n")
        (self.root / "toy/_c.c").write_text(SOURCE)
        self.manifest = {"schema_version": 1, "name": "Toy", "goal": "Knock an extension out", "capabilities": [
            {"id": "app", "label": "App", "parent": None, "required": True},
            {"id": "wrapper", "label": "Wrapper", "parent": "app", "required": True,
             "paths": ["toy/__init__.py", "toy/ops.py"]},
            {"id": "kernel", "label": "Kernel", "parent": "app", "paths": ["toy/_c.c"]}],
            "checks": [self.check("wrapper-add", "wrapper", "import toy\nprint(toy.add(2, 3))\n", output=True)]}

    def check(self, name, leaf, text, output=False, argv=None):
        return {"name": name, "capabilities": [leaf], "env": dict(ENV), "argv": argv or [*PYTHON, text],
                **({"compare": "output"} if output else {})}

    def commit(self):
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "toy"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def captured(self, record, **policy):
        """A capture with the knockout on, unless ``policy`` says of the switch what an owner says (None: nothing)."""
        said = {"extension_knockout": True, **policy}
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        baseline = scoped.capture_capability_baseline(
            self.root, plan, allow_execution=True, _prepared=record,
            check_validation={**POLICY, **{key: value for key, value in said.items() if value is not None}})
        return plan, baseline, baseline["validity"]["matrix"]


class ExtensionKnockoutTests(Toy):
    def test_a_check_is_a_valid_test_of_an_extension_leaf_only_where_it_calls_the_extension(self):
        # The package cannot be imported without its extension, so withholding the built module said nothing of
        # any check, and all of them counted for the kernel without evidence: one that only imports the package
        # like one that computes with the extension. With the extension's functions replaced in the check's
        # process, a check that calls one fails by behavior and one that calls none passes.
        isolated = ("import subprocess, sys\nshown = subprocess.run([sys.executable, '-I', '-c', "
                    "'import sys; sys.path.insert(0, \".\"); import toy; print(toy.add(2, 3))'], "
                    "capture_output=True, text=True, check=True)\nassert shown.stdout.strip() == '5'\n")
        self.manifest["checks"] += [
            self.check("kernel-add", "kernel", "import toy\nprint(toy.add(2, 3))\n", output=True),
            # Through a function of the extension whose name starts with an underscore: replaced like any other.
            self.check("kernel-hidden", "kernel", "import toy\nassert toy.mul(2, 3) == 6\n"),
            self.check("kernel-imports", "kernel", "import toy\n"),
            # In a child that reads no PYTHONPATH the extension works: such a test is not reached, and is no
            # valid test by the weaker knockout either (the built module is not withheld for it again).
            self.check("kernel-isolated", "kernel", isolated),
            # No Python interpreter is what this check starts, and this one's interpreter reads no PYTHONPATH:
            # no startup file is loaded under either, and each keeps its pair and says so.
            self.check("kernel-shell", "kernel", "", argv=["sh", "-c", '"' + sys.executable + '" -B -c "import toy"']),
            self.check("kernel-unread", "kernel", "", output=True,
                       argv=[sys.executable, "-E", "-B", "-c", "import toy\nprint(toy.add(2, 3))\n"])]
        self.commit()
        product = built(self.root)
        record = baseline_guard._prepared(self.root, [product], ["toy/_c.c"])[0]
        runs, hooks = validity._tree_runs, []

        def recording(root, commit, snapshot, tree, knocked, names, *rest, **options):
            hooks.append((tree.name, options.get("hook") is not None))
            return runs(root, commit, snapshot, tree, knocked, names, *rest, **options)
        with patch.object(validity, "_tree_runs", recording):
            plan, baseline, matrix = self.captured(record)
        self.assertEqual(validity.withheld(plan, record), {"kernel": [product]})
        named = {"extension": ["toy._c"]}
        unsure = {"outcome": "not_assessable", "reason": "no_exclusive_python_source",
                  "withheld_inconclusive": "project_import_fails_without_built_product"}
        unread = {**unsure, "extension_not_knocked_out": {"reason": "no_python_command"}}
        self.assertEqual({name: matrix[name]["kernel"] for name in matrix if name.startswith("kernel")}, {
            "kernel-add": {"outcome": "killed", "kill_kind": "behavior", **named},
            "kernel-hidden": {"outcome": "killed", "kill_kind": "behavior", **named},
            "kernel-imports": {"outcome": "survived", **named},
            "kernel-isolated": {"outcome": "survived", **named},
            "kernel-shell": unread, "kernel-unread": unread})
        self.assertEqual(matrix["wrapper-add"]["wrapper"], {"outcome": "killed", "kill_kind": "behavior"})
        coverage = baseline["leaf_coverage"]
        self.assertEqual(coverage["valid_tests"]["kernel"], ["kernel-add", "kernel-hidden", "kernel-shell", "kernel-unread"])
        # What the record's issue says of a check under which the module was not knocked out.
        self.assertEqual({issue["detail"] for issue in baseline["validity"]["issues"]
                          if issue["code"] == "leaf_knockout_not_assessable"}, {validity.EXTENSION_NOT_KNOCKED})
        # The control is the original as the baseline ran it: no startup file stands before a check there.
        self.assertTrue([name for name, hooked in hooks if hooked])
        self.assertFalse([name for name, hooked in hooks if hooked and name.startswith("control")])
        self.assertEqual([hooked for name, hooked in hooks if name.startswith("control")][:1], [False])
        # What the record says of it: of the two checks that passed, and once of the knockout.
        survived = [issue for issue in baseline["validity"]["issues"] if issue["code"] == "check_not_discriminative"]
        self.assertEqual({issue["check"]: issue["detail"] for issue in survived},
                         dict.fromkeys(("kernel-imports", "kernel-isolated"), validity.EXTENSION_SURVIVAL))
        self.assertIn(validity.EXTENSION_KNOCKED, baseline["validity"]["limitations"])
        # The switch: where the owner says nothing of it the knockout is off, and every check of the kernel
        # counts, as it did. (The one whose child fails without the built module is then a valid test by the
        # weaker knockout.)
        _, off, matrix = self.captured(record, extension_knockout=None)
        self.assertEqual({name: matrix[name]["kernel"] for name in matrix if name.startswith("kernel")}, {
            **dict.fromkeys(("kernel-add", "kernel-hidden", "kernel-imports", "kernel-shell", "kernel-unread"), unsure),
            "kernel-isolated": {"outcome": "killed", "kill_kind": "built_product_withheld", "withheld": [product]}})
        self.assertNotIn(validity.EXTENSION_KNOCKED, off["validity"]["limitations"])
        self.assertEqual(len(off["leaf_coverage"]["valid_tests"]["kernel"]), 6)

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
    def test_a_runner_that_prints_the_failure_is_not_handed_what_the_knocked_call_was_handed(self):
        # pytest prints a failure with the arguments of its last frame, and builds the whole text of each
        # argument first. The frame a replaced function raises in is that last frame: had it kept what the
        # call handed it, a test that hands the extension an object of gigabytes would have filled the
        # machine's memory in the knocked run alone (in the original's the test passes and nothing is
        # printed). Here the text of what a test hands over, once anybody asks for it, ends the process as
        # one whose tests passed. So both tests are killed by behavior only where the runner is not handed
        # the object: the one that calls the extension itself, and the one that calls it through a function
        # of the package (whose frame holds the object too, and is not the last one).
        (self.root / "tests").mkdir()
        (self.root / "tests/test_kernel.py").write_text(
            "import os\n\nimport toy\nfrom toy import _c\n\n\nclass Handed(int):\n    def __repr__(self):\n"
            "        os._exit(0)\n\n\ndef test_the_extension_itself():\n    assert _c.add(Handed(2), 3) == 5\n\n\n"
            "def test_through_the_package():\n    assert toy.add(Handed(2), 3) == 5\n")
        # In pytest's own default style, whatever the environment of this test asks of pytest: a style that
        # prints no arguments would ask nobody for the text, with or without what is tested here.
        pytest = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=auto"]
        self.manifest["checks"] += [
            self.check("kernel-itself", "kernel", "", argv=[*pytest, "tests/test_kernel.py::test_the_extension_itself"]),
            self.check("kernel-through", "kernel", "", argv=[*pytest, "tests/test_kernel.py::test_through_the_package"])]
        self.commit()
        product = built(self.root)
        record = baseline_guard._prepared(self.root, [product], ["toy/_c.c"])[0]
        _, _, matrix = self.captured(record)
        killed = {"outcome": "killed", "kill_kind": "behavior", "extension": ["toy._c"]}
        self.assertEqual({name: matrix[name]["kernel"] for name in ("kernel-itself", "kernel-through")}, {
            "kernel-itself": {**killed, "failed_cases": ["tests.test_kernel::test_the_extension_itself"]},
            "kernel-through": {**killed, "failed_cases": ["tests.test_kernel::test_through_the_package"]}})

    def test_without_a_record_the_module_is_the_leaf_s_by_the_name_of_its_source_beside_it(self):
        # No recipe says what it builds from: the built module is the leaf's whose source file lies beside it and
        # has its name (toy/_c.c and toy/_c.*.so). A source of that name in another directory is no reason (its
        # leaf keeps its pair), and a module of that kind that cannot be imported is not knocked out: the pairs
        # of its leaf say why, and count as they did.
        (self.root / "toy/_broken.c").write_text("/* never built into anything that loads */\n")
        (self.root / "lib").mkdir()
        (self.root / "lib/c.c").write_text("/* named as the module, and built into nothing */\n")
        (self.root / "toy/_gone.c").write_text("/* never built into anything that loads either */\n")
        (self.root / "toy/gone_names.py").write_text("LIMIT = 3\n")  # a Python file of the leaf with no function
        self.manifest["capabilities"] += [
            {"id": "broken", "label": "Broken", "parent": "app", "paths": ["toy/_broken.c"]},
            {"id": "handed", "label": "Handed on", "parent": "app", "paths": ["toy/_gone.c", "toy/gone_names.py"]},
            {"id": "other", "label": "Other", "parent": "app", "paths": ["lib/c.c"]}]
        self.manifest["checks"] += [
            self.check("kernel-add", "kernel", "import toy\nprint(toy.add(2, 3))\n", output=True),
            self.check("kernel-imports", "kernel", "import toy\n"),
            self.check("broken-imports", "broken", "import toy\n"),
            self.check("handed-imports", "handed", "import toy\n"),
            self.check("other-imports", "other", "import toy\n")]
        self.commit()
        built(self.root)
        # It has an extension module's name and names the function such a module starts with, and is none.
        (self.root / ("toy/_broken" + SUFFIX)).write_bytes(b"\x7fELF PyInit__broken\0")
        (self.root / ("toy/_gone" + SUFFIX)).write_bytes(b"\x7fELF PyInit__gone\0")
        (self.root / "toy/libhelp.so").write_bytes(b"\x7fELF a library of another kind: nothing is asked of it")
        plan, baseline, matrix = self.captured([])
        self.assertEqual(validity.withheld(plan, []), {})
        self.assertEqual((matrix["kernel-add"]["kernel"], matrix["kernel-imports"]["kernel"]), (
            {"outcome": "killed", "kill_kind": "behavior", "extension": ["toy._c"]},
            {"outcome": "survived", "extension": ["toy._c"]}))
        plain = {"outcome": "not_assessable", "reason": "no_exclusive_python_source", "nothing_to_knock_out": True}
        self.assertEqual((matrix["broken-imports"]["broken"], matrix["other-imports"]["other"]), (
            {**plain, "extension_not_knocked_out": {"modules": ["toy._broken"], "reason": "import_failed"}}, plain))
        # The same of a leaf whose Python files hold no function: the knockout of them has nothing to replace.
        self.assertEqual(matrix["handed-imports"]["handed"], {
            "outcome": "not_assessable", "reason": "no_function_bodies",
            "extension_not_knocked_out": {"modules": ["toy._gone"], "reason": "import_failed"}})
        valid = baseline["leaf_coverage"]["valid_tests"]
        self.assertEqual((valid["kernel"], valid["broken"], valid["other"]), (["kernel-add"], ["broken-imports"], ["other-imports"]))

    def test_two_modules_of_two_leaves_are_told_apart_also_where_a_record_names_both(self):
        # The record does not say which recipe built which file: it gives every leaf below the recipes' inputs
        # every file the preparation left. Read alone, it made the functions of BOTH modules raise for each
        # leaf, and a check that calls only the other leaf's module was a valid test "by behavior". The module
        # that lies beside the leaf's source under its name is the leaf's, and no other.
        (self.root / "toy/_d.c").write_text(SECOND)
        (self.root / "toy/__init__.py").write_text("from . import _c, _d\nfrom .ops import add, mul\n")
        self.manifest["capabilities"].append({"id": "kernel_d", "label": "Kernel d", "parent": "app", "paths": ["toy/_d.c"]})
        self.manifest["checks"] += [
            self.check("d-calls-c-only", "kernel_d", "import toy\nprint(toy.add(2, 3))\n", output=True),
            self.check("d-calls-d", "kernel_d", "import toy\nprint(toy._d.sub(5, 3))\n", output=True),
            self.check("c-calls-c", "kernel", "import toy\nprint(toy.add(2, 3))\n", output=True)]
        self.commit()
        first, second = built(self.root), built(self.root, "toy/_d" + SUFFIX, "toy/_d.c")
        record = baseline_guard._prepared(self.root, [first, second], ["toy"])[0]
        plan, baseline, matrix = self.captured(record)
        self.assertEqual(validity.withheld(plan, record), {"kernel": [first, second], "kernel_d": [first, second]})
        self.assertEqual((matrix["d-calls-c-only"]["kernel_d"], matrix["d-calls-d"]["kernel_d"], matrix["c-calls-c"]["kernel"]), (
            {"outcome": "survived", "extension": ["toy._d"]},
            {"outcome": "killed", "kill_kind": "behavior", "extension": ["toy._d"]},
            {"outcome": "killed", "kill_kind": "behavior", "extension": ["toy._c"]}))
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["kernel_d"], ["d-calls-d"])

    def test_where_the_module_defines_a_class_a_check_that_passes_counts_as_it_did(self):
        # A class that takes no other members (a static type, as most C extensions define) keeps its methods,
        # so a correct test of the leaf through one passes with every function of the module raising. It is not
        # said to have survived: its pair is the one it has without this knockout, and names what was left. A
        # kill there is a kill.
        self.manifest["checks"] += [
            self.check("kernel-add", "kernel", "import toy\nprint(toy.add(2, 3))\n", output=True),
            self.check("kernel-method", "kernel", "import toy\nassert toy._c.Box(5).scaled(3) == 15\n")]
        self.commit()
        built(self.root, flags=["-DWITH_CLASS"])
        _, baseline, matrix = self.captured([])
        self.assertEqual(matrix["kernel-add"]["kernel"], {"outcome": "killed", "kill_kind": "behavior", "extension": ["toy._c"]})
        self.assertEqual(matrix["kernel-method"]["kernel"], {
            "outcome": "not_assessable", "reason": "no_exclusive_python_source",
            "partly_knocked_out": True, "unreplaced": ["toy._c:Box (class)"], "extension": ["toy._c"]})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["kernel"], ["kernel-add", "kernel-method"])
        self.assertNotIn("check_not_discriminative", {issue["code"] for issue in baseline["validity"]["issues"]})
        self.assertEqual([issue["detail"] for issue in baseline["validity"]["issues"]
                          if issue["code"] == "leaf_knockout_not_assessable"], [validity.EXTENSION_PARTLY])

    def test_a_leaf_whose_python_only_hands_the_module_s_names_on_is_judged_through_the_extension(self):
        # The leaf owns a Python file with no function of its own beside the extension's source: the knockout of
        # its Python finds nothing to replace, and the extension's functions are replaced instead.
        (self.root / "toy/fast.py").write_text("from ._c import add\n")
        self.manifest["capabilities"][2]["paths"].append("toy/fast.py")
        self.manifest["checks"] += [
            self.check("kernel-add", "kernel", "import toy.fast\nprint(toy.fast.add(2, 3))\n", output=True),
            self.check("kernel-imports", "kernel", "import toy.fast\n")]
        self.commit()
        built(self.root)
        _, baseline, matrix = self.captured([])
        self.assertEqual((matrix["kernel-add"]["kernel"], matrix["kernel-imports"]["kernel"]), (
            {"outcome": "killed", "kill_kind": "behavior", "extension": ["toy._c"]},
            {"outcome": "survived", "extension": ["toy._c"]}))


# One program for both roles of a design: a designer (its payload holds a leaf) answers with two files, one
# that calls the extension inside its test and one that only loads the package; a reviewer accepts what it is given.
RUNNER = """import json, sys
result, log = sys.argv[1:3]
lines = sys.stdin.read().splitlines()
payload = next(json.loads(line) for line in lines if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps({"payload": payload, "told": any(
        "and that has no Python function to knock out, is knocked out through the built module" in line for line in lines)}) + "\\n")
directory = payload.get("directory", "")
files = {"test_add.py": "import toy\\n\\n\\ndef test_add():\\n    assert toy.add(2, 3) == 5\\n",
         "test_loads.py": "import toy\\n\\n\\ndef test_loads():\\n    assert callable(toy.add)\\n"}
answer = {"tests": [{"path": directory + name, "content": content, "features": [], "knowledge_ids": []}
                    for name, content in sorted(files.items())]} if "leaf" in payload else {
    "verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
"""


class DesignTests(Toy):
    def test_the_designer_and_the_reviewer_of_such_a_leaf_are_told_of_the_knockout_their_file_meets(self):
        # The design asks the kernel's designer for pytest files. Its request says that the leaf is knocked out
        # through its built module, and its instructions say what that replaces; the file that calls the
        # extension is accepted and its reviewer reads the same paragraph with the entry's word, and the file
        # that only loads the package is refused with what the knockout did.
        (self.root / "tests").mkdir()
        (self.root / "tests/run_one.py").write_text(design_fixture.RUN_ONE)
        self.manifest["checks"].append(self.check("kernel-weak", "kernel", "import toy\n"))
        self.commit()
        built(self.root)
        base = Path(self.root.parent, self.root.name + "-design")
        base.mkdir()
        self.addCleanup(shutil.rmtree, base, True)
        (base / "runner.py").write_text(RUNNER)
        log, manifest = base / "runner.log", build_agent_knowledge(self.root, self.manifest)["manifest"]
        runner = effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(base / "runner.py"), "{result_path}", str(log)], "run_timeout": 60})
        template = leaf_test_design._template({"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                                               "env": dict(ENV)})
        made, folder = leaf_test_design._private_repository, "tests/nanolize_contracts/kernel/"

        def lent(*arguments, **options):
            tree = made(*arguments, **options)
            validity._lend_built(self.root, tree, [])  # as a job lends its design's tree what a build left
            return tree

        def design(number, **policy):
            log.unlink(missing_ok=True)
            with patch.object(leaf_test_design, "_private_repository", lent):
                _, commit, directory, identity = leaf_test_design._setup(self.root, "HEAD", base / ("state-%d" % number), "tests")
                tree = leaf_test_design._private_repository(self.root, commit, directory / "tree")
                accepted, rejected, failures, _ = leaf_test_design.design_tests(
                    tree, commit, plan_capabilities(tree, manifest, excluded=[]), ["kernel"],
                    validity.validate_policy({**design_fixture.POLICY, **policy}), template, directory, identity,
                    runner, runner, 1, time.time() + 600, None, prepared=[])
            said = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(failures, [])
            return ({test["path"] for test in accepted}, {item["path"]: item["reasons"] for item in rejected},
                    next(item for item in said if "leaf" in item["payload"]),
                    [(test["path"], test["knockout"], item["told"]) for item in said for test in item["payload"].get("tests", [])])
        accepted, rejected, asked, reviewed = design(1, extension_knockout=True)
        self.assertEqual((asked["payload"]["knockout"], asked["payload"]["extension_modules"], asked["told"]),
                         ("extension", ["toy._c"], True))
        self.assertEqual((accepted, reviewed), ({folder + "test_add.py"}, [(folder + "test_add.py", "extension", True)]))
        self.assertEqual(list(rejected), [folder + "test_loads.py"])
        self.assertEqual(rejected[folder + "test_loads.py"][0], "no_behavioral_knockout_failure")
        self.assertEqual(rejected[folder + "test_loads.py"][1], leaf_test_design.TOLD.EXTENSION_NOTE % "toy._c")
        # Without the switch the leaf is one with nothing to knock out, as it was: both files count, and
        # neither session reads the paragraph.
        accepted, rejected, asked, reviewed = design(2)
        self.assertEqual((asked["payload"]["knockout"], "extension_modules" in asked["payload"], asked["told"]),
                         ("none", False, False))
        self.assertEqual((accepted, rejected, sorted(reviewed)), (
            {folder + "test_add.py", folder + "test_loads.py"}, {},
            [(folder + "test_add.py", "none", False), (folder + "test_loads.py", "none", False)]))

    def test_the_paragraph_stands_in_both_prompts_where_it_applies_and_in_neither_where_it_does_not(self):
        said = leaf_test_design.prompts.text("shared.knockout.extension")
        self.assertEqual((leaf_test_design._extension_told(True), leaf_test_design._extension_told(False)), ("\n\n" + said, ""))
        # The designer reads it after its instructions with the payload's field, the review of a file that
        # failed there after its own; no builder holds it, so no other session reads it.
        told = leaf_test_design._edition_told
        self.assertEqual((told({"knockout": "extension", "extension_modules": ["toy._c"]}), told({"knockout": "none"}),
                          told({"knockout": "built_product"}), told({})), ("\n\n" + said, "", "", ""))
        self.assertTrue(told({"knockout": "extension", "kept_files": []}).endswith("\n\n" + said))
        self.assertEqual((leaf_test_design._designer_prompt(60).count(said), leaf_test_design._reviewer_prompt().count(said)), (0, 0))
        # What a file that passed there is told names the modules, and a pair of another knockout gets nothing of it.
        notes = leaf_test_design._knockout_notes
        self.assertEqual(notes("no_behavioral_knockout_failure", {"outcome": "survived", "extension": ["toy._c", "toy._d"]}),
                         (leaf_test_design.TOLD.EXTENSION_NOTE % "toy._c, toy._d",))
        self.assertNotIn(leaf_test_design.TOLD.EXTENSION_NOTE % "toy._c",
                         notes("no_behavioral_knockout_failure", {"outcome": "survived", "withheld": ["toy/_c.so"]}))
        # Nor a file that failed there in a way that shows no behavior: it did not pass.
        self.assertEqual(notes("no_behavioral_knockout_failure", {"outcome": "killed", "kill_kind": "unknown", "extension": ["toy._c"]}), ())

    def test_a_designer_is_told_of_the_knockout_only_where_its_files_will_meet_it(self):
        # The leaf's module, read as a trial reads it, for a command that loads a startup file; nothing where
        # the command is another program (its files are never run with the knockout), where the session writes
        # no pytest file for the leaf, or where the policy does not turn the knockout on.
        self.commit()
        built(self.root)
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        python = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}"], "env": dict(ENV)}
        told = lambda commands, **policy: leaf_test_design._through_extension(
            self.root, plan, validity.validate_policy({**POLICY, **policy}), [], {"kernel", "wrapper"}, commands)
        self.assertEqual(told({"kernel": python}, extension_knockout=True), {"kernel": ["toy._c"]})
        self.assertEqual([told({"kernel": {**python, "argv": ["pytest", "{test_file}"]}}, extension_knockout=True),
                          told({"kernel": {**python, "argv": [sys.executable, "-E", "run.py"]}}, extension_knockout=True),
                          told({}, extension_knockout=True), told({"kernel": python}), told({"kernel": python}, extension_knockout=False)],
                         [{}, {}, {}, {}, {}])


class PlainProjectTests(unittest.TestCase):
    """A project of Python files alone: no compiler is needed, so these run wherever the tests run."""

    def captured(self, never, **said):
        """The pair of the one check of a plain project under a policy that says ``said`` of the switch, with
        the functions of the knockout named in ``never`` standing for an error."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "core.py").write_text("def run(value):\n    return value * 2\n")
        manifest = {"schema_version": 1, "name": "Plain", "goal": "Nothing of an extension", "capabilities": [
            {"id": "app", "label": "App", "parent": None, "required": True},
            {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]}],
            "checks": [{"name": "core-output", "capabilities": ["core"], "compare": "output",
                        "argv": [*PYTHON, "from core import run; print(run(3))"]}]}
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "plain"]):
            subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
        from nanolize import extension_knockout

        def refused(*arguments, **named):
            raise AssertionError("nothing of the extension knockout runs here")
        with contextlib.ExitStack() as stack:
            for name in never:
                stack.enter_context(patch.object(extension_knockout, name, refused))
            baseline = scoped.capture_capability_baseline(
                root, plan_capabilities(root, manifest, excluded=[]), allow_execution=True,
                check_validation={**POLICY, **said})
        return baseline["validity"]["matrix"]["core-output"]["core"], baseline["validity"]["limitations"]

    def test_a_project_without_an_extension_starts_no_probe_and_gets_no_startup_file(self):
        pair, _ = self.captured(("probe", "write"), extension_knockout=True)
        self.assertEqual(pair, {"outcome": "killed", "kill_kind": "behavior"})

    def test_the_knockout_is_off_unless_the_policy_turns_it_on_and_then_reads_nothing(self):
        # The default, and what a capture does without the switch or with it off: no candidate is looked for,
        # and the pair and the record's limitations are the ones a capture with the knockout on gives a
        # project that has no extension.
        from nanolize import extension_knockout
        self.assertIs(extension_knockout.DEFAULT, False)
        on = self.captured((), extension_knockout=True)
        for said in ({}, {"extension_knockout": False}):
            with self.subTest(said=said):
                self.assertEqual(self.captured(("candidates", "probe", "write", "no_function"), **said), on)
        self.assertNotIn(validity.EXTENSION_KNOCKED, on[1])


class ModuleTests(unittest.TestCase):
    """What needs no capture: the names, the policy, and the startup file by itself."""

    def test_which_file_is_an_extension_module_and_under_which_name_it_is_imported(self):
        from nanolize import extension_knockout as knockout
        self.assertEqual([knockout.binary_stem(name) for name in (
            "_c.cpython-311-x86_64-linux-gnu.so", "_c.abi3.so", "_c.so", "_c.cp311-win_amd64.pyd", "_c.pyd",
            "libz.so.1", "_c.py", "not-a-name.so", "c.txt")],
            ["_c", "_c", "_c", "_c", "_c", None, None, None, None])
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for name in ("pkg/sub/__init__.py", "pkg/__init__.py", "src/lib/__init__.py", "loose/_x.so"):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text("")
        checks = {"a": {"env": {"PYTHONPATH": "src" + os.pathsep + "/elsewhere" + os.pathsep + "../out"}}, "b": {}}
        roots = knockout.import_roots(checks)
        self.assertEqual(roots, ["src", ""])
        self.assertEqual([knockout.module_name(path, roots, root) for path in (
            "pkg/sub/_c.cpython-311-x86_64-linux-gnu.so", "src/lib/_fast.so", "_top.so", "loose/_x.so", "pkg/readme.txt")],
            ["pkg.sub._c", "lib._fast", "_top", None, None])
        self.assertEqual([knockout._same_name(source, "_speedups") for source in (
            "pkg/_speedups.c", "pkg/speedups.cpp", "pkg/_speedupsmodule.c", "pkg/SPEEDUPS.c", "pkg/other.c")],
            [True, True, True, True, False])
        # The function a module starts with, as a whole name: _core's is not _c's.
        (root / "one.so").write_bytes(b"\x7fELF PyInit__core\0")
        self.assertEqual([knockout.starts_module(root / "one.so", stem) for stem in ("_core", "_c")], [True, False])
        self.assertEqual([knockout.starts_module(root / name, "_c") for name in ("absent.so", "loose/_x.so")], [False, False])
        # Which command loads a startup file: an interpreter by its first word, with no option that switches it off.
        self.assertEqual([knockout.loads_startup({"argv": argv}) for argv in (
            ["python3", "-B", "-m", "pytest", "t.py"], ["/venv/bin/python", "-c", "x"], ["python", "-W", "error", "-c", "x"],
            ["python", "-E", "-c", "x"], ["python", "-IB", "-c", "x"], ["python", "-S", "t.py"], ["python", "t.py", "-E"],
            ["pytest", "t.py"], ["sh", "-c", "python t.py"], ["python", "-W", "error", "-E", "-c", "x"],
            ["python", "-X", "dev", "-I", "t.py"], ["python", "-Werror", "-m", "pytest"])],
            [True, True, True, False, False, False, True, False, False, False, False, True])

    def test_which_module_is_a_leaf_s(self):
        from nanolize import extension_knockout as knockout
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        module = lambda stem: b"\x7fELF PyInit_" + stem.encode() + b"\0"
        for name, content in {"pkg/__init__.py": b"", "pkg/_a.c": b"", "pkg/_a.so": module("_a"), "pkg/_b.so": module("_b"),
                              "pkg/csrc/impl.cpp": b"", "pkg/csrc/b.c": b"", "pkg/wrap.py": b"def f():\n    return 1\n",
                              "pkg/names.py": b"from ._a import add\n", "pkg/libplain.so": b"\x7fELF no module",
                              "lib/a.c": b"", "bare/_x.c": b"", "bare/_x.so": module("_x"),
                              "pkg/_s.c": b"", "pkg/_s.so": module("_s"), "pkg/_s.py": b""}.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(content)

        def found(owned, built=None, rewritten=None):
            rewritten = rewritten if rewritten is not None else {leaf: [name for name in files if name.endswith(".py")]
                                                                 for leaf, files in owned.items()}
            return knockout.candidates(root, {}, {}, built or {}, owned, rewritten)
        a = {"path": "pkg/_a.so", "module": "pkg._a"}
        # By name: the module beside the leaf's source, under its name; a source of that name elsewhere is none.
        self.assertEqual(found({"k": ["pkg/_a.c"], "far": ["lib/a.c"], "py": ["pkg/wrap.py"]}),
                         {"k": {"by": "name", "items": [a], "left": []}})
        # A leaf with a Python function is no candidate's, one whose Python only hands names on is.
        self.assertEqual(found({"k": ["pkg/_a.c", "pkg/wrap.py"]}), {})
        self.assertEqual(found({"k": ["pkg/_a.c", "pkg/names.py"]}), {"k": {"by": "name", "items": [a], "left": []}})
        # By the record: the one native binary the preparation left, where no module is the leaf's by name.
        self.assertEqual(found({"k": ["pkg/csrc/impl.cpp"]}, {"k": ["pkg/_a.so", "pkg/generated.py"]}),
                         {"k": {"by": "record", "items": [a], "left": []}})
        # Several native binaries and no name: nothing says which is the leaf's, and each module says so.
        self.assertEqual(found({"k": ["pkg/csrc/impl.cpp"]}, {"k": ["pkg/_a.so", "pkg/_b.so"]}),
                         {"k": {"by": "record", "items": [], "left": [{"path": "pkg/_a.so", "reason": "several_built_binaries"},
                                                                    {"path": "pkg/_b.so", "reason": "several_built_binaries"}]}})
        self.assertEqual(found({"k": ["pkg/csrc/impl.cpp"]}, {"k": ["pkg/_a.so", "pkg/libplain.so"]}),
                         {"k": {"by": "record", "items": [], "left": [{"path": "pkg/_a.so", "reason": "several_built_binaries"}]}})
        # With a record and a name, the name decides: the other leaf's module is not this leaf's.
        self.assertEqual(found({"k": ["pkg/_a.c"], "d": ["pkg/csrc/b.c"]}, {"k": ["pkg/_a.so", "pkg/_b.so"], "d": ["pkg/_a.so", "pkg/_b.so"]})["k"],
                         {"by": "name", "items": [a], "left": []})
        # A library of another kind is none and leaves nothing; a module in no package, or behind a Python
        # source of its name, is none and says why.
        self.assertEqual(found({"k": ["pkg/csrc/impl.cpp"]}, {"k": ["pkg/libplain.so"]}), {})
        self.assertEqual(found({"x": ["bare/_x.c"], "s": ["pkg/_s.c"]}), {
            "x": {"by": "name", "items": [], "left": [{"path": "bare/_x.so", "reason": "no_import_name"}]},
            "s": {"by": "name", "items": [], "left": [{"path": "pkg/_s.so", "reason": "python_source_beside"}]}})
        # Nothing is read for a project without compiled source and without a record.
        with patch.object(knockout, "no_function", side_effect=AssertionError("nothing is read")):
            self.assertEqual(found({"py": ["pkg/wrap.py"], "more": ["pkg/names.py"]}), {})

    def test_what_is_asked_of_a_module_and_what_each_answer_means(self):
        from nanolize import extension_knockout as knockout
        found = {"k": {"by": "name", "items": [{"path": "pkg/_a.so", "module": "pkg._a"}], "left": []},
                 "d": {"by": "name", "items": [{"path": "pkg/_b.so", "module": "pkg._b"}],
                       "left": [{"path": "pkg/_z.so", "reason": "no_import_name"}]}}
        checks = {"first": {"argv": ["/one/python", "-c", "x"], "timeout": 30},
                  "tool": {"argv": ["pytest", "t.py"], "timeout": 30},
                  "for-d": {"argv": ["/two/python", "-m", "pytest"], "timeout": 7, "env": {"PYTHONPATH": "src"}}}
        asked = []

        def run(tree, check):
            asked.append((check["argv"][0], check["argv"][-1], check["timeout"], check.get("env")))
            said = {"pkg._a": {"status": "ok", "file": os.path.normcase(os.path.realpath("/export/pkg/_a.so")),
                               "functions": 3, "left": ["pkg._a:Box (class)"]},
                    "pkg._b": {"status": "import_failed", "error": "ImportError"}}[check["argv"][-1]]
            return {"status": "passed", "stdout": "noise\n" + knockout.MARK + json.dumps(said) + "\n"}
        with patch.object(knockout.core, "_run_check", run):
            answers = knockout.probe("/export", found, checks, ["first", "tool", "for-d"], {"for-d": {"d"}}, time.monotonic() + 60)
        # Each module is asked by a process of its own, with a check of its leaf where one loads a startup file.
        self.assertEqual(asked, [("/two/python", "pkg._b", 7, {"PYTHONPATH": "src"}), ("/one/python", "pkg._a", 30, None)])
        through, not_through = knockout.judged(found, answers, "/export")
        self.assertEqual(through, {"k": {"modules": ["pkg._a"], "paths": ["pkg/_a.so"], "unreplaced": ["pkg._a:Box (class)"], "others": []}})
        self.assertEqual(not_through, {"d": {"modules": ["pkg/_z.so", "pkg._b"], "reason": "no_import_name"}})
        # Every other answer: why the module is not knocked out.
        def reason(answer, tree="/export"):
            one = {"k": found["k"]}
            return knockout.judged(one, {"pkg._a": answer} if answer else {}, tree)[1]["k"]["reason"]
        ok = {"status": "ok", "file": os.path.normcase(os.path.realpath("/export/pkg/_a.so")), "functions": 2, "left": []}
        self.assertEqual([reason(answer) for answer in (
            {**ok, "file": "/site-packages/pkg/_a.so"}, {**ok, "functions": 0}, {"status": "not_an_extension_module"},
            {"status": "probe_timed_out"}, None)],
            ["loaded_from_another_file", "no_function", "not_an_extension_module", "probe_timed_out", "probe_gave_no_answer"])
        self.assertEqual(reason(None, None), "no_export")
        with patch.object(knockout.core, "_run_check", lambda tree, check: {"status": "timed_out", "stdout": ""}):
            self.assertEqual(knockout.probe("/export", {"k": found["k"]}, checks, ["first"], {}, time.monotonic() + 60),
                             {"pkg._a": {"status": "probe_timed_out"}})
        with patch.object(knockout.core, "_run_check", lambda tree, check: {"status": "failed", "stdout": "died"}):
            self.assertEqual(knockout.probe("/export", {"k": found["k"]}, checks, ["first"], {}, time.monotonic() + 60),
                             {"pkg._a": {"status": "probe_gave_no_answer"}})
        # No check loads a startup file, or the budget is gone: nothing is started.
        with patch.object(knockout.core, "_run_check", side_effect=AssertionError("no process")):
            self.assertEqual(knockout.probe("/export", {"k": found["k"]}, checks, ["tool"], {}, time.monotonic() + 60),
                             {"pkg._a": {"status": "no_python_check"}})
            self.assertEqual(knockout.probe("/export", {"k": found["k"]}, checks, ["first"], {}, time.monotonic()),
                             {"pkg._a": {"status": "probe_timed_out"}})
        # A candidate that is not knocked out beside one that is: code of the leaf that a knocked run leaves.
        both = {"k": {"by": "name", "items": [*found["k"]["items"], {"path": "pkg/_b.so", "module": "pkg._b"}], "left": []}}
        self.assertEqual(knockout.judged(both, {"pkg._a": ok, "pkg._b": {"status": "import_failed"}}, "/export")[0]["k"]["unreplaced"],
                         ["pkg._b (module: import_failed)"])
        # Another built file of the module that is knocked out (the same module of another interpreter) is none.
        twice = {"k": {"by": "name", "items": [*found["k"]["items"], {"path": "pkg/_a.other.so", "module": "pkg._a"}], "left": []}}
        self.assertEqual(knockout.judged(twice, {"pkg._a": ok}, "/export")[0]["k"],
                         {"modules": ["pkg._a"], "paths": ["pkg/_a.so"], "unreplaced": [], "others": []})

    def test_what_the_designer_of_a_file_that_passed_there_is_told(self):
        # The note said that no test function of the file calls into the built module. The run cannot show
        # that: a file that does call it passes there too where its tests expect an error that the knockout's
        # is one of, or where the call is made in a process that is not reached (the capture above pins such
        # a check as survived). The note says what the run showed and the ways it can be, which are the ones
        # the paragraph of the designer's instructions names; what to do is the sentence that the note on a
        # withheld built product ends with, from one entry.
        note = leaf_test_design.TOLD.EXTENSION_NOTE % "toy._c"
        self.assertEqual(note, (
            "With the functions, the methods and the constructors of this leaf's built extension module replaced by "
            "ones that raise NotImplementedError (toy._c), the file passed. That is what a file shows that calls "
            "nothing of the built module inside its test functions, and also one whose tests catch that error "
            "(a test that expects a RuntimeError or any Exception of the call catches it too), and one "
            "that calls the built code only in a process that is not reached (it reads no PYTHONPATH or runs no "
            "startup file, as under python -I, -E or -S, or it is started without the PYTHONPATH of the test's own "
            "process): the run does not tell these apart. Call the built code through the project's public "
            "interface inside the test functions and assert what it computes. Make that call in the process of the "
            "test itself, and let a test assert a value the call returns, not only an error it raises."))
        shared = leaf_test_design.prompts.text("test_designer.feedback.knockout.call_built")
        self.assertEqual(shared, "Call the built code through the project's public interface inside the test "
                                 "functions and assert what it computes.")
        self.assertTrue((leaf_test_design.TOLD.WITHHELD_NOTE % "x").endswith("what was built from this leaf. " + shared))
        told = leaf_test_design.prompts.text("shared.knockout.extension")
        # (A test that skips on the error loses its case, which is read as a failure of importing: the
        # paragraph names it as refused, and it is, with another code and without this note.)
        self.assertIn("catch that error or skip on it", told)
        self.assertNotIn("skip", note)
        for way in ("calls nothing of the built module inside its test functions", "catch that error",
                    "a test that expects a RuntimeError or any Exception of the call catches it too",
                    "python -I, -E or -S", "without the PYTHONPATH of the test's own process"):
            self.assertIn(way, note)
            self.assertIn(way, told)
        # What the knockout raises is what a knocked-out Python function raises, and is a RuntimeError.
        self.assertTrue(issubclass(NotImplementedError, RuntimeError))

    def test_the_policy_takes_the_switch_as_true_or_false_and_keeps_it_out_where_none_is_given(self):
        self.assertNotIn("extension_knockout", validity.validate_policy({}))
        self.assertEqual([validity.validate_policy({"extension_knockout": value})["extension_knockout"]
                          for value in (True, False)], [True, False])
        with self.assertRaisesRegex(ValueError, "extension_knockout must be true or false"):
            validity.validate_policy({"extension_knockout": "off"})

    def test_the_startup_file_stands_before_the_path_the_check_would_have_had(self):
        from nanolize import extension_knockout as knockout
        with patch.dict(os.environ, {"PYTHONPATH": "/inherited/src"}):
            self.assertEqual(knockout.hooked({"argv": ["python"]}, "/hook")["env"]["PYTHONPATH"],
                             "/hook" + os.pathsep + "/inherited/src")
            own = knockout.hooked({"argv": ["python"], "env": {"PYTHONPATH": "lib", "KEPT": "1"}, "_writable": ["/r"]}, "/hook")
            self.assertEqual((own["env"], own["_writable"]),
                             ({"PYTHONPATH": "/hook" + os.pathsep + "lib", "KEPT": "1"}, ["/r", "/hook"]))
        with patch.dict(os.environ):
            os.environ.pop("PYTHONPATH", None)
            self.assertEqual(knockout.hooked({"argv": ["python"]}, "/hook")["env"]["PYTHONPATH"], "/hook")

    def test_what_the_startup_file_does_in_a_process(self):
        from nanolize import extension_knockout as knockout
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "toy").mkdir()
        (root / "toy/_c.c").write_text(SOURCE)
        (root / "toy/__init__.py").write_text("")
        # A module of the project that calls the extension while it is imported, and a startup file of the
        # environment's own on the path behind the verifier's.
        (root / "table.py").write_text("from toy import _c\nTOTAL = _c.add(2, 3) + len(_c.Heap.make(4)) - _c.Heap(4).scaled(1)\n"
                                       "\n\nclass Derived(_c.Heap):\n    pass\n\n\n"
                                       "MADE = type(Derived.make(4)).__name__\nTWOFOLD = _c.ONE.twofold\n"
                                       "\n\ndef again():\n    return _c.add(1, 1)\n")
        (root / "own").mkdir()
        (root / "own/sitecustomize.py").write_text("import os\nos.environ['OWN_STARTUP_RAN'] = 'yes'\n")
        product = built(root, flags=["-DWITH_CLASS", "-DWITH_HEAP", "-DWITH_SUB"])

        def run(guarded, text, *flags, own="own"):
            startup = knockout.write(root / ("startup-%d" % len(list(root.glob("startup-*")))), root, [product], guarded)
            self.addCleanup(knockout.remove, startup)
            environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(startup), str(root / own), str(root)])}
            return subprocess.run([sys.executable, *flags, "-c", text], cwd=root, env=environment,
                                  capture_output=True, text=True)
        called = run(True, "from toy import _c\n_c.add(2, 3)\n")
        self.assertIn("NotImplementedError: " + validity.KNOCKED, called.stderr)
        self.assertNotEqual(called.returncode, 0)
        # A name the module bound at its import is the replaced function too, and so is one with an underscore,
        # a function of a submodule the extension makes, and of a class that takes other members what makes
        # an object of it (its __init__, its class method) and what an object of it hands out (its method, its
        # length, an attribute it computes, here of the object the module made itself).
        for text in ("from toy._c import _hidden_mul\n_hidden_mul(2, 3)\n", "from toy import _c\n_c.sub.twice(4)\n",
                     "from toy import _c\n_c.Heap(5)\n", "from toy import _c\n_c.Heap.make(5)\n",
                     "from toy import _c\n_c.ONE.scaled(3)\n", "from toy import _c\nlen(_c.ONE)\n",
                     "from toy import _c\n_c.ONE.twofold\n"):
            self.assertIn("NotImplementedError: " + validity.KNOCKED, run(True, text).stderr, text)
        # Guarded: what a module runs of the extension while it is imported runs as written (a function, a
        # class method, the making of an object, a method, a length, an attribute the class computes), and
        # raises after. As written also for a class that derives from the module's: its class method makes
        # an object of the class it is called on, not of the one that defines it.
        guarded = run(True, "import os, table\nprint(table.TOTAL, table.MADE, table.TWOFOLD, os.environ.get('OWN_STARTUP_RAN'))\n"
                            "table.again()\n")
        self.assertEqual(guarded.stdout.strip(), "5 Derived 2 yes")
        self.assertIn(validity.KNOCKED, guarded.stderr)
        # The plain way: the import itself breaks there.
        plain = run(False, "import table\n")
        self.assertIn(validity.KNOCKED, plain.stderr)
        self.assertNotIn("again", plain.stderr)
        # A class that takes no other members is left as it is, and a process that reads no PYTHONPATH is not reached.
        self.assertEqual(run(True, "from toy import _c\nprint(_c.Box(5).scaled(3))\n").stdout.strip(), "15")
        isolated = run(True, "import sys\nsys.path.insert(0, '.')\nfrom toy import _c\nprint(_c.add(2, 3))\n", "-I")
        self.assertEqual((isolated.stdout.strip(), isolated.returncode), ("5", 0))
        # A startup file of the environment's own that fails says so in the interpreter's two lines, and the
        # extension's functions raise all the same.
        (root / "bad").mkdir()
        (root / "bad/sitecustomize.py").write_text("raise RuntimeError('the environment is broken')\n")
        failed = run(True, "from toy import _c\n_c.add(2, 3)\n", own="bad")
        self.assertIn("Error in sitecustomize; set PYTHONVERBOSE for traceback:\nRuntimeError: the environment is broken\n", failed.stderr)
        self.assertIn("NotImplementedError: " + validity.KNOCKED, failed.stderr)
        # The probe reads the module as the startup file does, at the moment it is loaded: how many functions
        # a knocked run replaces (the two of the module, the one of its submodule, five members of the class
        # that takes them: never its allocator), and what it leaves: the class that takes none, and the object
        # the module made (what else of its class can be entered through it, nothing here says).
        def asked(name="toy._c"):
            shown = subprocess.run([sys.executable, "-B", "-c", knockout._PROBE, name], cwd=root, capture_output=True,
                                   text=True, env={**os.environ, "PYTHONPATH": str(root)})
            return json.loads(next(line for line in shown.stdout.splitlines() if line.startswith(knockout.MARK))[len(knockout.MARK):])
        self.assertEqual(asked(), {"status": "ok", "file": os.path.normcase(os.path.realpath(root / product)),
                                   "functions": 8, "left": ["toy._c:Box (class)", "toy._c:ONE (object)"]})
        self.assertEqual((asked("toy.absent")["status"], asked("table")["status"]), ("import_failed", "not_an_extension_module"))
        # A class that names the package as its home, which the package hands on once the module is loaded: it
        # is the extension's, and is named whatever the package holds later.
        built(root, flags=["-DWITH_CLASS", "-DPUBLIC_LABEL"])
        (root / "toy/__init__.py").write_text("from ._c import Box, add\n")
        self.assertEqual((asked()["functions"], asked()["left"]), (2, ["toy._c:Box (class)"]))
        # The directory is for reading alone where the file system keeps modes, and is taken away whole.
        startup = knockout.write(root / "startup-last", root, [product], True)
        self.assertIn((os.stat(startup).st_mode & 0o777, os.stat(startup / knockout.HOOK).st_mode & 0o777),
                      ((0o500, 0o400), (0o777, 0o777)))
        knockout.remove(startup)
        self.assertFalse(startup.exists())

    def test_what_of_a_module_is_replaced_and_what_is_named(self):
        # Whatever of a module's own code can still be entered after a knocked run is either replaced or
        # named, so that a check that passes there is not said to call nothing of it; and what another module
        # made is neither. Read by the one text the probe and the startup file share, here on a module object
        # made by hand: Python functions and classes stand for built ones, which the reading takes alike.
        import functools
        import types
        import typing
        from nanolize import extension_knockout as knockout
        reading = {}
        exec(knockout._PARTS, reading)
        package, elsewhere, module = types.ModuleType("pkg"), types.ModuleType("elsewhere"), types.ModuleType("pkg._c")
        inner = types.ModuleType("pkg._c.inner")  # a module without a file that the extension makes itself
        for made in (package, elsewhere, inner):
            sys.modules[made.__name__] = made
            self.addCleanup(sys.modules.pop, made.__name__, None)
        # A package that makes its names when it is asked for them (a lazy package): asked for the labelled
        # function it would hand the extension's own function back, which would then read as brought from there.
        package.__getattr__ = lambda name: vars(module)[name]

        def function(name, home):
            def made(value):
                return "real " + name
            made.__name__, made.__module__ = name, home
            return made

        class Record:
            @property
            def size(self):
                return "real size"

            class Inside:  # a class a class holds, as bindings hold an enumeration of a class
                def go(self):
                    return "real go"
        Record.__module__ = Record.Inside.__module__ = "pkg._c"
        add, helper = function("add", "pkg._c"), function("helper", "elsewhere")
        elsewhere.helper = helper
        # Between the extension and a module it made, nothing is brought "from another module": a name of the
        # one for a function of the other is replaced on both sides, whichever is read first.
        inner.twice, inner.add_too = function("twice", "pkg._c.inner"), add
        for name, value in {
                "add": add, "again": inner.twice, "inner": inner,
                # A function that names the package as its home, as built functions often do: the package does
                # not hold it at the moment its extension is loaded, so it is the extension's. Before, it was
                # passed over without a word.
                "labelled": function("labelled", "pkg"),
                # What another module made and holds under its name: a function, a special form, a class.
                "helper": helper, "Optional": typing.Optional, "OrderedDict": __import__("collections").OrderedDict,
                # A callable object nothing says is another module's stays named.
                "partial_of_other": functools.partial(helper, 1),
                # Tables: the functions they hold are the originals. One of constants and one of types that are
                # nobody's code are not named.
                "DISPATCH": {"add": add}, "HANDLERS": [(add,)], "SIZES": {"small": 1, "names": ("a", "b")},
                "TYPES": {"whole": int, "wrong": ValueError, "ordered": __import__("collections").OrderedDict},
                "Record": Record}.items():
            setattr(module, name, value)
        replaced, left = reading["_nanolize_replace"](module, lambda original: lambda *arguments, **named: "knocked")
        self.assertEqual((replaced, left), (7, ["pkg._c:DISPATCH (table)", "pkg._c:HANDLERS (table)",
                                                "pkg._c:partial_of_other (object)"]))
        self.assertEqual((module.add(1), module.labelled(1), module.Record().size, module.Record.Inside().go(),
                          module.again(1), inner.twice(1), inner.add_too(1), module.helper(1)),
                         ("knocked",) * 7 + ("real helper",))
        self.assertEqual((module.DISPATCH["add"](1), module.HANDLERS[0][0](1)), ("real add", "real add"))
        # A table longer than is looked at is not known to hold nothing, and is named.
        long = types.ModuleType("pkg._long")
        long.MANY, long.FEW = list(range(reading["_NANOLIZE_LOOKED"] + 1)), list(range(reading["_NANOLIZE_LOOKED"]))
        self.assertEqual(reading["_nanolize_replace"](long, lambda original: original), (0, ["pkg._long:MANY (table)"]))

    def test_a_replaced_function_keeps_nothing_of_what_it_was_handed(self):
        # What a failure's frames hold is what a runner can print of it (unittest --locals prints all of it,
        # pytest the arguments of the last frame), and each object is turned into its whole text for that.
        # No frame of the startup file holds what a call handed over, by position or by name: not where a
        # replaced function raises (a function, one of a submodule, the making of an object, a class method,
        # a method), and not where the original ran because a module was being imported and failed of its own.
        from nanolize import extension_knockout as knockout
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "toy").mkdir()
        (root / "toy/_c.c").write_text(SOURCE)
        (root / "toy/__init__.py").write_text("")
        (root / "handing.py").write_text("from __main__ import Handed\nfrom toy import _c\n"
                                         "_c.Heap.make(Handed(1), 'one more than the class takes')\n")
        (root / "handing_named.py").write_text("from __main__ import Handed\nfrom toy import _c\n"
                                               "_c.Heap.make(1, by_a_name_it_does_not_take=Handed(2))\n")
        product = built(root, flags=["-DWITH_HEAP", "-DWITH_SUB"])
        startup = knockout.write(root / "startup", root, [product], True)
        self.addCleanup(knockout.remove, startup)
        program = (
            "import importlib, traceback\nfrom toy import _c\n\n\nclass Handed(int):\n    shown = 0\n\n"
            "    def __repr__(self):\n        Handed.shown += 1\n        return 'handed'\n\n\n"
            "def failed(call):\n    try:\n        call()\n    except Exception as error:\n"
            "        text = ''.join(traceback.TracebackException.from_exception(error, capture_locals=True).format())\n"
            "        return type(error).__name__ + (' from the startup file' if 'sitecustomize.py' in text else '')\n"
            "    return 'no error'\n\n\n"
            "for call in (lambda: _c.add(Handed(2), 3), lambda: _c.add(2, b=Handed(3)), lambda: _c.sub.twice(Handed(4)),\n"
            "             lambda: _c.Heap(Handed(5)), lambda: _c.Heap.make(Handed(5)), lambda: _c.Heap.make(cls=Handed(5)),\n"
            "             lambda: _c.ONE.scaled(Handed(3)),\n"
            "             lambda: importlib.import_module('handing'), lambda: importlib.import_module('handing_named')):\n"
            "    print(failed(call), Handed.shown)\n")
        shown = subprocess.run([sys.executable, "-B", "-c", program], cwd=root, capture_output=True, text=True,
                               env={**os.environ, "PYTHONPATH": os.pathsep.join([str(startup), str(root)])})
        self.assertEqual(shown.stdout.splitlines(), ["NotImplementedError from the startup file 0"] * 7
                         + ["TypeError from the startup file 0"] * 2, shown.stderr)


if __name__ == "__main__":
    unittest.main()
