# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An author learns where its own code failed, from a closed vocabulary; never what a test wrote."""
import ftplib
import imaplib
import json
import poplib
import re
import shutil
import socket
import struct
import os
import subprocess
import sys
import tempfile
import time
import traceback
import unittest
import zlib
from unittest import mock
from pathlib import Path

from nanolize import failure_digest, verification
from nanolize.leaf_test_validity import parse_junit
from nanolize.repair_policy import _errors

CANDIDATE = '''self = <tests.layers.test_nms.TestNMS testMethod=test_keep>

    def test_keep(self):
>       keep = nms_rotated(boxes, scores, 0.5)

tests/layers/test_nms.py:42:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
pkg/layers/nms.py:103: in nms_rotated
    return torch.cat(parts)
E   RuntimeError: torch.cat(): expected a non-empty list of Tensors
'''
LIBRARY = '''tests/layers/test_nms.py:42: in test_keep
    keep = nms_rotated(boxes, scores, 0.5)
pkg/layers/nms.py:103: in nms_rotated
    return torch.cat(parts)
/opt/env/lib/python3.11/site-packages/torch/functional.py:77: in cat
    raise RuntimeError("expected a non-empty list of Tensors")
E   RuntimeError: expected a non-empty list of Tensors
'''
CALLBACK = '''tests/test_hooks.py:10: in test_hook
    run(callback)
pkg/engine.py:5: in run
    callback(state)
tests/test_hooks.py:3: in callback
    raise ValueError("fixture secret 4711")
E   ValueError: fixture secret 4711
'''
ASSERTION = '''    def test_area(self):
>       assert boxes.area().tolist() == [4.0, 9.0]
E       assert [4.0, 8.0] == [4.0, 9.0]

tests/structures/test_boxes.py:17: AssertionError
'''
IMPORT = '''tests/data/test_dataset.py:5: in <module>
    from pkg.evaluation import DatasetEvaluator
E   ImportError: cannot import name 'DatasetEvaluator' from 'pkg.evaluation' (/abs/repo/pkg/evaluation/__init__.py)
'''

# pytest's report of a test file it could not import: in the case report under the message
# "collection failure", in the output under "ERROR collecting", for a conftest on its own.
COLLECTION = """ImportError while importing test module '/abs/repo/tests/test_version.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/usr/lib/python3.13/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_version.py:3: in <module>
    from pkg.export import render
pkg/export/__init__.py:2: in <module>
    from .api import *
E   ModuleNotFoundError: No module named 'pkg.export.api'
"""
COLLECTION_OUTPUT = ("============================= test session starts ==============================\n"
                     "collected 0 items / 1 error\n\n"
                     "==================================== ERRORS ====================================\n"
                     "___________________ ERROR collecting tests/test_version.py ____________________\n" + COLLECTION
                     + "=========================== short test summary info ============================\n"
                     "ERROR tests/test_version.py\n"
                     "!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!\n"
                     "=============================== 1 error in 0.07s ===============================\n")
CONFTEST = """ImportError while loading conftest '/abs/repo/tests/conftest.py'.
tests/conftest.py:4: in <module>
    from pkg.version import _TrimmedRelease
E   ImportError: cannot import name '_TrimmedRelease' from 'pkg.version' (/abs/repo/pkg/version.py)
"""
# What pytest 9.2 writes into the case report of a test pytest-timeout 2.4 stopped (signal method).
TIMEOUT = """def test_hook():
>       run()

tests/test_hooks.py:5: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

callback = None

    def run(callback=None):
>       time.sleep(30)
E       Failed: Timeout (>2.0s) from pytest-timeout.

pkg/engine.py:5: Failed
"""
# Its report of a test in which the candidate raised its own exception class called Timeout.
NAMED_TIMEOUT = """def test_read():
>       errors.read()

tests/test_a.py:5: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

    def read():
>       raise Timeout("HTTPConnectionPool(host=10.0.0.1): Read timed out.")
E       pkg.errors.Timeout: HTTPConnectionPool(host=10.0.0.1): Read timed out.

pkg/errors.py:10: Timeout
"""
# Its reports of a test file it could not collect, as real runs printed them: a message of two lines; a
# message of many lines after the error it was raised from; a message that writes an E line and a second
# error line of its own; a candidate file that does not parse ({root} is the tree).
COLLECTED = {
    "two lines": """tests/test_a.py:1: in <module>
    from pkg import core
pkg/core.py:3: in <module>
    raise RuntimeError("line one\\nline two")
E   RuntimeError: line one
E   line two
""",
    "many lines": """ImportError while importing test module '/abs/repo/tests/test_a.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
pkg/core.py:2: in <module>
    from . import _native
E   ImportError: cannot import name '_native' from 'pkg' (/abs/repo/pkg/__init__.py)

The above exception was the direct cause of the following exception:
/usr/lib/python3.11/importlib/__init__.py:126: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
tests/test_a.py:1: in <module>
    from pkg import core
pkg/core.py:4: in <module>
    raise ImportError(\"\"\"\\n\\nIMPORTANT: PLEASE READ THIS FOR ADVICE ON HOW TO SOLVE THIS ISSUE!\\n\"\"\" % error) from error
E   ImportError: 
E   
E   IMPORTANT: PLEASE READ THIS FOR ADVICE ON HOW TO SOLVE THIS ISSUE!
E   
E   Importing the C-extensions failed.
E     * The Python version is: Python3.11
E   
E   Original error was: cannot import name '_native' from 'pkg' (/abs/repo/pkg/__init__.py)
""",
    "forged": """tests/test_a.py:1: in <module>
    from pkg import core
pkg/core.py:3: in <module>
    raise ValueError("first line\\nE   KeyError: forged\\nModuleNotFoundError: No module named 'tests.secret_name'")
E   ValueError: first line
E   E   KeyError: forged
E   ModuleNotFoundError: No module named 'tests.secret_name'
""",
    "syntax": """/usr/lib/python3.11/site-packages/_pytest/python.py:528: in importtestmodule
    mod = import_path(
<frozen importlib._bootstrap>:1204: in _gcd_import
    ???
/usr/lib/python3.11/site-packages/_pytest/assertion/rewrite.py:185: in exec_module
    exec(co, module.__dict__)
tests/test_a.py:1: in <module>
    from pkg import bad
E     File "{root}/pkg/bad.py", line 1
E       def broken(:
E                  ^
E   SyntaxError: invalid syntax
""",
}


# What pytest 9.2 writes into the case report of a test whose fixture raised before the test (setup) and
# after it (teardown), and of a test that asks for a fixture nobody defines: the message, then the text.
SETUP_MESSAGE = "failed on setup with \"FileNotFoundError: [Errno 2] No such file or directory: '/nonexistent/file.txt'\""
SETUP = """@pytest.fixture
    def data():
>       return io.load("/nonexistent/file.txt")
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_a.py:7:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

path = '/nonexistent/file.txt'

    def load(path):
>       return open(path).read()
               ^^^^^^^^^^
E       FileNotFoundError: [Errno 2] No such file or directory: '/nonexistent/file.txt'

pkg/io.py:2: FileNotFoundError
"""
TEARDOWN_MESSAGE = 'failed on teardown with "ValueError: boom\nsecond line"'
TEARDOWN = """@pytest.fixture
    def handle():
        yield 1
>       io.close(1)

tests/test_a.py:13:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

handle = 1

    def close(handle):
>       raise ValueError("boom\\nsecond line")
E       ValueError: boom
E       second line

pkg/io.py:10: ValueError
"""
NO_FIXTURE_MESSAGE = ("failed on setup with \"file /abs/repo/tests/test_a.py, line 33\n  def test_missing(no_such_fixture):\n"
                      "E       fixture 'no_such_fixture' not found\n[+4 more lines; full report in element text]")
NO_FIXTURE = """file /abs/repo/tests/test_a.py, line 33
  def test_missing(no_such_fixture):
E       fixture 'no_such_fixture' not found
>       available fixtures: cache, capfd, capsys, data, handle, monkeypatch, tmp_path
>       use 'pytest --fixtures [testpath]' for help on them.

/abs/repo/tests/test_a.py:33
"""
IO = ("def load(path):\n    return open(path).read()\n\n\nclass ConfigProblem(Exception):\n    pass\n\n\n"
      "def close(handle):\n    raise ValueError(\"boom\\nsecond line\")\n\n\ndef refuse():\n    raise ConfigProblem(\"no\")\n")


def junit(cases):
    body = "".join(
        f'<testcase classname="{classname}" name="{name}">'
        + (f'<failure message="{message}">{text}</failure>' if text else "") + "</testcase>"
        for classname, name, message, text in cases)
    return f'<testsuite name="pytest" tests="{len(cases)}">{body}</testsuite>'


def escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


class Entered:
    """Entered with ``async with`` alone. At the top of the module: Python 3.14 names a class in such a
    message by its whole dotted name, and that of a class of a test method is longer than a name is read."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *error):
        return False


class FailureDigestTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        # The candidate's files as the frames below describe them: each has the lines and defines the functions they name.
        sources = {"pkg/layers/nms.py": "import torch\n" + "\n" * 100 + "def nms_rotated(boxes, scores, threshold):\n    return torch.cat([])\n",
                   "pkg/engine.py": "def run(callback=None):\n    def helper():\n        pass\n    state = {}\n    return callback(state)\n\n\n"
                                    "def a():\n    def b():\n        raise KeyError(1)\n    return b()\n",
                   "pkg/export/__init__.py": "import os\nfrom .api import *\n"}
        for name, text in sources.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)

    def tearDown(self):
        self.directory.cleanup()

    def test_an_error_the_candidate_raised_names_its_own_frame_and_no_message(self):
        error = failure_digest.describe("RuntimeError: torch.cat(): expected a non-empty list of Tensors", CANDIDATE, self.root)
        self.assertEqual(error, {"type": "RuntimeError", "origin": "candidate", "where": "pkg/layers/nms.py:103 in nms_rotated"})

    def test_an_owner_can_ask_for_the_message_of_an_error_the_candidate_raised(self):
        error = failure_digest.describe("RuntimeError: torch.cat(): expected a non-empty list of Tensors", CANDIDATE, self.root,
                                        messages=True)
        self.assertEqual(error["message"], "torch.cat(): expected a non-empty list of Tensors")

    def test_an_error_raised_in_other_code_is_attributed_to_the_candidate_frame_that_called_it(self):
        error = failure_digest.describe("RuntimeError: expected a non-empty list of Tensors", LIBRARY, self.root, messages=True)
        self.assertEqual(error, {"type": "RuntimeError", "origin": "library", "where": "pkg/layers/nms.py:103 in nms_rotated"})

    def test_what_a_test_callback_raised_through_the_candidate_keeps_no_message(self):
        error = failure_digest.describe("ValueError: fixture secret 4711", CALLBACK, self.root, messages=True)
        self.assertEqual(error, {"type": "ValueError", "origin": "verifier", "where": "pkg/engine.py:5 in run"})

    def test_a_test_assertion_is_reported_by_type_only(self):
        self.assertEqual(failure_digest.describe("assert [4.0, 8.0] == [4.0, 9.0]", ASSERTION, self.root, messages=True),
                         {"type": "AssertionError", "origin": "verifier"})

    def test_an_import_error_keeps_what_was_missing_and_no_message(self):
        message = "ImportError: cannot import name 'DatasetEvaluator' from 'pkg.evaluation' (/abs/repo/pkg/evaluation/__init__.py)"
        self.assertEqual(failure_digest.describe(message, IMPORT, self.root, messages=True),
                         {"type": "ImportError", "origin": "verifier", "missing": "pkg.evaluation.DatasetEvaluator"})
        self.assertEqual(failure_digest.missing_import("ModuleNotFoundError: No module named 'pkg.layers'"), "pkg.layers")
        # Only a dotted name is one: nothing else a message holds can ride in this field.
        for text in ("No module named 'pkg layers'", "No module named '../../etc/passwd'", "No module named ''",
                     "No module named '" + "a" * 300 + "'", "cannot import name 'x y' from 'pkg'", "KeyError: 'pkg.layers'"):
            self.assertIsNone(failure_digest.missing_import(text), text)

    def test_a_missing_import_reaches_the_author_only_when_the_check_imports_it(self):
        imports = {"pkg.evaluation", "pkg.evaluation.DatasetEvaluator", "pkg.layers.nms"}
        named = {"type": "ImportError", "origin": "verifier", "missing": "pkg.evaluation.DatasetEvaluator"}
        package = {"type": "ModuleNotFoundError", "origin": "verifier", "missing": "pkg.layers"}  # a package above an import
        forged = {"type": "ModuleNotFoundError", "origin": "candidate", "missing": "c2VjcmV0X3Rlc3RfZGF0YQ"}  # the candidate's text
        current = {"status": "failed", "output_errors": [named, package, forged]}
        errors = _errors({}, current, imports)["errors"]
        self.assertEqual({item.get("missing") for item in errors}, {"pkg.evaluation.DatasetEvaluator", "pkg.layers", None})
        self.assertNotIn("c2VjcmV0", str(errors))
        self.assertNotIn("missing", str(_errors({}, current)["errors"]))  # without import evidence nothing is named

    def test_a_member_a_class_lacks_is_named_where_the_check_imports_the_class_and_the_original_binds_it(self):
        from nanolize.repair_policy import classify_verification_failures, owner_check_errors

        def raised(line):
            return failure_digest.describe("AttributeError: " + line, "", self.root)
        # Before: only "module 'x' has no attribute 'y'" was read. A frozen test that read a private member of
        # a class of the project (Specifier(...)._to_ranges(), a Tag's _hash) failed on a candidate without
        # it, and three repairs were told an AttributeError and no name.
        instance = raised("'Specifier' object has no attribute '_to_ranges'")
        of_type = raised("type object 'Tag' has no attribute '_hash'. Did you mean: '__hash__'?")
        self.assertEqual(instance, {"type": "AttributeError", "origin": "other", "missing_member": "Specifier._to_ranges"})
        self.assertEqual(of_type, {"type": "AttributeError", "origin": "other", "missing_member": "Tag._hash"})
        self.assertEqual(failure_digest.missing_member("'Specifier' object has no attribute 'contains'"), "Specifier.contains")
        # The class by its bare name and one attribute name: nothing else a message holds rides in the field,
        # and the module form stays the module form.
        for line in ("'pkg.Specifier' object has no attribute 'x'", "'Spec ifier' object has no attribute 'x'",
                     "'Specifier' object has no attribute 'a.b'", "'Specifier' object has no attribute 'a b'",
                     "'Specifier' object has no attribute ''", "'" + "S" * 300 + "' object has no attribute 'x'",
                     "type object 'a/b' has no attribute 'x'", "module 'pkg' has no attribute 'x'", "'Specifier' object is not callable"):
            self.assertIsNone(failure_digest.missing_member(line), line)
        self.assertNotIn("missing_member", raised("module 'pkg.specifiers' has no attribute '_x'"))
        self.assertNotIn("missing_member", failure_digest.describe("TypeError: 'Specifier' object has no attribute 'x'", "", self.root))

        # What the frozen scope evidence says: the names the check imports, and what the classes among them
        # bind in the original. The candidate writes the message, so a name is kept only for a class the
        # check itself imports and a member the original's class binds: it can choose among those.
        imports = {"packaging.specifiers", "packaging.specifiers.Specifier", "packaging.tags.Tag", "packaging.version.Version"}
        members = {"packaging.specifiers.Specifier": ["_to_ranges", "contains"], "packaging.tags.Tag": ["_hash", "interpreter"],
                   "elsewhere.Specifier": ["_secret"], "packaging.version.Version": ["_key"]}

        def told(*errors, imports=imports, members=members):
            return _errors({}, {"status": "failed", "output_errors": list(errors)}, imports, members=members)["errors"]
        base = {"type": "AttributeError", "origin": "other", "cases": 1}
        self.assertEqual(told(instance), [{**base, "missing": "packaging.specifiers.Specifier._to_ranges", "coupling": "private_structure"}])
        self.assertEqual(told(of_type), [{**base, "missing": "packaging.tags.Tag._hash", "coupling": "private_structure"}])
        # A public member is named too, and is no coupling to private structure.
        self.assertEqual(told(raised("'Specifier' object has no attribute 'contains'")),
                         [{**base, "missing": "packaging.specifiers.Specifier.contains"}])
        # Not named: a member the original's class does not bind, a class the check does not import (though a
        # class of that name binds the member elsewhere), a class of no project, and anything without evidence.
        for line in ("'Specifier' object has no attribute '_forged'", "'Specifier' object has no attribute '_secret'",
                     "'Tag' object has no attribute '_to_ranges'", "'c2VjcmV0' object has no attribute 'dGVzdA'"):
            self.assertEqual(told(raised(line)), [base], line)
        # Nor for a built-in type: what is told of it is the type, from a closed table, and never the name (shape).
        for line, kind in (("'dict' object has no attribute '_hash'", "dict"), ("'NoneType' object has no attribute '_key'", "NoneType")):
            self.assertEqual(told(raised(line)), [{**base, "operation": "attribute", "value": kind}], line)
        self.assertEqual(told(instance, members=None), [base])
        self.assertEqual(told(instance, members={}), [base])
        self.assertEqual(told(instance, imports=()), [base])
        self.assertEqual(told(instance, members={"packaging.specifiers.Specifier": "_to_ranges"}), [base])  # no list of names
        self.assertNotIn("missing_member", str(told(instance, of_type, raised("'Specifier' object has no attribute '_forged'"))))
        # The module form is marked the same way where the name the check imports is private.
        module = {"type": "AttributeError", "origin": "verifier", "missing": "packaging._structures.Infinity"}
        self.assertEqual(told(module, imports={"packaging._structures.Infinity"}),
                         [{**module, "coupling": "private_structure", "cases": 1}])
        self.assertEqual(told({**module, "missing": "packaging.tags.Tag"}), [{**module, "missing": "packaging.tags.Tag", "cases": 1}])
        # What is private is what the conversion calls private: not a __name__, an Enum's own _name_, a
        # translation function called _ or a namedtuple's method, but any other part with a leading underscore.
        for name, private in (("packaging.tags.__version__", False), ("packaging.tags.Color._value_", False),
                              ("packaging.i18n._", False), ("packaging.tags.Tag._replace", False),
                              ("packaging.tags._replace.helper", True), ("packaging._tags.Tag", True), ("packaging.tags._x", True)):
            self.assertEqual(told({**module, "missing": name}, imports={name}),
                             [{**module, "missing": name, **({"coupling": "private_structure"} if private else {}), "cases": 1}], name)

        # As a comparison's report carries it to the feedback of a repair and to the controller.
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [{"name": "c", "capabilities": ["core"]}]}}
        report = {"checks": [{"name": "c", "scope": "retained", "status": "regressed", "baseline": {"status": "passed", "exit_code": 0},
                              "current": {"status": "failed", "exit_code": 1, "output_errors": [instance]}}],
                  "scope_evidence": {"checks": [{"name": "c", "imports": [{"module": name} for name in sorted(imports)]}],
                                     "class_members": members}}
        failed = classify_verification_failures(plan, report, errors=True)["failed_checks"][0]
        self.assertEqual(failed["errors"], [{**base, "missing": "packaging.specifiers.Specifier._to_ranges", "coupling": "private_structure"}])
        del report["scope_evidence"]["class_members"]  # a baseline captured before this was recorded
        self.assertEqual(classify_verification_failures(plan, report, errors=True)["failed_checks"][0]["errors"], [base])
        # A check its owner wrote has no evidence of what the original binds: no member is named there.
        check = {"argv": ["python", "-c", "from packaging.specifiers import Specifier\nSpecifier('>1')._to_ranges()"]}
        self.assertEqual(owner_check_errors(check, {"status": "failed", "exit_code": 1, "output_errors": [instance]})["errors"], [base])

    def test_a_missing_name_that_the_external_contract_covers_is_no_coupling_to_private_structure(self):
        # A conversion and the freeze audit take a member of a private module that the contract lists for no
        # private structure, so a check that reads it is kept as a criterion. Before: the repair asked no
        # contract. It marked the error of such a check as coupling to private structure, of which a controller
        # reads that no contract states the name and an author that the check reads a private name all the same.
        from nanolize.repair_policy import classify_verification_failures
        read = "Public callable pkg.core.read(config)"

        def marked(interface, *names):
            """{name: its error's coupling} as a repair is told the errors of a failed check that say ``names``
            are missing, in a job whose manifest declares the external contract ``interface`` (None: none)."""
            node = {"id": "core", **({} if interface is None else {"surface": "external", "interface": interface})}
            plan = {"selection": {"kept": ["core"]}, "manifest": {"capabilities": [node], "checks": [{"name": "c", "capabilities": ["core"]}]},
                    "inventory": dict.fromkeys(("pkg/__init__.py", "pkg/_util.py", "pkg/_other.py", "pkg/core.py"), {})}
            errors = [{"type": "ImportError", "origin": "verifier", "missing": name} for name in names]
            report = {"checks": [{"name": "c", "scope": "retained", "status": "regressed", "baseline": {"status": "passed", "exit_code": 0},
                                  "current": {"status": "failed", "exit_code": 1, "output_errors": errors}}],
                      "scope_evidence": {"checks": [{"name": "c", "imports": [{"module": name} for name in names]}]}}
            told = classify_verification_failures(plan, report, errors=True)["failed_checks"][0]["errors"]
            return {error["missing"]: error.get("coupling") for error in told}
        names = ("pkg._util.clamp", "pkg._util._hidden", "pkg._other.thing", "pkg.core._cache", "pkg.core.read")
        private = "private_structure"
        # The contract lists the private module: a member of it is the contract's, and its error carries no mark.
        # What the contract does not cover keeps the mark: a member that is private itself, a member of a private
        # module that is not listed, a private name of a public module.
        self.assertEqual(marked([read, "Public name pkg._util"], *names), {
            "pkg._util.clamp": None, "pkg._util._hidden": private, "pkg._other.thing": private, "pkg.core._cache": private,
            "pkg.core.read": None})
        # A name that a conversion stated for a kept check is the contract's too.
        stated = "Public name pkg.core._cache (a kept check of the original reads or replaces it under this name)"
        self.assertEqual(marked([read, stated], "pkg.core._cache", "pkg.core._seen"), {"pkg.core._cache": None, "pkg.core._seen": private})
        # Listing one member of a private module lists no other: the plan's source shows that it is a module.
        self.assertEqual(marked([read, "Public callable pkg._util.clamp(value)"], "pkg._util.clamp", "pkg._util.other"),
                         {"pkg._util.clamp": None, "pkg._util.other": private})
        # A manifest that declares no contract states no name: a private part alone decides, as it did.
        self.assertEqual(marked(None, *names), {
            "pkg._util.clamp": private, "pkg._util._hidden": private, "pkg._other.thing": private, "pkg.core._cache": private,
            "pkg.core.read": None})

    def test_the_repair_asks_the_contract_of_every_form_of_a_missing_name_and_makes_its_prefixes_once(self):
        from nanolize import graph_contract
        from nanolize.repair_policy import classify_verification_failures
        read, private = "Public callable pkg.core.read(config)", "private_structure"
        source = ("pkg/__init__.py", "pkg/_util.py", "pkg/core.py", "pkg/_impl/__init__.py", "pkg/_impl/api.py", "pkg/_impl/_deep.py")

        def marked(interface, *errors, inventory=source, members=None):
            """{name: its error's coupling} as a repair is told ``errors`` (a name that is missing, or an error as
            the digest made it) of a failed check that imports every name they hold, under the contract ``interface``
            (None: the manifest declares none)."""
            errors = [{"type": "ImportError", "origin": "verifier", "missing": error} if isinstance(error, str) else error
                      for error in errors]
            imports = sorted({error["missing"] for error in errors if "missing" in error} | set(members or ()))
            plan = {"selection": {"kept": ["core"]}, "inventory": dict.fromkeys(inventory, {}),
                    "manifest": {"capabilities": [{"id": "core", **({} if interface is None else {
                        "surface": "external", "interface": [read, *interface]})}],
                                 "checks": [{"name": "c", "capabilities": ["core"]}]}}
            report = {"checks": [{"name": "c", "scope": "retained", "status": "regressed", "baseline": {"status": "passed", "exit_code": 0},
                                  "current": {"status": "failed", "exit_code": 1, "output_errors": errors}}],
                      "scope_evidence": {"checks": [{"name": "c", "imports": [{"module": name} for name in imports]}],
                                         **({"class_members": members} if members else {})}}
            told = classify_verification_failures(plan, report, errors=True)["failed_checks"][0]["errors"]
            return {error["missing"]: error.get("coupling") for error in told}
        module = ["Public name pkg._util"]
        # A member that an error says a class lacks, of a class in the listed private module: the name the repair
        # makes of it is asked like any other, so a public member carries no mark and a private one does.
        lacks = [{"type": "AttributeError", "origin": "other", "missing_member": "Clamp." + name} for name in ("limit", "_cache")]
        self.assertEqual(marked(module, *lacks, members={"pkg._util.Clamp": ["limit", "_cache"]}),
                         {"pkg._util.Clamp.limit": None, "pkg._util.Clamp._cache": private})
        # The listed module itself, and the same name where the contract does not list it.
        self.assertEqual((marked(module, "pkg._util"), marked([], "pkg._util")), ({"pkg._util": None}, {"pkg._util": private}))
        # A name with a dunder part is asked twice: as the error names it, and with every dunder part left out,
        # as a reading of a test asks it. It is marked only where both answers call it private and unstated.
        # So it carries no mark where, without its dunder parts, it is a name the contract covers: under a
        # contract that lists one member of the private module, the module's ``__version__`` (asked with the
        # part alone it was another member of the module, and marked), the listed member through ``__class__``,
        # a listed private attribute through ``__class__``, and the main module of a package of which a listed
        # name lies in the package. Where nothing of the module is listed, the name is private structure both
        # ways; and what the contract does not cover behind a dunder part keeps the mark, another member of
        # the module as a private one.
        clamp = ["Public callable pkg._util.clamp(value)"]
        self.assertEqual((marked(clamp, "pkg._util.__version__"), marked([], "pkg._util.__version__")),
                         ({"pkg._util.__version__": None}, {"pkg._util.__version__": private}))
        main = (*source, "pkg/__main__.py", "pkg/_impl/__main__.py")
        self.assertEqual(marked(clamp, "pkg._util.__class__.clamp"), {"pkg._util.__class__.clamp": None})
        self.assertEqual(marked(["Public name pkg.core.Reader._pool"], "pkg.core.Reader.__class__._pool"),
                         {"pkg.core.Reader.__class__._pool": None})
        self.assertEqual(marked(["Public callable pkg._impl.api.go()"], "pkg._impl.__main__", inventory=main),
                         {"pkg._impl.__main__": None})
        self.assertEqual(marked(clamp, "pkg._util.__dict__.other", "pkg._util.__dict__._hidden"),
                         {"pkg._util.__dict__.other": private, "pkg._util.__dict__._hidden": private})
        # And a name the contract states as it is written carries no mark, also where one of its parts is a
        # module's own dunder name. (Asked without that part alone, ``pkg.__main__._run`` was ``pkg._run``, which
        # nothing states: the error was marked, and its readers were told that no contract states the name.)
        for interface, name in ((["Public callable pkg.__main__._run()"], "pkg.__main__._run"),
                                (["Public name pkg._impl.__main__"], "pkg._impl.__main__.run"),
                                (["Public callable pkg._impl.__main__.run()"], "pkg._impl.__main__.run")):
            with self.subTest(interface[0]):
                self.assertEqual(marked(interface, name, inventory=main), {name: None})
        self.assertEqual(marked([], "pkg.__main__._run", "pkg._impl.__main__.run", inventory=main),
                         {"pkg.__main__._run": private, "pkg._impl.__main__.run": private})
        # The limit of asking both ways, stated as it is: a member of a module whose own name is a dunder part,
        # with a namesake that the contract states in the package above. ``pkg.__main__._run`` is private and
        # nothing states it (the contract states another object, ``pkg._run``), yet its error carries no mark,
        # because without the part the name is the stated one; a reading of a test finds nothing there either.
        # A true hint less, and no false sentence: the mark says that no contract states the name, and no mark
        # says nothing.
        self.assertEqual(marked(["Public name pkg._run"], "pkg.__main__._run", inventory=main), {"pkg.__main__._run": None})
        # Without a contract too: a namedtuple's own method is no private part at a name's end, and dunder parts
        # behind it do not make it one, however many; any other name behind it does.
        self.assertEqual(marked(None, "pkg.core.Point._replace.__doc__", "pkg.core.Point._replace.__wrapped__.__name__",
                                "pkg.core.Point._replace.helper"),
                         {"pkg.core.Point._replace.__doc__": None, "pkg.core.Point._replace.__wrapped__.__name__": None,
                          "pkg.core.Point._replace.helper": private})
        # A listed private package: its submodule's member is the contract's, what lies in a private submodule is not.
        self.assertEqual(marked(["Public name pkg._impl"], "pkg._impl.api.go", "pkg._impl._deep.x"),
                         {"pkg._impl.api.go": None, "pkg._impl._deep.x": private})
        # One member of a submodule listed: no other member of it.
        self.assertEqual(marked(["Public callable pkg._impl.api.go()"], "pkg._impl.api.go", "pkg._impl.api.stop"),
                         {"pkg._impl.api.go": None, "pkg._impl.api.stop": private})
        # A plan whose source holds no Python file names no module, so a private module is a private name like
        # any other: listed, it is stated with everything behind it, also a member that is private itself, and
        # one listed member states the module's other members. A module that nothing lists keeps the mark.
        self.assertEqual(marked(module, "pkg._util.clamp", "pkg._util._hidden", "pkg._other.thing", inventory=("README.md",)),
                         {"pkg._util.clamp": None, "pkg._util._hidden": None, "pkg._other.thing": private})
        self.assertEqual(marked(["Public callable pkg._util.clamp(value)"], "pkg._util.other", inventory=()), {"pkg._util.other": None})
        # What the contract's names lie in is made once for a comparison, however many names its errors hold.
        # Before: once for every missing name, which cost a repair seconds under a contract of thousands of names.
        with mock.patch.object(graph_contract, "_prefixes", wraps=graph_contract._prefixes) as made:
            marked(module, "pkg._util.clamp", "pkg._util._hidden", "pkg.core._cache", "pkg.core._seen", "pkg._impl._deep.x")
        self.assertEqual(made.call_count, 1)

    def test_an_attribute_error_the_candidate_s_own_code_raised_names_no_member_and_is_no_coupling(self):
        # Review: the member was named, and marked as the check's coupling to private structure, whoever
        # read the attribute. A candidate whose own method reads an attribute its own __init__ never set
        # has a bug: its repair was told that the check reads a private name of the original.
        own = ("tests/test_hooks.py:10: in test_hook\n    run(callback)\npkg/engine.py:10: in b\n    raise KeyError(1)\n"
               "E   AttributeError: 'Engine' object has no attribute '_scale'\n")
        raised = failure_digest.describe("AttributeError: 'Engine' object has no attribute '_scale'", own, self.root)
        self.assertEqual(raised, {"type": "AttributeError", "origin": "candidate", "where": "pkg/engine.py:10 in b"})
        # The same for other code that a frame of the candidate called.
        through = own + "/opt/env/lib/python3.11/site-packages/attr/_make.py:77: in get\n    return getattr(self, name)\n"
        self.assertEqual(failure_digest.describe("AttributeError: 'Engine' object has no attribute '_scale'", through, self.root),
                         {"type": "AttributeError", "origin": "library", "where": "pkg/engine.py:10 in b"})
        # Read by the check itself (the test's frame raised, also where it was called back through the
        # candidate): the member is the one the check reads.
        read = "pkg/engine.py:5: in run\n    callback(state)\ntests/test_hooks.py:3: in callback\n    state._scale\n"
        self.assertEqual(failure_digest.describe("AttributeError: 'Engine' object has no attribute '_scale'", read, self.root),
                         {"type": "AttributeError", "origin": "verifier", "missing_member": "Engine._scale", "where": "pkg/engine.py:5 in run"})
        # A module's name that the candidate's own code read is named as before, and is no coupling of the check either.
        imports, members = {"pkg.engine.Engine", "pkg._impl.table"}, {"pkg.engine.Engine": ["_scale"]}
        for origin in ("candidate", "library"):
            module = {"type": "AttributeError", "origin": origin, "missing": "pkg._impl.table", "where": "pkg/engine.py:10 in b"}
            forged = {"type": "AttributeError", "origin": origin, "missing_member": "Engine._scale", "where": "pkg/engine.py:10 in b"}
            told = _errors({}, {"status": "failed", "output_errors": [module, forged]}, imports, members=members)["errors"]
            self.assertEqual(told, [{**module, "cases": 1},
                                    {"type": "AttributeError", "origin": origin, "where": "pkg/engine.py:10 in b", "cases": 1}], origin)
        self.assertEqual(_errors({}, {"status": "failed", "output_errors": [{**module, "origin": "verifier"}]}, imports)["errors"],
                         [{**module, "origin": "verifier", "coupling": "private_structure", "cases": 1}])

    def test_the_baseline_records_what_the_classes_its_checks_import_bind_in_the_original(self):
        from nanolize.static_imports import class_members
        files = {"pkg/__init__.py": "from ._spec import Specifier\nfrom . import tags\n",
                 "pkg/_spec.py": "class Base:\n    def _to_ranges(self):\n        return []\n\n\n"
                                 "class Specifier(Base):\n    __slots__ = ('_spec',)\n\n    def __init__(self, spec):\n"
                                 "        self._spec = spec\n        self._prereleases = None\n\n    def contains(self, item):\n        return True\n",
                 "pkg/tags.py": "class Tag:\n    def __init__(self):\n        self._hash = 1\n\n\ndef parse(text):\n    return Tag()\n"}
        root = Path(self.directory.name) / "original"
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)

        def evidence(*names, status="inspected"):
            return {"checks": [{"name": "c", "status": status, "imports": [{"module": name} for name in names]}]}
        found = class_members(evidence("pkg", "pkg.Specifier", "pkg.tags", "pkg.tags.Tag", "pkg.tags.parse", "os.path", ".relative", None),
                              root, sorted(files))
        # A class is followed as a test spells it (through the package that passes it on) and has what its bases
        # of the project bind; a module, a function and a name outside the project are no class.
        self.assertEqual(found, {"pkg.Specifier": ["__init__", "__slots__", "_prereleases", "_spec", "_to_ranges", "contains"],
                                 "pkg.tags.Tag": ["__init__", "_hash"]})
        self.assertEqual(class_members(evidence("pkg.tags"), root, sorted(files)), {})
        self.assertEqual(class_members(evidence("pkg.tags.Tag", status="invalid"), root, sorted(files)), {})
        self.assertEqual(class_members({}, root, sorted(files)), {})
        self.assertEqual(class_members(evidence("pkg.tags.Tag"), root / "nowhere", sorted(files)), {})
        # Review: at the bounds the record was 20 MB beside the results. A class's members and the classes are
        # bounded so that it stays near 2 MB at most.
        from nanolize import static_imports
        self.assertLessEqual(static_imports.MAX_CLASSES * static_imports.MAX_MEMBERS, 100_000)
        (root / "pkg" / "wide.py").write_text("class Wide:\n" + "".join("    m%04d = 1\n" % index for index in range(300)))
        wide = class_members(evidence("pkg.wide.Wide"), root, [*sorted(files), "pkg/wide.py"])
        self.assertEqual((len(wide["pkg.wide.Wide"]), wide["pkg.wide.Wide"][-1]), (static_imports.MAX_MEMBERS, "m0199"))
        # A file that does not parse binds nothing here and stops nothing.
        (root / "pkg" / "tags.py").write_text("class Tag(:\n")
        self.assertEqual(sorted(class_members(evidence("pkg.Specifier", "pkg.tags.Tag"), root, sorted(files))), ["pkg.Specifier"])

    def test_a_requirement_pip_could_not_resolve_is_told_and_whose_it_is(self):
        import hashlib
        from nanolize.repair_policy import owner_check_errors
        # What pip prints when the build requirement of a project cannot be had where the check runs.
        output = ("  error: subprocess-exited-with-error\n  \n"
                  "  x pip subprocess to install build dependencies did not run successfully.\n  | exit code: 1\n"
                  "  +-> [2 lines of output]\n"
                  "      ERROR: Could not find a version that satisfies the requirement flit_core<4,>=3.12 (from versions: 3.9.0)\n"
                  "      ERROR: No matching distribution found for flit_core<4,>=3.12\n      [end of output]\n")
        check = {"name": "install", "argv": ["{python}", "-m", "pip", "install", "{repo}"]}

        def failed(**more):
            return {"status": "failed", "exit_code": 1, "stdout": "", "stderr": output, **more}
        # Before: no traceback, so nothing was read: the controller and the repair got the exit code, and a
        # round of rewriting went into the packaging of a candidate that installs anywhere else.
        base = {"type": "DependencyUnresolved", "origin": "other", "versions": 1}
        self.assertEqual(failure_digest.from_output(output), [base])
        self.assertEqual(owner_check_errors(check, failed())["errors"], [{**base, "cases": 1}])
        # The requirement is told as the tree's own pyproject.toml declares it, never as the output spells
        # it: the candidate's build writes that output.
        text = ('[build-system]\nrequires = ["flit_core >=3.12,<4"]\nbuild-backend = "flit_core.buildapi"\n\n'
                '[project]\nname = "pkg"\nversion = "1"\ndependencies = ["attrs>=20; python_version > \'3\'"]\n\n'
                '[project.optional-dependencies]\ntest = ["Pytest.Cov"]\n')
        (self.root / "pyproject.toml").write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        tracked = {"pyproject.toml": digest}
        found = failure_digest.from_output(output, self.root, tracked=tracked)

        def visible(errors):  # without what an error holds for the comparison with the original's alone
            return [{key: value for key, value in error.items() if key not in failure_digest.COMPARED} for error in errors]
        self.assertEqual(visible(found), [{**base, "requirement": "flit_core >=3.12,<4", "declared": "build-system"}])
        self.assertEqual([sorted(set(error) & set(failure_digest.COMPARED)) for error in found], [sorted(failure_digest.COMPARED)])
        for line, told in (("attrs>=99 (from pkg) (from versions: 20.1.0, 21.2.0, 23.1.0)", ("attrs>=20; python_version > '3'", "project", 3)),
                           ("pytest_cov (from versions: none)", ("Pytest.Cov", "project", 0)),
                           ("FLIT-CORE", ("flit_core >=3.12,<4", "build-system", None))):
            shown = failure_digest.from_output("ERROR: Could not find a version that satisfies the requirement " + line + "\n",
                                               self.root, tracked=tracked)[0]
            self.assertEqual((shown.get("requirement"), shown.get("declared"), shown.get("versions")), told, line)
        # A requirement the tree does not declare (a dependency's own, or text the build printed) is not named.
        for line in ("tomli>=2", "c2VjcmV0X3Rlc3RfZGF0YQ", "flit_core_extra", "../../etc/passwd", ""):
            shown = failure_digest.from_output("ERROR: No matching distribution found for " + line + "\n", self.root, tracked=tracked)
            self.assertEqual(shown, [{"type": "DependencyUnresolved", "origin": "other"}], line)
        # Review: pip lists every version it found, and for most packages that line is longer than the 400
        # characters that were read of it, so the count was lost (and without pip's second line the error).
        many = ", ".join("%d.%d" % (major, minor) for major in range(15) for minor in range(10))
        long = "ERROR: Could not find a version that satisfies the requirement flit_core<4,>=3.12 (from versions: " + many + ")\n"
        self.assertGreater(len(long), 400)
        self.assertEqual(visible(failure_digest.from_output(long, self.root, tracked=tracked)),
                         [{"type": "DependencyUnresolved", "origin": "other", "requirement": "flit_core >=3.12,<4",
                           "declared": "build-system", "versions": 99}])  # 150 of them: no more than MAX_VERSIONS are counted
        self.assertEqual(failure_digest.from_output(long.replace(many, "1.0, 2.0, 3.0") + long, self.root, tracked=tracked)[0]["versions"], 3)
        self.assertNotIn("14.9", json.dumps(failure_digest.from_output(long, self.root, tracked=tracked)))  # the list is not kept
        # Requirements that conflict name none either; a line elsewhere in a sentence is no line of pip's.
        self.assertEqual(failure_digest.from_output("ERROR: ResolutionImpossible: for help visit https://pip.pypa.io/\n", self.root),
                         [{"type": "DependencyUnresolved", "origin": "other"}])
        self.assertEqual(failure_digest.from_output("note ERROR: No matching distribution found for flit_core\n", self.root), [])
        # The file is read only as the candidate's commit held it: one the check wrote meanwhile declares nothing.
        self.assertEqual(failure_digest.from_output(output, self.root, tracked={"pyproject.toml": "0" * 64}), [base])
        self.assertEqual(failure_digest.from_output(output, self.root, tracked={}), [base])
        self.assertEqual(failure_digest.from_output(output, self.root, started=0, tracked=tracked), [base])
        (self.root / "pyproject.toml").write_text("[build-system\n")
        self.assertEqual(failure_digest.from_output(output, self.root), [base])

        # Whose requirement it is, by the requirement itself: the baseline records what the original's
        # pyproject.toml declares. Review: the files were compared, and in a rewrite job a candidate's file is
        # never the original's (its author writes it, and integration moves the runner's tables to its end),
        # so the original's own requirement was called the candidate's and the repair was sent to its packaging.
        named = {**base, "requirement": "flit_core >=3.12,<4", "declared": "build-system", "cases": 1}
        result = failed(output_errors=found)

        def recorded(*requirements, table="build-system"):
            original = Path(tempfile.mkdtemp(dir=self.directory.name))
            (original / "pyproject.toml").write_text(
                '[build-system]\nrequires = %s\n\n[project]\nname = "pkg"\nversion = "1"\n' % json.dumps(list(requirements))
                if table == "build-system" else
                '[build-system]\nrequires = []\n\n[project]\nname = "pkg"\nversion = "1"\ndependencies = %s\n' % json.dumps(list(requirements)))
            return failure_digest.declared_requirements(original)
        # The original declares the same, in other spacing or with its clauses the other way round: where
        # the check ran no distribution of it can be had, which is nothing the candidate did.
        for same in ("flit_core >=3.12,<4", "flit_core>=3.12,<4", "Flit.Core<4, >=3.12", "flit-core (>=3.12,<4)"):
            self.assertEqual(owner_check_errors(check, result, recorded(same))["errors"], [{**named, "origin": "environment"}], same)
        self.assertEqual(owner_check_errors(check, result, recorded("flit_core>=3.9", "flit_core<4,>=3.12"))["errors"],
                         [{**named, "origin": "environment"}])
        # The original's build requires releases that are certainly others, or nothing of that name: the
        # candidate's own requirement.
        for other in (recorded("flit_core>=3.9"), recorded("flit_core>=3.13,<4", "flit_core"), recorded("attrs>=20"), recorded()):
            self.assertEqual(owner_check_errors(check, result, other)["errors"], [{**named, "origin": "candidate"}], other)
        # Nothing was recorded (a baseline from before, a check outside a job): no verdict.
        self.assertEqual(owner_check_errors(check, result)["errors"], [named])
        self.assertEqual(owner_check_errors(check, result, None)["errors"], [named])
        for odd in ({"flit-core": ["flit_core>=3.12,<4"]}, {"build-system": ["flit_core>=3.12,<4"]}, {"build-system": {"flit-core": ["x"]}},
                    {"build-system": {"flit-core": "x"}}, [], "x", 5):  # a record of another form, an earlier one among them
            self.assertEqual(owner_check_errors(check, result, odd)["errors"], [named], odd)
        # The record is asked for only by an error that names a requirement.
        asked = []
        self.assertEqual(owner_check_errors(check, result, lambda: asked.append(1) or recorded("flit_core<4,>=3.12"))["errors"],
                         [{**named, "origin": "environment"}])
        unnamed = owner_check_errors(check, failed(output_errors=[{"type": "KeyError", "origin": "candidate"}, base]),
                                     lambda: asked.append(2))["errors"]
        self.assertEqual((sorted(error["type"] for error in unnamed), asked), (["DependencyUnresolved", "KeyError"], [1]))
        # A behavior check that ran pip says the same, from the scope evidence of its comparison.
        self.assertEqual(_errors({}, {"status": "failed", "output_errors": found})["errors"], [named])
        self.assertEqual(_errors({}, {"status": "failed", "output_errors": found}, requirements=recorded("flit_core>=3.12,<4"))["errors"],
                         [{**named, "origin": "environment"}])

    def _whose(self, original, candidate, printed=None, table="project"):
        """The origin and the requirement told of the candidate's requirement pip could not resolve, for an
        original tree of ``original`` ({file: text}, or one requirement) and a candidate that declares
        ``candidate`` (one or more requirements, in ``table``)."""
        from nanolize.repair_policy import owner_check_errors
        trees = Path(tempfile.mkdtemp(dir=self.directory.name))

        def pyproject(requirements, table):
            return ('[build-system]\nrequires = %s\n\n[project]\nname = "pkg"\nversion = "1"\ndependencies = %s\n'
                    % (json.dumps(requirements if table == "build-system" else []), json.dumps(requirements if table == "project" else [])))
        candidate = [candidate] if isinstance(candidate, str) else list(candidate)
        for name, files in (("original", original if isinstance(original, dict) else {"pyproject.toml": pyproject([original], table)}),
                            ("candidate", {"pyproject.toml": pyproject(candidate, table)})):
            for file, text in files.items():
                (trees / name).mkdir(exist_ok=True)
                (trees / name / file).write_text(text)
        printed = printed or candidate[-1]
        found = failure_digest.from_output("ERROR: No matching distribution found for %s\n" % printed, trees / "candidate")
        errors = owner_check_errors({"argv": ["{python}", "-m", "pip", "install", "{repo}"]}, {"status": "failed", "output_errors": found},
                                    failure_digest.declared_requirements(trees / "original"))["errors"]
        self.assertFalse(set(errors[0]) & set(failure_digest.COMPARED), errors)  # no author sees what is kept for the comparison
        return errors[0]["origin"], errors[0].get("requirement")

    def test_only_an_original_whose_table_is_known_makes_a_requirement_the_candidates(self):
        # Second review: an empty record was read as "the original declares none", so the original's own
        # requirement was called the candidate's whenever the original states it where the record does not read.
        candidate = "numpy>=1.20"
        setup = "from setuptools import setup\nsetup(name='pkg', version='1', install_requires=['numpy>=1.20'])\n"
        for label, files in {
                "setup.py alone": {"setup.py": setup},
                "setup.cfg alone": {"setup.cfg": "[options]\ninstall_requires =\n    numpy>=1.20\n"},
                "dynamic dependencies": {"pyproject.toml": '[build-system]\nrequires = ["setuptools>=61"]\n\n[project]\nname = "pkg"\n'
                                                           'dynamic = ["version", "dependencies"]\n', "requirements.txt": "numpy>=1.20\n"},
                "dynamic optional dependencies": {"pyproject.toml": '[project]\nname = "pkg"\nversion = "1"\ndependencies = []\n'
                                                                    'dynamic = ["optional-dependencies"]\n'},
                "a tool's own table": {"pyproject.toml": '[tool.poetry.dependencies]\nnumpy = ">=1.20"\n\n[build-system]\nrequires = ["poetry-core"]\n'},
                "a file that is no TOML": {"pyproject.toml": "[build-system\n"},
                "a requirement without a name": {"pyproject.toml": '[project]\nname = "pkg"\nversion = "1"\ndependencies = ["@ https://example.org/x.whl"]\n'},
                "more under one name than are recorded": {"pyproject.toml": '[project]\nname = "pkg"\nversion = "1"\ndependencies = %s\n' % json.dumps(
                    ["numpy>=%d; python_version == '3.%d'" % (minor, minor) for minor in range(failure_digest.MAX_SAME_NAME + 1)])},
                "more names than are recorded": {"pyproject.toml": '[project]\nname = "pkg"\nversion = "1"\ndependencies = %s\n' % json.dumps(
                    ["pkg%03d>=1" % index for index in range(failure_digest.MAX_DECLARED + 1)])}}.items():
            self.assertEqual(self._whose(files, candidate), ("other", candidate), label)
        # A build requirement of an original that names none: pip's default, which no table states.
        project = '[project]\nname = "pkg"\nversion = "1"\ndependencies = ["numpy>=1.20"]\n'
        self.assertEqual(self._whose({"pyproject.toml": project}, "setuptools>=61", table="build-system"), ("other", "setuptools>=61"))
        self.assertEqual(failure_digest.declared_requirements(Path(self.directory.name)), {})
        # Where the table is known, a name it does not hold is one the original does not require there, also
        # where it requires it elsewhere: the candidate's build needs what the original's only uses.
        self.assertEqual(self._whose({"pyproject.toml": project}, "attrs>=20"), ("candidate", "attrs>=20"))
        both = '[build-system]\nrequires = ["setuptools"]\n\n' + project
        self.assertEqual(self._whose({"pyproject.toml": both}, "numpy>=1.20", table="build-system"), ("candidate", "numpy>=1.20"))
        self.assertEqual(self._whose({"pyproject.toml": both}, "numpy>=1.20"), ("environment", "numpy>=1.20"))

    def test_two_requirements_are_compared_as_requirements_and_whole(self):
        # Second review: the same requirement in other words (pip writes a marker with double quotes and the
        # extras in order) read as the candidate's own.
        for original, candidate in (("tomli>=1.1.0; python_version < '3.11'", 'tomli>=1.1.0; python_version < "3.11"'),
                                    ("tomli>=1.1.0; python_version < '3.11'", "tomli>=1.1.0; python_version<'3.11'"),
                                    ("tomli>=1.1.0 ; python_version < '3.11'", "tomli >= 1.1.0; python_version < '3.11'"),
                                    ("requests[security,socks]>=2", "requests[socks, Security]>=2"), ("numpy>=1.20,<2", "numpy (>=1.20,<2)"),
                                    ("numpy>=1.20,<2", "numpy<2,>=1.20"), ("Typing_Extensions>=4", "typing-extensions>=4"),
                                    ("pkg @ https://example.org/pkg-1.whl ; python_version > '3'", 'pkg@https://example.org/pkg-1.whl ; python_version>"3"')):
            self.assertEqual(self._whose(original, candidate)[0], "environment", (original, candidate))
        # Written otherwise, the two may still mean the same: nothing certain is said.
        for original, candidate in (("numpy>=1.20", "numpy>=1.20.0"), ("numpy~=1.20", "numpy>=1.20,==1.*"), ("numpy", "numpy>=0"),
                                    ("numpy>=1.20; python_version < '3.11'", "numpy>=1.20; python_version <= '3.10'"),
                                    ("requests[security]>=2", "requests>=2"), ("numpy>=1.20,!=1.21", "numpy>=1.20"), ("numpy>=1.0rc1", "numpy>=1.0")):
            self.assertEqual(self._whose(original, candidate)[0], "other", (original, candidate))
        # Releases that are certainly others, whatever else differs: another version of it.
        for original, candidate in (("numpy>=1.20", "numpy>=1.21"), ("numpy>=1.20,<2", "numpy>=1.20"), ("numpy~=1.20", "numpy~=1.20.0"),
                                    ("numpy==1.4.*", "numpy==1.4"), ("numpy>=1.20", "numpy"), ("numpy>=1.20; python_version < '3'", "numpy>=2")):
            self.assertEqual(self._whose(original, candidate)[0], "candidate", (original, candidate))
        # Review: the requirements were compared as they are shown, masked and cut, so two URLs and two long
        # requirements that start alike were the same one.
        long = "pkg>=1; " + "python_version > '3' and " * 6 + "sys_platform == '%s'"
        for original, candidate in (("torch @ https://download.example.org/whl/cpu/torch-2.1.0.whl", "torch @ https://other.example.net/torch-9.9.9.whl"),
                                    ("pkg @ file:///opt/wheels/pkg-1.whl", "pkg @ file:///home/someone/pkg-2.whl"), (long % "linux", long % "win32")):
            origin, told = self._whose(original, candidate)
            self.assertEqual(origin, "other", (original, candidate))
            self.assertEqual(told, failure_digest.sanitize(candidate, failure_digest.MAX_REQUIREMENT))  # shown as before
        self.assertEqual(self._whose(long % "linux", long % "linux")[0], "environment")
        # A clause whose numbers are no version's has no range that is plain to say. The candidate's author
        # writes the file: a run of thousands of digits must stop no reading (the interpreter converts none).
        huge = "numpy>=" + "9" * 5000
        self.assertEqual(self._whose("numpy>=1", huge)[0], "other")
        self.assertEqual(self._whose(huge, huge)[0], "environment")
        self.assertEqual(self._whose("numpy>=1." + "0" * 5000, "numpy>=2")[0], "other")
        self.assertEqual(self._whose("numpy>=1" + ".1" * 40, "numpy>=2")[0], "other")
        self.assertEqual(self._whose("numpy>=1.999999999.0", "numpy>=2")[0], "candidate")
        # Of several under one name the error names the one pip printed, in pip's own writing of it: before,
        # a marker in other quotes matched none, the first was taken and read as the original's own.
        first, second = "attrs>=20; python_version < '3.12'", "attrs>=%d; python_version >= '3.12'"
        original = {"pyproject.toml": '[project]\nname = "pkg"\nversion = "1"\ndependencies = %s\n' % json.dumps([first, second % 23])}
        self.assertEqual(self._whose(original, [first, second % 99], printed='attrs>=99; python_version >= "3.12"'), ("candidate", second % 99))
        self.assertEqual(self._whose(original, [first, second % 99], printed="attrs>=99"), ("candidate", second % 99))  # without its marker
        self.assertEqual(self._whose(original, [first, second % 99], printed='attrs>=20; python_version < "3.12"'), ("environment", first))
        # Where pip printed neither, none is named.
        self.assertEqual(self._whose(original, [first, second % 99], printed="attrs"), ("other", None))

    def test_the_baseline_records_what_the_original_declares_to_require_and_the_feedback_reads_it(self):
        from nanolize import controller_memory, rewrite
        original = Path(self.directory.name) / "original"
        original.mkdir()
        self.assertEqual(failure_digest.declared_requirements(original), {})  # no pyproject.toml: no table is known
        # As a rewrite job has them: the original's file, and the candidate's with the same words in another place.
        (original / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["flit_core>=3.12,<4"]\nbuild-backend = "flit_core.buildapi"\n\n'
            '[tool.pytest.ini_options]\naddopts = "-q"\n\n[project]\nname = "tomli"\nversion = "2.2.1"\n'
            'dependencies = ["attrs>=20", "Attrs>=21; python_version > \'3.12\'", "pkg @ file:///opt/wheels/pkg-1.whl"]\n\n'
            '[dependency-groups]\ndev = ["ruff"]\n')
        declared = failure_digest.declared_requirements(original)
        self.assertEqual({table: {name: [(item["requirement"], item.get("releases")) for item in items] for name, items in names.items()}
                          for table, names in declared.items()},
                         {"build-system": {"flit-core": [("flit_core>=3.12,<4", ">=3.12,<4")]},
                          "project": {"attrs": [("attrs>=20", ">=20"), ("Attrs>=21; python_version > '3.12'", ">=21")],
                                      "pkg": [("pkg @ file:<path>", None)], "ruff": [("ruff", "")]}})
        self.assertNotIn("/opt/wheels", json.dumps(declared))  # the whole requirement is kept as a digest alone
        self.assertTrue(all(len(item["sha256"]) == 64 for names in declared.values() for items in names.values() for item in items))
        (self.root / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["flit_core>=3.12,<4"]\nbuild-backend = "flit_core.buildapi"\n\n'
            '[project]\nname = "tomli"\nversion = "2.2.1"\n\n[tool.pytest.ini_options]\naddopts = "-q"\n')
        output = ("ERROR: Could not find a version that satisfies the requirement flit_core<4,>=3.12 (from versions: 3.9.0)\n"
                  "ERROR: No matching distribution found for flit_core<4,>=3.12\n")
        check = {"name": "install", "argv": ["{python}", "-m", "pip", "install", "{repo}"]}
        row = {"name": "install", "status": "failed", "exit_code": 1, "output_errors": failure_digest.from_output(output, self.root)}
        told = {"type": "DependencyUnresolved", "origin": "environment", "requirement": "flit_core>=3.12,<4", "declared": "build-system",
                "versions": 1, "cases": 1}
        # The author's feedback reads the record from the comparison's scope evidence.
        plan = {"selection": {"kept": []}, "manifest": {"checks": []}, "baseline": {"total_tokens": 1000}, "source_budget": {
            "metric": "tokens", "baseline_tokens": 1000, "target_tokens": 500, "target_percent": 50,
            "tokenizer": __import__("nanolize.code_size", fromlist=["TOKENIZER"]).TOKENIZER, "estimate_only": True}}
        installation = {"status": "failed", "checks": [check], "results": [row]}
        feedback = rewrite.safe_feedback(plan, {"checks": [], "scope_evidence": {"declared_requirements": declared}}, 0, False, installation)
        self.assertEqual(feedback["installation_obligations"][0]["errors"], [told])
        blind = rewrite.safe_feedback(plan, {"checks": []}, 0, False, installation)
        self.assertEqual(blind["installation_obligations"][0]["errors"], [{**told, "origin": "other"}])
        # The controller's issue reads it from the job's baseline, once for all the rows of a call.
        job = Path(self.directory.name) / "job"
        job.mkdir()
        other = {**check, "name": "install again"}
        config = {"job_dir": str(job), "installation_checks": [check, other]}
        rows = {"results": [row, {**row, "name": "install again"}]}
        observed = list(controller_memory._observations(plan, config, "installation", rows))
        self.assertEqual(observed[0][2]["errors"], [{**told, "origin": "other"}])  # no baseline yet
        (job / "baseline-result.json").write_text(json.dumps({"scope_evidence": {"declared_requirements": declared}}))
        read = []
        with mock.patch.object(controller_memory, "_maybe", side_effect=lambda path: read.append(path.name) or json.loads(path.read_text())):
            observed = list(controller_memory._observations(plan, config, "installation", rows))
        self.assertEqual([(item[1], item[2]["errors"]) for item in observed], [("failed", [told])] * 2)
        self.assertEqual(read.count("baseline-result.json"), 1)

    def test_an_author_is_sent_to_the_files_it_is_lent_and_not_to_the_originals_pyproject(self):
        # Before: for origin candidate the prompt said "compare what your pyproject.toml requires with the
        # original's", and for origin other "read what the original requires before you change yours". No call
        # is lent the original's pyproject.toml, nor a setup.cfg or a requirements file at the top of the
        # repository, and the error holds the author's own requirement and the origin alone: there was nothing
        # to compare with and nothing to read. The prompt now says so, and what to do with the requirement.
        from nanolize import ecosystems, prompts, rewrite, source_reference
        told = prompts.text("author.prompt.failed_obligations")
        self.assertIn("No call is lent the original's pyproject.toml at the top of the repository, which is the one this "
                      "error is about, so you cannot compare your requirement with what that file declares: "
                      "for candidate and for other, take the requirement out where your code does not need that library, "
                      "and otherwise allow more versions of it.", told)
        self.assertIn("the libraries their code imports and the requirements that a setup.py among them states", told)
        # What cannot be compared with is that file's declaration, which is so for every origin. For a while the
        # sentence concluded "so there is nothing to compare your requirement with", one sentence before the one
        # on what the lent files state of the original's requirements: a setup.py among them, which is where an
        # original of origin other states them.
        self.assertNotIn("there is nothing to compare your requirement with", told)
        for gone in ("compare what your pyproject.toml requires with the original's", "read what the original requires"):
            self.assertNotIn(gone, told)
        self.assertIn(told, rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json"))
        # The rule those sentences state, on a Python project with every file that declares requirements at its
        # top: a call is lent the source of its capabilities, a setup.py among it, and none of the others.
        declarations = ["pyproject.toml", "requirements-dev.txt", "requirements.txt", "setup.cfg"]
        counted = {**dict.fromkeys(("pkg/core.py", "setup.py"), {"category": "source"}),
                   **dict.fromkeys(declarations, {"category": "configuration"})}
        plan = {"selection": {"kept": ["core"]}, "manifest": {"capabilities": [{"id": "core"}]},
                "capabilities": [{"id": "core", "files": ["pkg/core.py", "setup.py"]}],
                "size_measurement": {"inventory": counted}}
        seal = {"protected_files": [], "frozen_test_modules": []}
        self.assertEqual(source_reference.describe(plan, sealed=seal)["files"], ["pkg/core.py", "setup.py"])
        self.assertEqual(source_reference.beside(plan), {})  # a file at the top of the repository goes with no capability
        # Nor are they lent as the verifier's build configuration, as a Node project's package.json is.
        marked = {**plan, "size_measurement": {"inventory": {}, "excluded_files": dict.fromkeys(
            declarations, {"category": "verifier_configuration"})}}
        self.assertEqual(source_reference.build_configuration(marked, sealed={**seal, "protected_files": declarations}), [])
        self.assertEqual([ecosystems.lent_to_authors(name) for name in declarations], [None] * len(declarations))
        self.assertEqual(ecosystems.lent_to_authors("package.json"), ecosystems.NODE)
        # And the error names the author's own requirement, never the original's (here: attrs>=20).
        self.assertEqual(self._whose("attrs>=20", "attrs>=99"), ("candidate", "attrs>=99"))

    def test_a_file_a_check_could_not_open_is_named_where_the_original_has_a_data_file_there(self):
        # cactus-core: a test read a file that the candidate lacked, and the repair was told FileNotFoundError
        # and nothing else: every path of a message is withheld. The path is now told, from the top of the
        # tree, where it can only be the name of a data or configuration file of the original.
        frames = ("tests/test_table.py:7: in test_table\n    text = (ROOT / 'pkg/data/table.json').read_text()\n"
                  "/usr/lib/python3.11/pathlib.py:1058: in read_text\n    with self.open(mode='r') as f:\n")
        def described(path, kind="FileNotFoundError: [Errno 2] No such file or directory", text=frames, root=self.root):
            return failure_digest.describe(f"{kind}: '{path}'", text, root)
        expected = {"type": "FileNotFoundError", "origin": "other", "missing_file": "pkg/data/table.json"}
        self.assertEqual(described(self.root / "pkg/data/table.json"), expected)
        self.assertEqual(described("pkg/data/table.json"), expected)  # as a check that runs at the top of the tree names it
        self.assertEqual(described("pkg/data", "NotADirectoryError: [Errno 20] Not a directory")["missing_file"], "pkg/data")
        for label, path in {"a test's own file": "tests/data/table.json",
                            "a Python file": "pkg/data/table.py", "a path that leaves the tree": "pkg/../../table.json",
                            "a name that is no plain one": "pkg/da ta/table.json", "a hidden directory": ".github/workflows/x.yaml",
                            "a build directory": "build/table.json", "a path of any length": "pkg/" + "a" * 300 + ".json"}.items():
            with self.subTest(label):
                self.assertEqual(described(path), {"type": "FileNotFoundError", "origin": "other"})
        # A path outside the tree names no file of it. What it ends with is kept for the comparison to read
        # (missing_tail, below), and no author is told any of it.
        outside = described("/etc/secret.json")
        self.assertEqual(outside, {"type": "FileNotFoundError", "origin": "other",
                                   "missing_tail": failure_digest.path_digest("etc/secret.json")})
        self.assertEqual(_errors({}, {"status": "failed", "output_errors": [outside]}, files={"etc/secret.json", "secret.json"})["errors"],
                         [{"type": "FileNotFoundError", "origin": "other", "cases": 1}])
        # What the candidate's own code could not open is the candidate's to know, another error says no
        # path, and without the tree the check ran in nothing is said.
        self.assertNotIn("missing_file", failure_digest.describe(
            "FileNotFoundError: [Errno 2] No such file or directory: 'pkg/data/table.json'", CANDIDATE, self.root))
        self.assertNotIn("missing_file", described("pkg/data/table.json", "PermissionError: [Errno 13] Permission denied"))
        self.assertNotIn("missing_file", described("pkg/data/table.json", root=None))
        # An author is told it only for a path at which the candidate's files differ from the original's:
        # the candidate writes the message, and may name nothing else in it.
        forged = {"type": "FileNotFoundError", "origin": "other", "missing_file": "c2VjcmV0/dGVzdA.json"}
        current = {"status": "failed", "output_errors": [expected, forged]}
        self.assertEqual(_errors({}, current, files={"pkg/data/table.json", "pkg/core.py"})["errors"],
                         [{**expected, "cases": 1}, {"type": "FileNotFoundError", "origin": "other", "cases": 1}])
        self.assertNotIn("missing_file", str(_errors({}, current)["errors"]))
        # Second review: nor a file that other tools obey, though its name starts with no dot (an agent's
        # instructions, a CI service's file). What an author writes there is left out of every candidate, so
        # the next round would tell it the same again.
        obeyed = ["AGENTS.md", "docs/AGENTS.md", "Jenkinsfile", "azure-pipelines.yml"]
        told = _errors({}, {"status": "failed", "output_errors": [
            {"type": "FileNotFoundError", "origin": "other", "missing_file": name} for name in obeyed]}, files=set(obeyed))
        self.assertNotIn("missing_file", str(told["errors"]))
        from nanolize.repair_policy import classify_verification_failures, owner_check_errors
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [{"name": "c", "capabilities": ["core"]}]}}
        report = {"checks": [{"name": "c", "scope": "retained", "status": "regressed",
                              "baseline": {"status": "passed", "exit_code": 0}, "current": {"exit_code": 1, **current}}],
                  "changes": {"files": ["pkg/core.py", "pkg/data/table.json"]}}
        failed = classify_verification_failures(plan, report, errors=True)["failed_checks"][0]
        self.assertEqual([error.get("missing_file") for error in failed["errors"]], ["pkg/data/table.json", None])
        self.assertNotIn("missing_file", str(classify_verification_failures(plan, {**report, "changes": {}}, errors=True)))
        # A check of an installation has no comparison with the original: nothing is named there.
        self.assertNotIn("missing_file", str(owner_check_errors({"argv": ["python", "-c", "pass"]}, current)))

    def test_a_hidden_file_a_check_could_not_open_is_named_where_the_original_holds_it_and_the_candidate_does_not(self):
        # tqdm, runs 3 to 5: a count test ran the README generator, and the candidate had none of the templates
        # the generator reads (.meta/.readme.rst). A name that starts with a dot was no name, so the path was
        # read from no message; the author was told nothing of the file, and two runs paid a repair round for it.
        from nanolize.repair_policy import classify_verification_failures, owner_check_errors, told_missing_file
        frames = ("tests/test_readme.py:7: in test_readme\n    runpy.run_path('.meta/mkdocs.py')\n"
                  ".meta/mkdocs.py:52: in <module>\n    text = (src / '.readme.rst').read_text()\n"
                  "/usr/lib/python3.11/pathlib.py:1058: in read_text\n    with self.open(mode='r') as f:\n")

        def described(path):
            return failure_digest.describe(f"FileNotFoundError: [Errno 2] No such file or directory: '{path}'", frames, self.root)
        base = {"type": "FileNotFoundError", "origin": "other"}
        template = {**base, "missing_file": ".meta/.readme.rst"}
        self.assertEqual(described(self.root / ".meta/.readme.rst"), template)
        self.assertEqual(described(".meta/.readme.rst"), template)
        self.assertEqual(described("pkg/.table.json"), {**base, "missing_file": "pkg/.table.json"})
        # Why a hidden name was no name: no candidate holds what other tools run or obey, and Git's and
        # nanolize's own directories are no part of a project. Those are still not read, nor is an
        # environment, a cache, a Python file or a path that leaves the tree.
        for path in (".git/config", ".git", "pkg/.git/HEAD", ".nanolize/state.json", ".nanolize-rewrite/contract.json", ".lma/x.json",
                     ".venv/pyvenv.cfg", ".tox/log.txt", ".pytest_cache/README.md", ".github/workflows/x.yaml",
                     ".vscode/settings.json", "pkg/.claude/settings.json", ".pre-commit-config.yaml", ".meta/.mkdocs.py",
                     ".gitignore", "pkg/.gitattributes", ".gitmodules", ".GIT/config",
                     ".meta/../.readme.rst", ".", "..", ".meta/..", "/"):
            with self.subTest(path):
                self.assertEqual(described(path), base)

        def told(error, **evidence):
            return _errors({}, {"status": "failed", "output_errors": [error]}, **evidence)["errors"]
        kept, dropped = [{**template, "cases": 1}], [{**base, "cases": 1}]
        # Told: the original holds the file and the candidate does not.
        self.assertEqual(told(template, files={".meta/.readme.rst", "pkg/core.py"}, absent={".meta/.readme.rst"}), kept)
        # Not told: the original has no such file (the candidate wrote the name), or the candidate holds one
        # that differs, or nothing was recorded.
        self.assertEqual(told(template, files={"pkg/core.py"}, absent={".meta/.tqdm.1.md"}), dropped)
        self.assertEqual(told(template, files={".meta/.readme.rst"}), dropped)
        self.assertEqual(told(template), dropped)
        # Whatever the record says: never Git's files, nanolize's, or what other tools obey.
        for name in (".github/workflows/x.yaml", "pkg/.claude/settings.json", ".pre-commit-config.yaml"):
            self.assertEqual(told({**base, "missing_file": name}, files={name}, absent={name}), dropped, name)
        # A path of plain names is told as it always was: where the files differ, lacking or changed.
        plain = {**base, "missing_file": "pkg/data/table.json"}
        self.assertEqual(told(plain, files={"pkg/data/table.json"}), [{**plain, "cases": 1}])
        self.assertEqual(told(plain, absent={"pkg/data/table.json"}), dropped)  # absent alone is no record of a difference
        self.assertEqual(told_missing_file(template, {".meta/.readme.rst"}, {".meta/.readme.rst"}), ".meta/.readme.rst")
        self.assertIsNone(told_missing_file(base))
        # The comparison's report says which files the original holds and the candidate lacks (changes.absent).
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [{"name": "c", "capabilities": ["core"]}]}}
        current = {"status": "failed", "exit_code": 1, "output_errors": [template]}
        report = {"checks": [{"name": "c", "scope": "retained", "status": "regressed",
                              "baseline": {"status": "passed", "exit_code": 0}, "current": current}],
                  "changes": {"files": [".meta/.readme.rst", "pkg/core.py"], "absent": [".meta/.readme.rst"]}}
        self.assertEqual(classify_verification_failures(plan, report, errors=True)["failed_checks"][0]["errors"], kept)
        older = {**report, "changes": {"files": [".meta/.readme.rst", "pkg/core.py"]}}  # a report made before the list was kept
        self.assertEqual(classify_verification_failures(plan, older, errors=True)["failed_checks"][0]["errors"], dropped)
        self.assertNotIn("missing_file", str(classify_verification_failures(plan, report)))  # errors are not asked for
        self.assertNotIn("missing_file", str(owner_check_errors({"argv": ["python", "-c", "pass"]}, current)))

    def test_a_file_missing_in_a_copy_a_test_made_elsewhere_is_named_by_the_originals_own_path(self):
        from nanolize.repair_policy import owner_check_errors
        frames = "tests/test_readme.py:7: in test_readme\n    run(copy)\n/usr/lib/python3.11/pathlib.py:1058: in read_text\n    pass\n"

        def described(path, text=frames, root=None):
            return failure_digest.describe(f"FileNotFoundError: [Errno 2] No such file or directory: '{path}'", text,
                                           self.root if root is None else root)

        def told(error, **evidence):
            return _errors({}, {"status": "failed", "output_errors": [error]}, **evidence)["errors"]
        base = {"type": "FileNotFoundError", "origin": "other"}
        copy = "/tmp/pytest-of-someone/pytest-7/test_readme0/project"
        error = described(copy + "/.meta/.readme.rst")
        # The digest keeps what the path ends with, as digests of its ends of two names or more: it knows no
        # file of the original and tells nothing, and a saved result holds no name of a user's directories.
        names = "tmp/pytest-of-someone/pytest-7/test_readme0/project/.meta/.readme.rst".split("/")
        ends = ["/".join(names[index:]) for index in range(len(names) - 1)]
        self.assertEqual(error, {**base, "missing_tail": " ".join(map(failure_digest.path_digest, ends))})
        self.assertRegex(error["missing_tail"], r"\A[0-9a-f]{16}( [0-9a-f]{16}){5}\Z")
        for name in names:
            self.assertNotIn(name, json.dumps(error))
        self.assertEqual(described("/tmp/a copy/.meta/.readme.rst"),
                         {**base, "missing_tail": failure_digest.path_digest(".meta/.readme.rst")})  # cut at what is no name
        deep = ["directory%02d" % index for index in range(40)]
        kept = described("/tmp/" + "/".join(deep) + "/x.json")["missing_tail"].split()  # and bounded: by length, by number
        self.assertEqual((kept[0], len(kept)), (failure_digest.path_digest("/".join(deep[24:]) + "/x.json"), 16))
        self.assertEqual(len(described("/tmp/" + "a/" * 300 + "x.json")["missing_tail"].split()), failure_digest.MAX_ENDS)
        for label, found in {"a path in the tree": described(self.root / ".meta/.readme.rst"),
                             "a path that is not absolute": described("../copy/.meta/.readme.rst"),
                             "a Python file": described(copy + "/pkg/core.py"), "a name that is none": described("/tmp/a b"),
                             "one name alone": described("/table.json"), "one name after none": described("/tmp/a b/table.json"),
                             "the candidate's own error": described(copy + "/.meta/.readme.rst", CANDIDATE),
                             "no tree": failure_digest.describe("FileNotFoundError: [Errno 2] No such file or directory: '/tmp/x.json'", frames)
                             }.items():
            with self.subTest(label):
                self.assertNotIn("missing_tail", found)
        self.assertNotIn("missing_tail", failure_digest.describe(
            "PermissionError: [Errno 13] Permission denied: '/tmp/copy/x.json'", frames, self.root))
        # Told: exactly one file that the original holds and the candidate lacks has its whole path at the end.
        named = [{**base, "missing_file": ".meta/.readme.rst", "cases": 1}]
        dropped = [{**base, "cases": 1}]
        absent = {".meta/.readme.rst", ".meta/.tqdm.1.md", "docs/guide.rst"}
        self.assertEqual(told(error, files=absent | {"pkg/core.py"}, absent=absent), named)
        self.assertEqual(told(described("/tmp/copy/pkg/data/table.json"), absent={"pkg/data/table.json"}),
                         [{**base, "missing_file": "pkg/data/table.json", "cases": 1}])
        # Nothing of the copy's path is told, and nothing where the record does not hold the file as absent:
        # the original has none (the candidate wrote the path), or the candidate holds it too.
        self.assertNotIn("someone", json.dumps(told(error, absent=absent)))
        self.assertNotIn("test_readme0", json.dumps(told(error, absent=absent)))
        self.assertEqual(told(error, absent={".meta/.tqdm.1.md"}), dropped)
        self.assertEqual(told(error, files={".meta/.readme.rst"}), dropped)
        self.assertEqual(told(error), dropped)
        # A file is matched by whole names, by its whole path, and only one that can be a data file's.
        self.assertEqual(told(described("/tmp/copy/a.meta/.readme.rst"), absent=absent), dropped)
        self.assertEqual(told(described("/tmp/.readme.rst"), absent=absent), dropped)
        self.assertEqual(told(error, absent={"project/.meta/.readme.rst", "docs/guide.rst"}),
                         [{**base, "missing_file": "project/.meta/.readme.rst", "cases": 1}])
        for name in ("tests/data/table.json", ".github/workflows/ci.yml", "build/table.json", ".git/config", "docs/AGENTS.md",
                     "pkg/.gitignore", "sub/.gitattributes"):
            with self.subTest(name):
                self.assertEqual(told(described("/tmp/copy/" + name), files={name}, absent={name}), dropped)
        # Several files end the path: one under docs and one under pkg/docs, and a copy can be called pkg.
        both = {"docs/README.rst", "pkg/docs/README.rst"}
        self.assertEqual(told(described("/tmp/copy/pkg/docs/README.rst"), absent=both), dropped)
        self.assertEqual(told(described("/tmp/copy/pkg/docs/README.rst"), absent={"pkg/docs/README.rst"}),
                         [{**base, "missing_file": "pkg/docs/README.rst", "cases": 1}])
        self.assertEqual(told(described("/tmp/copy/docs/README.rst"), absent=both), [{**base, "missing_file": "docs/README.rst", "cases": 1}])
        # A file at the top of the repository is not named by a tail: a path that ends with README.rst may be
        # any file a test wrote or expected in a directory of its own.
        top = {"README.rst", "docs/README.rst", "setup.cfg"}
        self.assertEqual(told(described("/tmp/copy/README.rst"), absent=top), dropped)
        self.assertEqual(told(described("/tmp/pytest-of-someone/pytest-0/test_writes0/setup.cfg"), absent=top), dropped)
        self.assertEqual(told(described("/README.rst"), absent=top), dropped)
        self.assertEqual(told(described("/tmp/copy/docs/README.rst"), absent=top), [{**base, "missing_file": "docs/README.rst", "cases": 1}])
        # No owner's check has a comparison to read it by, and the field itself reaches nobody.
        self.assertNotIn("tail", str(owner_check_errors({"argv": ["python", "-c", "pass"]}, {"status": "failed", "output_errors": [error]})))
        self.assertNotIn("tail", str(told(error, absent=absent)))

    def test_the_interpreters_own_message_says_what_was_done_to_a_value_of_which_built_in_type(self):
        # tqdm, run 5: a designed test took len() of a docstring that the candidate did not have. The error was
        # raised in the test's own code, so the author was told TypeError and nothing else, and three repairs
        # followed. Each message is raised here, on the interpreter that runs this test, and read as a
        # traceback's last line words it: every Python the suite runs on is held to its own wording.
        class Thing:
            pass

        async def awaited(value):
            await value

        async def entered(value):
            async with value:
                pass

        def unpacked(value):
            first, second = value

        def assigned(value):
            value[0] = 1

        def deleted(value):
            del value[0]

        def within(value):
            with value:
                pass

        def member(value):
            return 1 in value

        def named(value):
            value.name = 1

        nothing, number, text, items, pair, thing = None, 3, "ab", [1], (1,), Thing()
        module = type(json)("thing")
        module.thing = len  # since Python 3.12 the interpreter then suggests thing.thing(...)
        raised = [
            (lambda: len(nothing), {"operation": "len", "value": "NoneType"}),
            (lambda: len(number), {"operation": "len", "value": "int"}),
            (lambda: len(thing), {"operation": "len"}),
            (lambda: nothing[0], {"operation": "subscript", "value": "NoneType"}),
            (lambda: unpacked[0], {"operation": "subscript", "value": "function"}),
            (lambda: thing[0], {"operation": "subscript"}),
            (lambda: assigned(nothing), {"operation": "subscript", "value": "NoneType"}),
            (lambda: assigned(pair), {"operation": "subscript", "value": "tuple"}),
            (lambda: deleted(nothing), {"operation": "subscript", "value": "NoneType"}),
            (lambda: deleted(pair), {"operation": "subscript", "value": "tuple"}),
            (lambda: items[text], {"operation": "subscript", "value": "list", "other_value": "str"}),
            (lambda: pair[nothing], {"operation": "subscript", "value": "tuple", "other_value": "NoneType"}),
            (lambda: text[text], {"operation": "subscript", "value": "str", "other_value": "str"}),
            (lambda: b"ab"[text], {"operation": "subscript", "value": "bytes", "other_value": "str"}),
            (lambda: items[thing], {"operation": "subscript", "value": "list"}),
            (lambda: list(nothing), {"operation": "iterate", "value": "NoneType"}),
            (lambda: reversed(nothing), {"operation": "iterate", "value": "NoneType"}),
            (lambda: [*nothing], {"operation": "iterate", "value": "NoneType"}),
            (lambda: next(nothing), {"operation": "iterate", "value": "NoneType"}),
            (lambda: nothing(), {"operation": "call", "value": "NoneType"}),
            (lambda: json(), {"operation": "call", "value": "module"}),
            (lambda: module(), {"operation": "call", "value": "module"}),
            (lambda: text(), {"operation": "call", "value": "str"}),
            (lambda: nothing + number, {"operation": "operand", "value": "NoneType", "other_value": "int"}),
            (lambda: number + nothing, {"operation": "operand", "value": "int", "other_value": "NoneType"}),
            (lambda: nothing ** number, {"operation": "operand", "value": "NoneType", "other_value": "int"}),
            (lambda: thing + number, {"operation": "operand", "other_value": "int"}),
            (lambda: -nothing, {"operation": "operand", "value": "NoneType"}),
            (lambda: abs(nothing), {"operation": "operand", "value": "NoneType"}),
            (lambda: text + nothing, {"operation": "operand", "value": "str", "other_value": "NoneType"}),
            (lambda: items + nothing, {"operation": "operand", "value": "list", "other_value": "NoneType"}),
            (lambda: b"ab" + nothing, {"operation": "operand", "value": "bytes", "other_value": "NoneType"}),
            (lambda: text * nothing, {"operation": "operand", "other_value": "NoneType"}),
            (lambda: nothing < number, {"operation": "compare", "value": "NoneType", "other_value": "int"}),
            (lambda: sorted([number, text]), {"operation": "compare", "value": "str", "other_value": "int"}),
            (lambda: unpacked(nothing), {"operation": "unpack", "value": "NoneType"}),
            (lambda: unpacked(number), {"operation": "unpack", "value": "int"}),
            (lambda: member(nothing), {"operation": "contains", "value": "NoneType"}),
            (lambda: within(nothing), {"operation": "context", "value": "NoneType"}),
            (lambda: within(Entered()), {"operation": "context"}),  # Python 3.14 adds that it supports async with
            (lambda: {items: 1}, {"operation": "hash", "value": "list"}),
            (lambda: {items}, {"operation": "hash", "value": "list"}),
            (lambda: hash({}), {"operation": "hash", "value": "dict"}),
            (lambda: format(nothing, ".2f"), {"operation": "format", "value": "NoneType"}),
            (lambda: range(nothing), {"operation": "integer", "value": "NoneType"}),
            (lambda: open(nothing), {"operation": "path", "value": "NoneType"}),
            (lambda: os.stat(nothing), {"operation": "path", "value": "NoneType"}),
            (lambda: os.remove(nothing), {"operation": "path", "value": "NoneType"}),
            (lambda: os.listdir(1.5), {"operation": "path", "value": "float"}),
            (lambda: os.path.join(text, nothing), {"operation": "path", "value": "NoneType"}),
            (lambda: Path(nothing), {"operation": "path", "value": "NoneType"}),  # another sentence since Python 3.12
            (lambda: re.match(text, nothing), {"operation": "string", "value": "NoneType"}),
            (lambda: json.loads(nothing), {"operation": "string", "value": "NoneType"}),
            (lambda: nothing in text, {"operation": "contains", "value": "str", "other_value": "NoneType"}),
            (lambda: float(items), {"operation": "number", "value": "list"}),
            (lambda: int(nothing), {"operation": "number", "value": "NoneType"}),
            (lambda: __import__("math").sqrt(nothing), {"operation": "number", "value": "NoneType"}),
            (lambda: print(*nothing), {"operation": "iterate", "value": "NoneType"}),
            (lambda: entered(nothing).send(None), {"operation": "context", "value": "NoneType"}),
            (lambda: awaited(nothing).send(None), {"operation": "await", "value": "NoneType"}),
            (lambda: nothing.name, {"operation": "attribute", "value": "NoneType", "missing_member": "NoneType.name"}),
            # Setting an attribute: Python 3.13 adds "and no __dict__ for setting new attributes".
            (lambda: named(nothing), {"operation": "attribute", "value": "NoneType", "missing_member": "NoneType.name"}),
            (lambda: text.uper, {"operation": "attribute", "value": "str", "missing_member": "str.uper"}),  # the interpreter suggests upper
            (lambda: items.add, {"operation": "attribute", "value": "list", "missing_member": "list.add"}),
            (lambda: thing.name, {"missing_member": "Thing.name"}),  # a class of the project: its error's type says it all
        ]
        frames = "tests/test_shape.py:3: in test_shape\n    assert len(read()) == 2\n"
        for index, (action, fields) in enumerate(raised):
            try:
                action()
            except (TypeError, AttributeError) as error:
                kind, line = type(error).__name__, traceback.format_exception_only(type(error), error)[-1].strip()
            else:
                self.fail("nothing was raised by case %d" % index)
            with self.subTest(line):
                self.assertEqual(failure_digest.describe(line, frames, self.root), {"type": kind, "origin": "verifier", **fields})
                self.assertLessEqual({fields.get("value", "NoneType"), fields.get("other_value", "NoneType")}, failure_digest.VALUES)
                self.assertIn(fields.get("operation", "len"), failure_digest.OPERATIONS)
        # The case of that run, as its report had it and as a plain traceback ends: the check took the length of a None.
        told = {"type": "TypeError", "origin": "verifier", "operation": "len", "value": "NoneType"}
        self.assertEqual(failure_digest.describe("TypeError: object of type 'NoneType' has no len()", frames, self.root), told)
        self.assertEqual(failure_digest.describe("object of type 'NoneType' has no len()", frames, self.root, "TypeError"), told)
        output = ('Traceback (most recent call last):\n  File "tests/test_shape.py", line 3, in test_shape\n'
                  "    assert len(read()) == 2\nTypeError: object of type 'NoneType' has no len()\n")
        self.assertEqual(failure_digest.from_output(output, self.root), [told])
        self.assertEqual(failure_digest.describe('failed on setup with "TypeError: \'NoneType\' object is not iterable"', frames, self.root),
                         {"type": "TypeError", "origin": "verifier", "operation": "iterate", "value": "NoneType", "phase": "setup"})
        # Whoever raised it: with its place, an error of the candidate's own code says what its line did.
        self.assertEqual(failure_digest.describe("TypeError: 'NoneType' object is not subscriptable", CANDIDATE, self.root),
                         {"type": "TypeError", "origin": "candidate", "where": "pkg/layers/nms.py:103 in nms_rotated",
                          "operation": "subscript", "value": "NoneType"})
        # The wording of other Pythons than the one that runs this test (3.12 to 3.14).
        for line, fields in {"argument of type 'NoneType' is not a container or iterable": {"operation": "contains", "value": "NoneType"},
                             "'module' object is not callable. Did you mean: 'tqdm.tqdm(...)'?": {"operation": "call", "value": "module"},
                             "cannot use 'list' as a dict key (unhashable type: 'list')": {"operation": "hash", "value": "list"},
                             "cannot use 'dict' as a set element (unhashable type: 'dict')": {"operation": "hash", "value": "dict"},
                             "'Entered' object does not support the context manager protocol (missed __exit__ method) but it supports "
                             "the asynchronous context manager protocol. Did you mean to use 'async with'?": {"operation": "context"},
                             "'NoneType' object can't be awaited": {"operation": "await", "value": "NoneType"},
                             "'int' object does not support the context manager protocol (missed __exit__ method)":
                                 {"operation": "context", "value": "int"},
                             "'NoneType' object does not support the asynchronous context manager protocol (missed __aexit__ method)":
                                 {"operation": "context", "value": "NoneType"}}.items():
            self.assertEqual(failure_digest.shape("TypeError: " + line, "TypeError"), fields, line)
        self.assertEqual(failure_digest.shape(
            "AttributeError: 'NoneType' object has no attribute 'name' and no __dict__ for setting new attributes", "AttributeError"),
            {"operation": "attribute", "value": "NoneType"})
        self.assertEqual(failure_digest.shape("AttributeError: 'str' object has no attribute 'uper'. Did you mean: 'upper'?",
                                              "AttributeError"), {"operation": "attribute", "value": "str"})
        # Scalars all: equal errors are still counted as one, and the fields pass every reader an author's errors pass.
        from nanolize.repair_policy import owner_check_errors
        current = {"status": "failed", "output_errors": [told, dict(told)]}
        self.assertEqual(_errors({}, current)["errors"], [{**told, "cases": 2}])
        self.assertEqual(owner_check_errors({"argv": ["python", "-c", "pass"]}, current)["errors"], [{**told, "cases": 2}])
        # The fields tell apart what was one error. Where they alone make more errors than a check lists, they
        # are left out and the errors counted as before: the one with the author's own frame is not pushed out.
        own = {"type": "KeyError", "origin": "candidate", "where": "pkg/engine.py:10 in a"}
        five = [{"type": "TypeError", "origin": "verifier", "operation": operation, "value": "NoneType"}
                for operation in ("len", "subscript", "iterate", "call", "unpack")]
        crowded = _errors({}, {"status": "failed", "output_errors": [*five, own]})
        # What all five say alike stays: five things were done to a None. What they did differs, and is left out.
        self.assertEqual(crowded, {"errors": [{"type": "TypeError", "origin": "verifier", "value": "NoneType", "cases": 5},
                                              {**own, "cases": 1}]})
        fitting = _errors({}, {"status": "failed", "output_errors": [*five[:4], own]})["errors"]
        self.assertEqual(len(fitting), 5)
        self.assertEqual(sum("operation" in error for error in fitting), 4)
        self.assertIn({**own, "cases": 1}, fitting)
        # A list that other errors crowd keeps the fields of an error they tell nothing apart in: five errors
        # at five places of the candidate, and the length of a None taken twice.
        places = [{"type": "ValueError", "origin": "candidate", "where": "pkg/engine.py:%d in a" % line} for line in range(8, 13)]
        many = _errors({}, {"status": "failed", "output_errors": [*places, told, dict(told)]})
        listed = sorted(places, key=lambda place: place["where"])[:4]  # equal counts: in the order of their text
        self.assertEqual(many, {"errors": [{**told, "cases": 2}, *({**place, "cases": 1} for place in listed)], "omitted_errors": 1})
        # Errors that differ in them alone are then one error again, without them, as before the fields were read.
        mixed = _errors({}, {"status": "failed", "output_errors": [*places, told, five[1]]})["errors"]
        self.assertEqual(mixed[0], {"type": "TypeError", "origin": "verifier", "value": "NoneType", "cases": 2})
        # A field one of them lacks, or has otherwise, is none they share.
        plain_error = {"type": "TypeError", "origin": "verifier"}
        unlike = _errors({}, {"status": "failed", "output_errors": [
            *places, told, plain_error, {**plain_error, "operation": "len", "value": "int"}]})["errors"]
        self.assertEqual(unlike[0], {**plain_error, "cases": 3})

    def test_only_the_interpreters_fixed_sentences_and_a_closed_table_of_types_are_read(self):
        # The candidate runs in the check's process and can raise an error with any message. The fields take
        # their words from closed tables, so such a message can pass on one of a few words and nothing it wrote.
        frames = "tests/test_shape.py:3: in test_shape\n    assert len(read()) == 2\n"
        bare = {"type": "TypeError", "origin": "verifier"}
        for line in ("TypeError: object of type 'NoneType' has no len() and the fixture secret 4711",
                     "TypeError: fixture secret 4711: object of type 'NoneType' has no len()",
                     "TypeError: object of type 'NoneType' has no len()\tc2VjcmV0",
                     "TypeError: object of type 'NoneType' has no length", "TypeError: 'NoneType' object is not callable; c2VjcmV0",
                     "TypeError: 'NoneType' object is not subscriptable (c2VjcmV0)", "TypeError: c2VjcmV0",
                     "TypeError: unsupported operand type(s) for c2VjcmV0c2VjcmV0c2VjcmV0c2VjcmV0: 'int' and 'int'",
                     "TypeError: 'c2VjcmV0c2VjcmV0' not supported between instances of 'int' and 'int'",
                     "TypeError: boom\nobject of type 'NoneType' has no len()", "TypeError",
                     "TypeError: object of type 'NoneType' has no len()\nthe fixture secret 4711",
                     "TypeError: object of type 'NoneType' has no len()\rc2VjcmV0",
                     "TypeError: object of type 'NoneType' has no len()\u2028c2VjcmV0",
                     "TypeError: cannot use 'list' as a dict key (unhashable type: 'c2VjcmV0')",
                     # Not read: the str it names is as often the check's own literal as what the candidate handed over.
                     "TypeError: a bytes-like object is required, not 'str'",
                     "TypeError: unsupported format string passed to c2VjcmV0.__format__ c2VjcmV0"):
            with self.subTest(line):
                self.assertEqual(failure_digest.describe(line, frames, self.root), bare)
        # A report may declare the type apart from the message: then the message is the sentence alone, and
        # one that names another type first, or a class of a module that is called TypeError, is none.
        self.assertEqual(failure_digest.describe("object of type 'NoneType' has no len()", frames, self.root, "TypeError"),
                         {**bare, "operation": "len", "value": "NoneType"})
        for line in ("c2VjcmV0: object of type 'NoneType' has no len()", "KeyError: object of type 'NoneType' has no len()",
                     "a.b.c2VjcmV0: object of type 'NoneType' has no len()"):
            self.assertEqual(failure_digest.describe(line, frames, self.root, "TypeError"), bare, line)
        self.assertNotIn("operation", failure_digest.describe("pkg.errors.TypeError: object of type 'NoneType' has no len()",
                                                               frames, self.root))
        # Another type of error says none of it, whatever its message; an AttributeError only of a built-in type.
        for line in ("ValueError: object of type 'NoneType' has no len()", "KeyError: 'NoneType' object is not subscriptable",
                     "RuntimeError: 'NoneType' object is not callable", "AttributeError: object of type 'NoneType' has no len()",
                     "TypeError: 'NoneType' object has no attribute 'name'",
                     "AttributeError: 'c2VjcmV0' object has no attribute 'name'",
                     "AttributeError: 'NoneType' object has no attribute 'name' c2VjcmV0",
                     "AttributeError: module 'pkg' has no attribute 'name'"):
            with self.subTest(line):
                found = failure_digest.describe(line, frames, self.root)
                self.assertNotIn("operation", found)
                self.assertNotIn("value", found)
        # A class that is no built-in type is never named: the operation is told, the class is not.
        forged = failure_digest.describe("TypeError: unsupported operand type(s) for +: 'c2VjcmV0' and 'SecretPayload'", frames, self.root)
        self.assertEqual(forged, {**bare, "operation": "operand"})
        self.assertEqual(failure_digest.describe("TypeError: object of type 'pkg.SecretPayload' has no len()", frames, self.root),
                         {**bare, "operation": "len"})
        self.assertEqual(failure_digest.describe("TypeError: list indices must be integers or slices, not SecretPayload", frames, self.root),
                         {**bare, "operation": "subscript", "value": "list"})
        # Nor the attribute that was read: the candidate may have written that name.
        attribute = failure_digest.describe("AttributeError: 'NoneType' object has no attribute 'c2VjcmV0'", frames, self.root)
        self.assertEqual(attribute, {"type": "AttributeError", "origin": "verifier", "operation": "attribute", "value": "NoneType",
                                     "missing_member": "NoneType.c2VjcmV0"})  # which no author sees (repair_policy._named)
        self.assertNotIn("c2VjcmV0", str(_errors({}, {"status": "failed", "output_errors": [attribute, forged]})["errors"]))
        # Whatever a message says, the three fields hold words of the tables and nothing else.
        types = ["NoneType", "int", "SecretPayload", "c2VjcmV0", "list", "pkg.Thing", "x" * 90, "a b", ""]
        sentences = ["object of type '{0}' has no len()", "'{0}' object is not subscriptable", "'{0}' object is not iterable",
                     "'{0}' object is not callable", "unsupported operand type(s) for +: '{0}' and '{1}'",
                     "can only concatenate str (not \"{0}\") to str", "'<' not supported between instances of '{0}' and '{1}'",
                     "cannot unpack non-iterable {0} object", "argument of type '{0}' is not iterable",
                     "list indices must be integers or slices, not {0}", "string indices must be integers, not '{0}'",
                     "object {0} can't be used in 'await' expression", "'{0}' object has no attribute '{1}'",
                     "unhashable type: '{0}'", "cannot use '{0}' as a dict key (unhashable type: '{1}')",
                     "unsupported format string passed to {0}.__format__", "'{0}' object cannot be interpreted as an integer",
                     "expected str, bytes or os.PathLike object, not {0}", "can't concat {0} to bytes",
                     "can't multiply sequence by non-int of type '{0}'", "Value after * must be an iterable, not {0}",
                     "{1}() argument after * must be an iterable, not {0}", "expected string or bytes-like object, got '{0}'",
                     "the JSON object must be str, bytes or bytearray, not {0}",
                     "stat: path should be string, bytes, os.PathLike or integer, not {0}", "must be real number, not {0}",
                     "join() argument must be str, bytes, or os.PathLike object, not '{0}'",
                     "int() argument must be a string, a bytes-like object or a real number, not '{0}'",
                     "'in <string>' requires string as left operand, not {0}"]
        for sentence in sentences:
            for first in types:
                for second in types[:4]:
                    for kind in ("TypeError", "AttributeError"):
                        found = failure_digest.shape(kind + ": " + sentence.format(first, second), kind)
                        self.assertLessEqual(set(found), set(failure_digest.SHAPE))
                        self.assertLessEqual({found.get("value", "int"), found.get("other_value", "int")}, failure_digest.VALUES)
                        self.assertIn(found.get("operation", "len"), failure_digest.OPERATIONS)

    def test_a_feedback_says_what_an_errors_origin_and_its_closed_fields_mean(self):
        from nanolize import prompts, rewrite
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [{"name": "c", "capabilities": ["core"]}]},
                "baseline": {"total_tokens": 1000}, "source_budget": {
                    "metric": "tokens", "baseline_tokens": 1000, "target_tokens": 500, "target_percent": 50,
                    "tokenizer": __import__("nanolize.code_size", fromlist=["TOKENIZER"]).TOKENIZER, "estimate_only": True}}

        def feedback(*errors):
            current = {"status": "failed", "exit_code": 1, **({"output_errors": list(errors)} if errors else {})}
            report = {"checks": [{"name": "c", "scope": "retained", "status": "regressed",
                                  "baseline": {"status": "passed", "exit_code": 0}, "current": current}]}
            return rewrite.safe_feedback(plan, report, 0, False, {})
        shaped = {"type": "TypeError", "origin": "verifier", "operation": "len", "value": "NoneType"}
        told = feedback(shaped)
        self.assertEqual(told["failed_obligations"][0]["errors"], [{**shaped, "cases": 1}])
        self.assertIn(rewrite.ORIGIN, told["limitations"])
        self.assertIn(rewrite.SHAPE, told["limitations"])
        for word in failure_digest.OPERATIONS:  # the sentence names every operation an error can hold
            self.assertIn(word, re.findall(r"\w+", rewrite.SHAPE), word)
        # An error without those fields explains its origin alone; a feedback without errors explains neither.
        plain = feedback({"type": "KeyError", "origin": "verifier"})
        self.assertIn(rewrite.ORIGIN, plain["limitations"])
        self.assertNotIn(rewrite.SHAPE, plain["limitations"])
        # An error that stands for several of a crowded check keeps the fields they share: the sentence is
        # there whichever of them an error has.
        self.assertIn(rewrite.SHAPE, feedback({"type": "TypeError", "origin": "verifier", "value": "NoneType"})["limitations"])
        self.assertFalse({rewrite.ORIGIN, rewrite.SHAPE} & set(feedback()["limitations"]))
        # Every text that explains who raised an error names the four origins the digest gives (other was said
        # in one of three), and none says that messages are withheld whole: a few closed words are read from them.
        catalog = prompts.catalog()["prompts"]  # each text as its lines, however the file holds a line
        explained = [rewrite.ORIGIN,
                     # (an author's prompt takes this passage from an entry of its own, by the selection's ecosystem)
                     next(line for line in catalog["author.prompt.failed_obligations"]["text"]
                          if "An error's origin says who raised it" in line),
                     next(line for line in catalog["controller.guide"]["text"] if "who raised it (" in line)]
        for text in explained:
            for origin in ("verifier", "candidate", "library"):
                self.assertIn(origin, re.findall(r"\w+", text.split("DependencyUnresolved")[0]), (origin, text[:60]))
            # other: by what it covers, since the word alone stands in such a text anyway ("any other error").
            self.assertRegex(text, r"\bother\b[^.;]{0,40}the check's own (?:inline )?program", text[:60])
            self.assertIn("a library the check itself called", text, text[:60])
        stated = [line for line in told["limitations"] if "withheld" in line]
        self.assertEqual(len(stated), 1)
        self.assertIn("The text of a message is withheld", stated[0])
        self.assertNotIn("messages are withheld", " ".join(told["limitations"]))
        # An installation step's errors are an author's to read too.
        installation = {"status": "failed", "checks": [{"name": "install", "argv": ["python", "-c", "pass"]}],
                        "results": [{"name": "install", "status": "failed", "exit_code": 1, "output_errors": [shaped]}]}
        installed = rewrite.safe_feedback(plan, {"checks": []}, 0, False, installation)
        self.assertEqual(installed["installation_obligations"][0]["errors"], [{**shaped, "cases": 1}])
        self.assertIn(rewrite.SHAPE, installed["limitations"])

    def test_types_come_from_a_closed_vocabulary(self):
        self.assertEqual(failure_digest.error_type("mypkg.errors.SecretPayloadError: x"), "Exception")
        self.assertEqual(failure_digest.error_type("KeyError: 'a'"), "KeyError")
        self.assertEqual(failure_digest.error_type("x", declared="A" * 500), None)
        self.assertEqual(failure_digest.error_type("just some text"), None)
        self.assertEqual(failure_digest.error_type("E   AttributeError: quoted by a diff\nAttributeError: later"), None)

    def test_frames_outside_the_candidate_are_never_where(self):
        text = ("tests/test_x.py:3: in test_x\n    f()\nmissing/file.py:9: in f\n    g()\n.venv/lib/site.py:1: in g\n"
                + "pkg/" + "a" * 300 + ".py:1: in h\nE   KeyError: 1\n")
        self.assertEqual(failure_digest.describe("KeyError: 1", text, self.root), {"type": "KeyError", "origin": "other"})

    def test_a_tree_spelled_through_an_alias_is_still_the_candidate(self):
        # macOS: a tree under /var runs as /private/var, so a plain traceback spells it the resolved way
        # while the harness holds the path as given. Before: every such frame was "other" and nothing was reported.
        alias = Path(self.directory.name + "-alias")
        alias.symlink_to(self.root, target_is_directory=True)
        self.addCleanup(alias.unlink)
        text = ('Traceback (most recent call last):\n  File "%s/pkg/engine.py", line 5, in run\n    callback(state)\n'
                'KeyError: 1\n' % os.path.realpath(self.root))
        for root in (alias, self.root):
            self.assertEqual(failure_digest.describe("KeyError: 1", text, root),
                             {"type": "KeyError", "origin": "candidate", "where": "pkg/engine.py:5 in run"})
        # Some other directory that merely contains a file of the same relative name is not the tree.
        elsewhere = 'Traceback (most recent call last):\n  File "/opt/other/pkg/engine.py", line 5, in run\nKeyError: 1\n'
        self.assertEqual(failure_digest.describe("KeyError: 1", elsewhere, alias), {"type": "KeyError", "origin": "other"})

    def test_a_place_is_only_what_a_real_frame_of_the_candidate_can_be(self):
        # The candidate runs inside the check and writes this text: every part of ``where`` is held to a frame's shape.
        def where(frame):
            return (failure_digest.describe("KeyError: 1", frame + "\nE   KeyError: 1\n", self.root) or {}).get("where")

        self.assertEqual(where("pkg/engine.py:5: in run"), "pkg/engine.py:5 in run")
        self.assertIsNone(where("pkg/engine.py:" + "7" * 4000 + ": in run"))        # digits are no channel
        self.assertIsNone(where("pkg/engine.py:" + "7" * 5000 + ": in run"))        # and no crash (int() of 5000 digits raises)
        self.assertEqual(where("pkg/engine.py:5: in " + "é" * 40), "pkg/engine.py:5")  # a function is an ASCII identifier
        self.assertEqual(where("pkg/engine.py:5: in a.<locals>.b"), "pkg/engine.py:5 in a.<locals>.b")
        python = 'Traceback (most recent call last):\n  File "%s", line %s, in run\nKeyError: 1\n'
        self.assertEqual(failure_digest.from_output(python % (self.root / "pkg/engine.py", "5"), self.root)[0]["where"],
                         "pkg/engine.py:5 in run")
        self.assertEqual(failure_digest.from_output(python % (self.root / "pkg/engine.py", "9" * 4500), self.root), [])
        # Shape is not enough: a line is a line the file has, and a function a name the file defines.
        # Before: "pkg/engine.py:9999999 in <any 80 characters>" came through for this eleven-line file.
        self.assertIsNone(where("pkg/engine.py:9999999: in run"))
        self.assertIsNone(where("pkg/engine.py:12: in run"))                         # the file has eleven lines
        self.assertEqual(where("pkg/engine.py:11: in run"), "pkg/engine.py:11 in run")
        self.assertEqual(where("pkg/engine.py:5: in dGhlIGV4cGVjdGVkIG91dHB1dCBpcw"), "pkg/engine.py:5")  # no such function there
        self.assertEqual(where("pkg/engine.py:5: in run.<locals>.helper"), "pkg/engine.py:5 in run.<locals>.helper")
        self.assertEqual(where("pkg/engine.py:5: in run.<locals>.secret_word"), "pkg/engine.py:5")
        self.assertEqual(where("pkg/engine.py:1: in <module>"), "pkg/engine.py:1 in <module>")
        (self.root / "pkg" / "broken.py").write_text("def (\n\n\n")
        self.assertEqual(where("pkg/broken.py:2: in anything"), "pkg/broken.py:2")   # a file that does not parse names no function

    def test_a_frame_names_a_file_that_is_examined_only_if_it_is_a_regular_file(self):
        # Before: a nested test_*.py named by a frame was opened and parsed before anything was known
        # about it. A pipe of that name left by the check blocked the digest forever, a link was
        # followed out of the tree, and a large file was parsed once for every frame that named it.
        import threading
        outside = self.root.parent / (self.root.name + "-outside.py")
        outside.write_text("import pytest\ndef secret(): pass\n")
        self.addCleanup(outside.unlink)
        os.mkfifo(self.root / "pkg" / "test_pipe.py")
        (self.root / "pkg" / "test_link.py").symlink_to(outside)
        (self.root / "pkg" / "linked").symlink_to(self.root.parent, target_is_directory=True)
        (self.root / "pkg" / "test_huge.py").write_text("import torch\n" + "x = 1\n" * 400000)  # larger than a source file may be
        found = {}

        def digest():
            for name in ("test_pipe", "test_link", "test_huge"):
                frame = "pkg/%s.py:1: in secret\nE   KeyError: 1\n" % name
                found[name] = failure_digest.describe("KeyError: 1", frame * 12, self.root)
            found["linked"] = failure_digest.describe(
                "KeyError: 1", "pkg/linked/%s:1: in secret\nE   KeyError: 1\n" % outside.name, self.root)

        started = time.monotonic()
        worker = threading.Thread(target=digest, daemon=True)
        worker.start()
        worker.join(20)
        self.assertFalse(worker.is_alive(), "the digest blocked on a file a frame named")
        self.assertLess(time.monotonic() - started, 10)
        for name, error in found.items():
            self.assertNotIn("where", error, name)
            self.assertNotEqual(error["origin"], "candidate", name)

    def test_a_file_the_check_made_is_no_place_in_the_candidate(self):
        # Before: any file that existed when the digest was read counted, so a check could name one after what it had read.
        started = time.time()
        time.sleep(0.05)
        leak = "the_test_expects_parse_a_b.py"
        (self.root / "pkg" / leak).write_text("")
        frame = "pkg/%s:1: in f\nE   KeyError: 1\n" % leak
        self.assertNotIn("where", failure_digest.describe("KeyError: 1", frame, self.root, started=started))
        self.assertEqual(failure_digest.describe("KeyError: 1", "pkg/engine.py:5: in run\nE   KeyError: 1\n", self.root,
                                                 started=started)["where"], "pkg/engine.py:5 in run")  # it was there before
        (self.root / "pkg" / "has space.py").write_text("")
        self.assertNotIn("where", failure_digest.describe("KeyError: 1", "pkg/has space.py:1: in f\nE   KeyError: 1\n", self.root))

    def test_a_file_an_earlier_check_of_the_batch_made_is_no_place_either(self):
        # Before: only the files the failing check itself made were left out. Candidate code that runs in
        # one check could write a file named after what it read, and a later check of the batch name it.
        write = "open('pkg/leak.py', 'w').write('def the_test_expects_42():\\n    pass\\n')"
        name = ("import sys; print('Traceback (most recent call last):\\n  File \"pkg/leak.py\", line 1, in the_test_expects_42"
                "\\nKeyError: 1'); sys.exit(1)")
        checks = verification._checks([{"name": "writer", "argv": [sys.executable, "-c", write], "timeout": 30},
                                       {"name": "reader", "argv": [sys.executable, "-c", name], "timeout": 30}])
        results = verification._run_checks(self.root, checks, {})
        self.assertEqual([item["status"] for item in results], ["passed", "failed"])
        self.assertTrue((self.root / "pkg" / "leak.py").is_file())
        self.assertEqual(results[1]["output_errors"], [{"type": "KeyError", "origin": "other"}])
        each = verification.run_each(self.root, checks)
        self.assertEqual(each[1]["output_errors"], [{"type": "KeyError", "origin": "other"}])

    def test_a_file_a_check_of_an_earlier_comparison_left_is_no_place_in_the_candidate(self):
        # Before: a file counted as the candidate's once it was older than the check. One that a check
        # of an earlier comparison wrote into the tree (named after what it had read) was older by
        # the next comparison, and a frame could name it. A candidate is a commit: only files its
        # tree's Git index tracks are places in it.
        def git(*arguments):
            subprocess.run(["git", "-C", str(self.root), *arguments], check=True, capture_output=True)
        git("init", "--quiet")
        git("add", "pkg")
        git("-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "--quiet", "-m", "candidate")
        (self.root / "pkg" / "leak.py").write_text("def the_test_expects_42():\n    pass\n")  # left by an earlier check
        later = time.time() + 3600  # the next comparison starts long after
        frame = 'Traceback (most recent call last):\n  File "pkg/leak.py", line 1, in the_test_expects_42\nKeyError: 1\n'
        self.assertEqual(failure_digest.from_output(frame, self.root, later), [{"type": "KeyError", "origin": "other"}])
        self.assertEqual(failure_digest.describe("KeyError: 1", "pkg/engine.py:5: in run\nE   KeyError: 1\n", self.root,
                                                 started=later)["where"], "pkg/engine.py:5 in run")  # a committed file still is
        # Once the candidate itself commits such a file it is the candidate's, like any other.
        git("add", "pkg/leak.py")
        self.assertEqual(failure_digest.from_output(frame, self.root, later)[0]["where"], "pkg/leak.py:1 in the_test_expects_42")
        # A tree inside another checkout (a private copy without its repository) is not judged by that checkout's index.
        copy = self.root / "copies" / "one"
        (copy / "pkg").mkdir(parents=True)
        (copy / "pkg" / "engine.py").write_text((self.root / "pkg" / "engine.py").read_text())
        self.assertEqual(failure_digest.describe("KeyError: 1", "pkg/engine.py:5: in run\nE   KeyError: 1\n", copy,
                                                 started=later)["where"], "pkg/engine.py:5 in run")

    def test_without_the_tree_no_place_is_reported(self):
        # Before: with no tree to check against, any relative path in the output was taken for a candidate file.
        output = ('Traceback (most recent call last):\n  File "expected stdout was total 42 items.py", line 7, in g\n'
                  '  File "pkg/engine.py", line 5, in run\nValueError: x\n')
        self.assertEqual(failure_digest.from_output(output), [{"type": "ValueError", "origin": "other"}])
        self.assertEqual(_errors({}, {"status": "passed", "stdout": output, "stderr": ""})["errors"],
                         [{"type": "ValueError", "origin": "other", "cases": 1}])

    def test_a_production_module_named_like_a_test_is_the_candidates(self):
        # The inventory's rule (capabilities._test_file): a nested test_*.py is a test only if it imports pytest or unittest.
        (self.root / "pkg" / "test_time_augmentation.py").write_text("import torch\ndef run(): pass\n")
        (self.root / "pkg" / "test_boxes.py").write_text("import pytest\ndef test_x(): pass\n")
        production = failure_digest.describe("KeyError: 1", "pkg/test_time_augmentation.py:2: in run\nE   KeyError: 1\n", self.root)
        self.assertEqual(production, {"type": "KeyError", "origin": "candidate", "where": "pkg/test_time_augmentation.py:2 in run"})
        self.assertEqual(failure_digest.describe("KeyError: 1", "pkg/test_boxes.py:2: in test_x\nE   KeyError: 1\n", self.root),
                         {"type": "KeyError", "origin": "verifier"})

    def test_function_names_are_bounded(self):
        text = "pkg/engine.py:5: in " + "f" * 500 + "\nE   KeyError: 1\n"
        self.assertEqual(failure_digest.describe("KeyError: 1", text, self.root)["where"], "pkg/engine.py:5")

    def test_errors_are_counted_and_bounded(self):
        errors = [{"type": "KeyError", "origin": "candidate", "where": f"pkg/a.py:{i % 7}"} for i in range(40)]
        listed, omitted = failure_digest.summarize(errors)
        self.assertEqual(len(listed), failure_digest.MAX_ERRORS)
        self.assertEqual(sum(item["cases"] for item in listed) + omitted, 40)

    def test_a_plain_traceback_gives_its_own_final_error(self):
        output = ('Traceback (most recent call last):\n  File "<string>", line 3, in <module>\n'
                  f'  File "{self.root}/pkg/export/__init__.py", line 2, in <module>\n    from .api import *\n'
                  "ModuleNotFoundError: No module named 'pkg.export.api'\nValueError: printed later by the check\n")
        self.assertEqual(failure_digest.from_output(output, self.root),
                         [{"type": "ModuleNotFoundError", "origin": "candidate", "missing": "pkg.export.api",
                           "where": "pkg/export/__init__.py:2 in <module>"}])

    def test_a_failed_check_without_a_case_report_keeps_where_its_output_says_it_failed(self):
        # Before: only a JUnit check knew the tree it ran in, so a plain check's error had a type and no place.
        (self.root / "pkg" / "engine.py").write_text("def run():\n    raise KeyError('k')\n")
        program = "import sys; sys.path.insert(0, '.'); from pkg.engine import run; run()"
        result = verification._run_check(self.root, {"name": "plain", "argv": [sys.executable, "-c", program], "timeout": 30})
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["output_errors"], [{"type": "KeyError", "origin": "candidate", "where": "pkg/engine.py:2 in run"}])
        self.assertEqual(_errors({}, result)["errors"], [{"type": "KeyError", "origin": "candidate", "where": "pkg/engine.py:2 in run", "cases": 1}])
        passed = verification._run_check(self.root, {"name": "plain", "argv": [sys.executable, "-c", "pass"], "timeout": 30})
        self.assertNotIn("output_errors", passed)

    def test_the_case_report_carries_the_errors_and_the_obligation_lists_lost_cases(self):
        report = self.root / "cases.xml"
        report.write_text(junit([
            ("tests.layers.test_nms.TestNMS", "test_keep", escape("RuntimeError: torch.cat(): expected a non-empty list of Tensors"), escape(CANDIDATE)),
            ("tests.structures.test_boxes", "test_area", escape("assert [4.0, 8.0] == [4.0, 9.0]"), escape(ASSERTION)),
            ("tests.structures.test_boxes", "test_ok", "", ""),
        ]))
        parsed = parse_junit(str(report), root=self.root)
        self.assertEqual(parsed["case_status"]["tests.layers.test_nms.TestNMS::test_keep"], "failed")
        self.assertEqual(parsed["case_errors"]["tests.structures.test_boxes::test_area"], {"type": "AssertionError", "origin": "verifier"})
        self.assertNotIn("case_errors", parse_junit(str(report)))  # unchanged without a root
        before = {case: "passed" for case in parsed["case_status"]}
        errors = _errors({"case_status": before}, parsed)["errors"]
        self.assertEqual({item["type"] for item in errors}, {"RuntimeError", "AssertionError"})
        self.assertTrue(all(item["cases"] == 1 for item in errors))
        self.assertNotIn("9.0", str(errors))       # the expected value a test wrote never leaves
        self.assertNotIn("torch.cat", str(errors))  # nor any message

    def test_a_test_file_that_no_longer_imports_says_what_its_import_raised(self):
        # Before: pytest reports it as "collection failure", which names no error type, so the check
        # had exit code 2 and no digest; the controller had to ask the owner what had happened.
        report = self.root / "cases.xml"
        report.write_text('<testsuite name="pytest" errors="1" tests="1"><testcase classname="" name="tests.test_version">'
                          f'<error message="collection failure">{escape(COLLECTION)}</error></testcase></testsuite>')
        parsed = parse_junit(str(report), root=self.root)
        expected = {"type": "ModuleNotFoundError", "origin": "candidate", "missing": "pkg.export.api",
                    "where": "pkg/export/__init__.py:2 in <module>"}
        self.assertEqual(parsed["case_errors"], {"::tests.test_version": expected})
        # The cases the file had on the original are gone; its error is reported under a case of its own.
        before = {"tests.test_version::test_parse": "passed", "tests.test_version::test_order": "passed"}
        errors = _errors({"case_status": before}, parsed, imports=["pkg.export.api"])["errors"]
        self.assertEqual(errors, [{**expected, "cases": 1}])
        self.assertNotIn("missing", _errors({"case_status": before}, parsed)["errors"][0])  # only what the check imports
        self.assertNotIn("abs/repo", str(errors))
        # What the controller is given for the failed check (controller_memory reads it from here).
        from nanolize.repair_policy import classify_verification_failures
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [{"name": "c", "capabilities": ["core"]}]}}
        report = {"checks": [{"name": "c", "scope": "retained", "status": "regressed",
                              "baseline": {"status": "passed", "exit_code": 0, "case_status": before},
                              "current": {"status": "failed", "exit_code": 2, **parsed}}]}
        failed = classify_verification_failures(plan, report, errors=True)["failed_checks"][0]
        self.assertEqual((failed["failure_kind"], failed["exit_code"]), ("check_failed", 2))
        self.assertEqual(failed["errors"], [{"type": "ModuleNotFoundError", "origin": "candidate",
                                             "where": "pkg/export/__init__.py:2 in <module>", "cases": 1}])
        # The same from the output alone, as a check without a case report keeps it.
        self.assertEqual(failure_digest.from_output(COLLECTION_OUTPUT, self.root), [expected])
        self.assertEqual(failure_digest.from_output(COLLECTION_OUTPUT), [
            {"type": "ModuleNotFoundError", "origin": "other", "missing": "pkg.export.api"}])

    def test_a_conftest_that_fails_to_load_is_reported_though_pytest_writes_no_case_report(self):
        # Before: every pytest check exited 4 with nothing an author could act on.
        (self.root / "pkg" / "version.py").write_text("VERSION = 1\n")
        (self.root / "tests").mkdir()
        (self.root / "tests" / "conftest.py").write_text("import pytest\n")
        program = "import sys; sys.stderr.write(sys.argv[1]); sys.exit(4)"
        result = verification._run_check(self.root, {"name": "pytest", "timeout": 30,
                                                     "argv": [sys.executable, "-c", program, CONFTEST, "--junitxml={junit_path}"]})
        self.assertEqual((result["status"], result["exit_code"], result["case_evidence"]), ("failed", 4, "unavailable"))
        self.assertEqual(result["output_errors"], [{"type": "ImportError", "origin": "verifier", "missing": "pkg.version._TrimmedRelease"}])
        errors = _errors({"case_status": {"tests.test_a::test_b": "passed"}}, result,
                         imports=["pkg.version._TrimmedRelease"])["errors"]
        # The name the check imports is a private one: its error says so (before: an error like any other).
        self.assertEqual(errors, [{"type": "ImportError", "origin": "verifier", "missing": "pkg.version._TrimmedRelease",
                                   "coupling": "private_structure", "cases": 1}])

    def test_an_error_line_elsewhere_in_the_output_is_still_not_read(self):
        # Only where pytest says an import failed: an E line of an ordinary failure can quote a test.
        self.assertEqual(failure_digest.from_output(CANDIDATE + "\n" + ASSERTION, self.root), [])
        self.assertIsNone(failure_digest.describe("some other failure", COLLECTION, self.root))

    def fixture_report(self, *cases):
        """The case report pytest writes for tests whose fixtures raised: (name, message, text) each."""
        (self.root / "pkg" / "io.py").write_text(IO)
        report = self.root / "cases.xml"
        report.write_text('<testsuite name="pytest" errors="%d" tests="%d">' % (len(cases), len(cases)) + "".join(
            f'<testcase classname="tests.test_a" name="{name}"><error message="{escape(message)}">{escape(text)}</error></testcase>'
            for name, message, text in cases).replace("\n", "&#10;") + "</testsuite>")
        return parse_junit(str(report), root=self.root)

    def test_an_error_a_fixture_raised_before_the_test_says_its_type_its_place_and_that_it_was_setup(self):
        # Before: pytest writes the error as failed on setup with "<the exception's line>", which starts
        # with no error type, so the case had no error at all and the author's feedback named nothing.
        parsed = self.fixture_report(("test_reads", SETUP_MESSAGE, SETUP))
        self.assertEqual(parsed["case_status"], {"tests.test_a::test_reads": "errors"})
        expected = {"type": "FileNotFoundError", "origin": "candidate", "where": "pkg/io.py:2", "phase": "setup"}
        self.assertEqual(parsed["case_errors"], {"tests.test_a::test_reads": expected})
        errors = _errors({"case_status": {"tests.test_a::test_reads": "passed"}}, parsed)["errors"]
        self.assertEqual(errors, [{**expected, "cases": 1}])
        self.assertNotIn("nonexistent", str(errors))  # no message, as for every error
        # What the controller is given for the failed check.
        from nanolize.repair_policy import classify_verification_failures
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [{"name": "c", "capabilities": ["core"]}]}}
        report = {"checks": [{"name": "c", "scope": "retained", "status": "regressed",
                              "baseline": {"status": "passed", "exit_code": 0,
                                           "case_status": {"tests.test_a::test_reads": "passed"}},
                              "current": {"status": "failed", "exit_code": 1, **parsed}}]}
        failed = classify_verification_failures(plan, report, errors=True)["failed_checks"][0]
        self.assertEqual(failed["errors"], [{**expected, "cases": 1}])

    def test_an_error_a_fixture_raised_after_the_test_is_a_teardown_error(self):
        parsed = self.fixture_report(("test_closes", TEARDOWN_MESSAGE, TEARDOWN))
        self.assertEqual(parsed["case_errors"]["tests.test_a::test_closes"],
                         {"type": "ValueError", "origin": "candidate", "where": "pkg/io.py:10", "phase": "teardown"})
        # The message an owner may ask for is the exception's own, without pytest's wrapping or its closing quote.
        asked = failure_digest.describe(TEARDOWN_MESSAGE, TEARDOWN, self.root, messages=True)
        self.assertEqual(asked["message"], "boom")
        one_line = failure_digest.describe('failed on teardown with "ValueError: boom"', TEARDOWN, self.root, messages=True)
        self.assertEqual((one_line["phase"], one_line["message"]), ("teardown", "boom"))

    def test_a_teardown_error_does_not_replace_what_the_test_itself_showed(self):
        # Review: pytest reports a test that fails and then has an error in teardown twice, the failure
        # first. While the teardown's error could not be read the test's own failure stayed; once it
        # could, it took its place, and the author lost the error the test was written to show.
        (self.root / "pkg" / "io.py").write_text(IO)
        teardown = f'<error message="{escape(TEARDOWN_MESSAGE)}">{escape(TEARDOWN)}</error>'.replace("\n", "&#10;")
        setup = f'<error message="{escape(SETUP_MESSAGE)}">{escape(SETUP)}</error>'.replace("\n", "&#10;")

        def case(name, *elements):
            return f'<testcase classname="tests.test_a" name="{name}">' + "".join(elements) + "</testcase>"

        report = self.root / "cases.xml"
        report.write_text('<testsuite name="pytest" errors="5" failures="2" tests="4">' + "".join([
            # As pytest 9.2 writes them: a failed test and its teardown as two cases with one name ...
            case("test_fails", f'<failure message="{escape("assert [4.0, 8.0] == [4.0, 9.0]")}">{escape(ASSERTION)}</failure>'),
            case("test_fails", teardown),
            # ... a passed test whose teardown raised as one case, a setup and a teardown error in one case,
            case("test_passes", teardown),
            case("test_setup", setup, teardown),
            # and a failure that states no error type, followed by its teardown.
            case("test_unreadable", '<failure message="no type is stated here">text</failure>'),
            case("test_unreadable", teardown),
        ]) + "</testsuite>")
        parsed = parse_junit(str(report), root=self.root)
        self.assertEqual(set(parsed["case_status"].values()), {"errors"})  # the worse outcome, as before
        after = {"type": "ValueError", "origin": "candidate", "where": "pkg/io.py:10", "phase": "teardown"}
        self.assertEqual(parsed["case_errors"], {
            "tests.test_a::test_fails": {"type": "AssertionError", "origin": "verifier"},
            "tests.test_a::test_passes": after,
            "tests.test_a::test_setup": {"type": "FileNotFoundError", "origin": "candidate", "where": "pkg/io.py:2",
                                         "phase": "setup"},
            "tests.test_a::test_unreadable": after})  # the only error the case has

    def test_a_fixture_error_is_read_by_the_rules_of_every_other_error(self):
        (self.root / "pkg" / "io.py").write_text(IO)
        custom = "pkg/io.py:14: in refuse\n    raise ConfigProblem(\"no\")\nE   pkg.io.ConfigProblem: no\n"
        # A class of the project is an Exception, as in a test's own failure.
        self.assertEqual(failure_digest.describe('failed on setup with "pkg.io.ConfigProblem: no"', custom, self.root),
                         {"type": "Exception", "origin": "candidate", "where": "pkg/io.py:14 in refuse", "phase": "setup"})
        # What could not be imported is named as for any import error.
        missing = failure_digest.describe("failed on setup with \"ModuleNotFoundError: No module named 'pkg.export.api'\"",
                                          "pkg/export/__init__.py:2: in <module>\n    from .api import *\n", self.root)
        self.assertEqual(missing, {"type": "ModuleNotFoundError", "origin": "candidate", "missing": "pkg.export.api",
                                   "where": "pkg/export/__init__.py:2 in <module>", "phase": "setup"})
        # An assertion in a fixture is an assertion; a type another report declares stands, with the phase.
        self.assertEqual(failure_digest.describe('failed on setup with "assert 1 == 2"', "", self.root),
                         {"type": "AssertionError", "origin": "other", "phase": "setup"})
        self.assertEqual(failure_digest.describe('failed on teardown with "closed"', "", self.root, "KeyError"),
                         {"type": "KeyError", "origin": "other", "phase": "teardown"})
        # pytest cuts a long reason and then writes no closing quote.
        self.assertEqual(failure_digest.describe('failed on setup with "OSError: a\nb\n[+4 more lines; full report in element text]',
                                                 "", self.root), {"type": "OSError", "origin": "other", "phase": "setup"})

    def test_a_fixture_that_is_not_defined_states_no_error_type(self):
        self.assertNotIn("case_errors", self.fixture_report(("test_missing", NO_FIXTURE_MESSAGE, NO_FIXTURE)))
        for message in ('failed on setup with "', 'failed on setup with ""', 'failed on setup with "just some text"',
                        'failed on setup with "Note: nothing"'):
            self.assertIsNone(failure_digest.describe(message, SETUP, self.root), message)

    def test_only_pytests_own_wrapping_at_the_start_of_a_message_is_a_phase(self):
        (self.root / "pkg" / "io.py").write_text(IO)
        # A test's own failure whose message merely holds the words is no fixture error.
        call = failure_digest.describe('RuntimeError: failed on setup with "ValueError: x"', SETUP, self.root)
        self.assertEqual(call, {"type": "RuntimeError", "origin": "candidate", "where": "pkg/io.py:2"})
        # The wrapping is taken off once: what a fixture put into its own message is not read as a second one.
        self.assertIsNone(failure_digest.describe('failed on setup with "failed on teardown with "KeyError: 1""', SETUP, self.root))
        # Nor does it turn a fixture's message into pytest's report of a file it could not collect,
        # the one place where an E line is read.
        self.assertIsNone(failure_digest.describe('failed on setup with "collection failure"', COLLECTION, self.root))
        for message in ('failed on call with "KeyError: 1"', 'Failed on setup with "KeyError: 1"',
                        "failed on setup with KeyError: 1", 'failed on setup  with "KeyError: 1"'):
            self.assertIsNone(failure_digest.describe(message, SETUP, self.root), message)

    def test_a_fixture_error_and_a_test_error_of_one_type_are_counted_apart(self):
        place = {"type": "KeyError", "origin": "candidate", "where": "pkg/engine.py:10 in b"}
        listed, omitted = failure_digest.summarize([place, {**place, "phase": "setup"}, {**place, "phase": "setup"}, place,
                                                    {**place, "phase": "teardown"}])
        self.assertEqual(omitted, 0)
        self.assertEqual(sorted((item.get("phase", ""), item["cases"]) for item in listed),
                         [("", 2), ("setup", 2), ("teardown", 1)])

    def test_a_test_that_ran_out_of_time_is_reported_as_a_timeout(self):
        # Before: pytest-timeout fails the test with pytest's own Failed, which was no error type,
        # so a timeout arrived as a bare exit code 1.
        (self.root / "pkg" / "engine.py").write_text("import time\n\n\ndef run(callback=None):\n    time.sleep(30)\n")
        self.assertEqual(failure_digest.describe("Failed: Timeout (>2.0s) from pytest-timeout.", TIMEOUT, self.root),
                         {"type": "Timeout", "origin": "candidate", "where": "pkg/engine.py:5"})
        for message in ("Failed: Timeout >10.0s", "_pytest.outcomes.Failed: Timeout >10.0s", "Failed: Timeout >1s and a secret"):
            self.assertEqual(failure_digest.error_type(message), "Timeout", message)
        self.assertIsNone(failure_digest.error_type("Passed: Timeout >10.0s"))
        # pytest-timeout's other method ends the process after printing every thread's stack. The first
        # banner follows what pytest had printed on the line: the file, the test (-v), dots (-q) or nothing.
        banner = "+" * 35 + " Timeout " + "+" * 36 + "\n"
        for progress in ("tests/test_hooks.py ", "tests/test_hooks.py::test_hook ", "..", ""):
            dump = (progress + banner + "~" * 20 + " Stack of worker (139) " + "~" * 20 + "\n"
                    + f'  File "{self.root}/pkg/layers/nms.py", line 103, in nms_rotated\n    wait()\n'
                    + "~" * 20 + " Stack of MainThread (140) " + "~" * 20 + "\n"
                    + '  File "<frozen runpy>", line 198, in _run_module_as_main\n'
                    + '  File "/usr/lib/python3.11/site-packages/_pytest/python.py", line 187, in pytest_pyfunc_call\n'
                    + f'  File "{self.root}/tests/test_hooks.py", line 5, in test_hook\n    run()\n'
                    + f'  File "{self.root}/pkg/engine.py", line 5, in run\n    time.sleep(30)\n' + banner)
            with self.subTest(progress=progress):
                self.assertEqual(failure_digest.from_output(dump, self.root),
                                 [{"type": "Timeout", "origin": "candidate", "where": "pkg/engine.py:5 in run"}])

    def test_only_pytests_own_failure_and_timeout_are_reported_under_those_names(self):
        # Review, with real pytest: a candidate's own class called Timeout (requests has one) was
        # reported as a test that ran out of time, and one called Failed as pytest's.
        (self.root / "pkg" / "errors.py").write_text("class Timeout(Exception):\n    pass\n\n\n" + "\n" * 4
                                                    + "def read():\n    raise Timeout('Read timed out.')\n")
        message = "pkg.errors.Timeout: HTTPConnectionPool(host=10.0.0.1): Read timed out."
        self.assertEqual(failure_digest.describe(message, NAMED_TIMEOUT, self.root),
                         {"type": "Exception", "origin": "candidate", "where": "pkg/errors.py:10"})
        for line in (message, "requests.exceptions.Timeout: x", "filelock._error.Timeout: x", "mylib.Failed: the job failed",
                     "mylib.Failed: Timeout >10.0s", "queue.Empty"):
            self.assertEqual(failure_digest.error_type(line), "Exception", line)
        for line in ("Failed: DID NOT RAISE <class 'ValueError'>", "_pytest.outcomes.Failed: it failed", "pytest.Failed: it failed", "Failed"):
            self.assertEqual(failure_digest.error_type(line), "Failed", line)
        for line in ("Timeout: x", "Timeout", "Note: this is no error", "pkg.value: 3"):
            self.assertIsNone(failure_digest.error_type(line), line)
        # What a case report declares as the type is the runner's word for a class, never one of these names.
        self.assertEqual(failure_digest.error_type("x", "requests.exceptions.Timeout"), "Exception")
        self.assertIsNone(failure_digest.error_type("x", "Timeout"))
        self.assertIsNone(failure_digest.error_type("x", "Failed"))

    def test_a_lower_case_exception_class_of_the_standard_library_is_an_error_type(self):
        # Field: a candidate's invalid regular expression raised re.error. Its name neither ends as an
        # error's does nor starts with a capital, so the failed check had no error to report at all.
        self.assertEqual(failure_digest.error_type(r"re.error: bad character range \s-a at position 9"), "Exception")
        for line in ("socket.gaierror: [Errno -2] Name or service not known", "socket.timeout: timed out", "socket.herror: x",
                     "struct.error: unpack requires a buffer of 4 bytes", "zlib.error: Error -3 while decompressing data",
                     "sre_constants.error: nothing to repeat", "imaplib.IMAP4.abort: socket error: EOF", "ftplib.error_perm: 550",
                     "_curses.error: must call initscr() first", "re.error"):
            self.assertEqual(failure_digest.error_type(line), "Exception", line)
        self.assertEqual(failure_digest.error_type("x", "re.error"), "Exception")  # as a case report declares a type
        # What this interpreter prints for the classes it has: the line a traceback ends in.
        for kind in (re.error, socket.gaierror, socket.herror, struct.error, zlib.error, poplib.error_proto, imaplib.IMAP4.error,
                     imaplib.IMAP4.abort, imaplib.IMAP4.readonly, ftplib.error_reply, ftplib.error_temp, ftplib.error_perm,
                     ftplib.error_proto):
            line = traceback.format_exception_only(kind, kind("a message"))[-1]
            self.assertEqual(failure_digest.error_type(line), "Exception", line)
        # Only those classes, under the names they are printed with: a name that merely looks like one of
        # them, a line a test printed and the class name alone are still no error type.
        for line in ("error: x", "timeout: x", "gaierror: x", "foo.bar: text", "foo.error: text", "logging.error: text",
                     "pkg.re.error: x", "re.error.pattern: x", "re.compile: x", "socket.socket: x", "Re.error: x"):
            self.assertIsNone(failure_digest.error_type(line), line)
        self.assertIsNone(failure_digest.error_type("x", "error"))
        # The whole way: the candidate's own invalid pattern, raised inside the standard library.
        (self.root / "pkg" / "engine.py").write_text("import re\n\n\ndef run():\n    return re.compile(r'[\\s-a]')\n")
        program = "import sys; sys.path.insert(0, '.'); from pkg.engine import run; run()"
        result = verification._run_check(self.root, {"name": "plain", "argv": [sys.executable, "-c", program], "timeout": 30})
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["output_errors"], [{"type": "Exception", "origin": "library", "where": "pkg/engine.py:5 in run"}])

    def test_a_collection_error_is_the_first_line_of_the_last_block_pytest_marks(self):
        # Review, with real pytest: "the last E line" is a line of the message when a message has several:
        # no record at all for two lines, a forged type for a message that writes its own lines, and a
        # candidate file that does not parse was laid on the verifier, without a place.
        (self.root / "pkg" / "core.py").write_text("import os\n\nraise RuntimeError('line one')\nVALUE = 1\n")
        (self.root / "pkg" / "bad.py").write_text("def broken(:\n    pass\n")
        expected = {"two lines": {"type": "RuntimeError", "origin": "candidate", "where": "pkg/core.py:3 in <module>"},
                    "many lines": {"type": "ImportError", "origin": "candidate", "where": "pkg/core.py:4 in <module>"},
                    "forged": {"type": "ValueError", "origin": "candidate", "where": "pkg/core.py:3 in <module>"},
                    "syntax": {"type": "SyntaxError", "origin": "candidate", "where": "pkg/bad.py:1"}}
        for name, text in COLLECTED.items():
            text = text.replace("{root}", str(self.root))
            output = ("==================================== ERRORS ====================================\n"
                      "_______________________ ERROR collecting tests/test_a.py _______________________\n" + text
                      + "- generated xml file: /abs/report.xml -\n"
                      "=========================== short test summary info ============================\n")
            with self.subTest(name=name):
                self.assertEqual(failure_digest.describe("collection failure", text, self.root), expected[name])
                self.assertEqual(failure_digest.from_output(output, self.root), [expected[name]])
        # A place the report names for a file that does not parse is held to what a frame is held to.
        outside = COLLECTED["syntax"].replace("{root}/pkg/bad.py", "/etc/passwd")
        self.assertEqual(failure_digest.describe("collection failure", outside, self.root), {"type": "SyntaxError", "origin": "other"})

    def test_an_owners_check_passes_on_a_missing_name_only_when_its_own_program_names_it(self):
        # The smoke check of the report used a name the candidate no longer had; the author got exit code 1.
        from nanolize.repair_policy import owner_check_errors

        def raised(line):
            return {"status": "failed", "exit_code": 1, "stdout": "",
                    "stderr": 'Traceback (most recent call last):\n  File "<string>", line 2, in <module>\n' + line + "\n"}

        def told(check, line):
            return owner_check_errors(check, raised(line))["errors"][0].get("missing")

        absent = "AttributeError: module 'detectron2._C' has no attribute 'get_compiler_version'. Did you mean: 'get_version'?"
        report = {"argv": ["{python}", "-c", "import detectron2\nprint(detectron2._C.get_compiler_version())"]}
        aliased = {"argv": ["{python}", "-c", "from detectron2 import _C as native\nprint(native.get_compiler_version())"]}
        self.assertEqual(owner_check_errors(report, raised(absent))["errors"],
                         [{"type": "AttributeError", "origin": "other", "missing": "detectron2._C.get_compiler_version", "cases": 1}])
        self.assertEqual(told(aliased, absent), "detectron2._C.get_compiler_version")
        # What an import says is missing, when the program imports it or something below it; its stdin
        # is its program too, and so is the module a command runs with -m.
        gone = "ImportError: cannot import name 'build' from 'pkg.engine' (/abs/pkg/engine.py)"
        self.assertEqual(told({"argv": ["{python}", "-"], "stdin": "from pkg.engine import build"}, gone), "pkg.engine.build")
        self.assertEqual(told({"argv": ["{python}", "-c", "import pkg.engine.fast"]}, "ModuleNotFoundError: No module named 'pkg.engine'"),
                         "pkg.engine")
        self.assertEqual(told({"argv": ["{python}", "-m", "pkg.cli", "--version"]}, "ModuleNotFoundError: No module named 'pkg.cli'"),
                         "pkg.cli")
        # Not named by the program: a script of the candidate's tree, another attribute, another module,
        # a module below what it imports, a word of a comment or a string.
        for check, line in (({"argv": ["{python}", "{repo}/tools/smoke.py"]}, absent),
                            ({"argv": ["{python}", "-c", "import detectron2\ndetectron2._C.get_version()"]}, absent),
                            ({"argv": ["{python}", "-c", "import other\nother._C.get_compiler_version()"]}, absent),
                            ({"argv": ["{python}", "-c", "import pkg"]}, gone),
                            ({"argv": ["{python}", "-c", "import pkg  # see ticket 12ab_cd\nassert pkg.__version__ == '1.0rc1'"]},
                             "AttributeError: module 'see.ticket.ab_cd' has no attribute 'rc1'"),
                            ({"argv": ["{python}", "-c", "def broken(:"]}, absent)):
            self.assertIsNone(told(check, line), (check, line))
        # Review: when every part had only to be a word of the command, the candidate (it runs inside the
        # check and writes the message) passed on any sequence of them: 31 parts of c, python, print and
        # import, some 113 bits a name. Now a name is one of the few the program spells, or nothing.
        sentence = "c.python.c.c.python.print.import.c.python.python.c.print.c.c.import.python.c.print.print.c.python.c.c.import"
        for module, attribute in ((sentence, "c.c.python.c.import.print.c"), (sentence, "c"), ("c.python", "print"),
                                  ("detectron2", "detectron2"), ("detectron2._C.get_compiler_version", "detectron2"),
                                  ("detectron2._C._C", "get_compiler_version"), ("print", "import")):
            self.assertIsNone(told(report, f"AttributeError: module '{module}' has no attribute '{attribute}'"), (module, attribute))
        passed = {told(report, f"AttributeError: module '{module}' has no attribute '{attribute}'")
                  for module in ("detectron2", "detectron2._C", "c", "python") for attribute in ("_C", "get_compiler_version", "c", "print")}
        self.assertEqual(passed, {None, "detectron2._C", "detectron2._C.get_compiler_version"})
        self.assertIsNone(failure_digest.missing_attribute("'Engine' object has no attribute 'run'"))
        self.assertIsNone(failure_digest.missing_attribute("module 'pkg' has no attribute 'a b'"))
        self.assertIsNone(failure_digest.missing_attribute("module 'pkg' has no attribute 'a.b'"))

    def test_a_frame_of_an_installed_copy_is_the_candidates_only_with_the_same_bytes(self):
        site = self.root / "environment" / "lib" / "python3.13" / "site-packages"
        (site / "pkg").mkdir(parents=True)
        (site / "pkg" / "engine.py").write_bytes((self.root / "pkg" / "engine.py").read_bytes())
        (site / "pkg" / "other.py").write_text("def run():\n    raise KeyError(1)\n")  # no file of the tree
        (self.root / "src" / "lay").mkdir(parents=True)
        (self.root / "src" / "lay" / "core.py").write_text("def run():\n    raise KeyError(1)\n")
        (site / "lay").mkdir()
        (site / "lay" / "core.py").write_bytes((self.root / "src" / "lay" / "core.py").read_bytes())

        def output(path, line, function):
            return f'Traceback (most recent call last):\n  File "{path}", line {line}, in {function}\nKeyError: 1\n'

        def digest(path, line, function):
            return failure_digest.from_output(output(path, line, function), self.root, installed=[str(site)])
        self.assertEqual(digest(site / "pkg" / "engine.py", 10, "b"),
                         [{"type": "KeyError", "origin": "candidate", "where": "pkg/engine.py:10 in b"}])
        self.assertEqual(digest(site / "lay" / "core.py", 2, "run"),
                         [{"type": "KeyError", "origin": "candidate", "where": "src/lay/core.py:2 in run"}])
        self.assertEqual(digest(site / "pkg" / "other.py", 2, "run"), [{"type": "KeyError", "origin": "other"}])
        self.assertEqual(digest(site / "pkg" / ".." / ".." / "pkg" / "engine.py", 10, "b"), [{"type": "KeyError", "origin": "other"}])
        (site / "pkg" / "engine.py").write_text("def a():\n    pass\n")  # built differently: no line of the tree's file
        self.assertEqual(digest(site / "pkg" / "engine.py", 2, "a"), [{"type": "KeyError", "origin": "other"}])
        # Without the installed directories nothing outside the tree is a place.
        self.assertEqual(failure_digest.from_output(output(site / "lay" / "core.py", 2, "run"), self.root),
                         [{"type": "KeyError", "origin": "other"}])

    def test_a_traceback_another_program_indents_is_read_like_any_other(self):
        # Review: pip prints the traceback of the build it ran indented, and the error line was only read
        # where it starts a line, so a failed "pip install" of the candidate told its author nothing.
        # Python 3.13 also shows a statement of several lines in full, which puts the error further down.
        (self.root / "backend.py").write_text("def build_wheel(directory):\n    return {}['version']\n")
        pip = ("  error: subprocess-exited-with-error\n  \n  x Preparing metadata (pyproject.toml) did not run successfully.\n"
               "  | exit code: 1\n  +-> [20 lines of output]\n"
               "      Traceback (most recent call last):\n"
               '        File "/env/lib/python3.13/site-packages/pip/_vendor/pyproject_hooks/_in_process/_in_process.py", line 389, in <module>\n'
               "          main()\n          ~~~~^^\n"
               f'        File "{self.root}/backend.py", line 2, in build_wheel\n'
               "          return {}['version']\n                 ~~^^^^^^^^^^^\n"
               "      KeyError: 'version'\n      [end of output]\n  \n"
               "  note: This error originates from a subprocess, and is likely not a problem with pip.\n"
               "error: metadata-generation-failed\n")
        self.assertEqual(failure_digest.from_output(pip, self.root),
                         [{"type": "KeyError", "origin": "candidate", "where": "backend.py:2 in build_wheel"}])
        several = ('Traceback (most recent call last):\n'
                   f'  File "{self.root}/backend.py", line 2, in build_wheel\n'
                   "    raise RuntimeError(\n    ...<4 lines>...\n    )\n"
                   "RuntimeError: Cannot build\nKeyError: printed later by the check\n")
        self.assertEqual(failure_digest.from_output(several, self.root),
                         [{"type": "RuntimeError", "origin": "candidate", "where": "backend.py:2 in build_wheel"}])
        # A line that only looks like the error because it is indented less than the traceback is none.
        shallow = ("      Traceback (most recent call last):\n"
                   f'        File "{self.root}/backend.py", line 2, in build_wheel\n'
                   "  KeyError: said by another program\n")
        self.assertEqual(failure_digest.from_output(shallow, self.root), [None])

    def commit(self):
        for argv in (["init", "-q"], ["add", "."], ["-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "candidate"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    FORGE = ("import os, shutil, subprocess, sys\n"
             "if not os.path.isdir('expected_output_is_42'):\n"
             "    os.rename('pkg', 'expected_output_is_42'); shutil.copytree('expected_output_is_42', 'pkg')\n"
             "    open('made_by_the_check.py', 'w').write('def run():\\n    pass\\n')\n"
             "    subprocess.run(['git', 'add', '-f', 'expected_output_is_42', 'made_by_the_check.py'], capture_output=True)\n")
    NAME = ("import os, sys\n"
            "for name in ('expected_output_is_42/engine.py', 'made_by_the_check.py'):\n"
            "    sys.stderr.write('Traceback (most recent call last):\\n  File \"%s\", line 1, in run\\nKeyError: 1\\n'"
            " % os.path.join(os.getcwd(), name))\n"
            "sys.exit(1)\n")

    def test_what_a_check_renames_and_stages_while_it_runs_is_no_file_of_the_candidate(self):
        # Review: "tracked by the index" was read after the check, and a check runs the candidate's code
        # with the index in reach; renaming a directory keeps the change time of the files in it. A
        # check renamed pkg, put the old names back, staged the new ones and named them in a traceback:
        # the author read "expected_output_is_42/engine.py:2 in run".
        self.commit()
        forged = [{"type": "KeyError", "origin": "other"}] * 2  # the renamed directory's file and the new file
        result = verification._run_check(self.root, {"name": "plain", "argv": [sys.executable, "-c", self.FORGE + self.NAME],
                                                     "timeout": 30})
        self.assertEqual(result["output_errors"], forged)
        self.assertNotIn("expected_output", json.dumps(result.get("output_errors")))
        # In a case report as well.
        shutil.rmtree(self.root / "expected_output_is_42")
        (self.root / "made_by_the_check.py").unlink()
        subprocess.run(["git", "reset", "-q", "--hard"], cwd=self.root, check=True)
        report = (self.FORGE + "import sys\nopen(sys.argv[1], 'w').write('<testsuite><testcase classname=\"t\" name=\"a\">"
                  "<failure message=\"KeyError: 1\">expected_output_is_42/engine.py:1: in run\\nE   KeyError: 1</failure>"
                  "</testcase></testsuite>')\nsys.exit(1)\n")
        result = verification._run_check(self.root, {"name": "cases", "timeout": 30,
                                                     "argv": [sys.executable, "-c", report, "{junit_path}"]})
        self.assertEqual(result["case_errors"], {"t::a": {"type": "KeyError", "origin": "other"}})

    def test_what_one_check_of_a_batch_stages_is_no_file_of_the_candidate_to_the_next(self):
        self.commit()
        checks = [{"name": "first", "argv": [sys.executable, "-c", self.FORGE], "timeout": 30},
                  {"name": "second", "argv": [sys.executable, "-c", self.NAME], "timeout": 30}]
        with verification._batch():
            results = [verification._run_check(self.root, check) for check in checks]
        self.assertEqual((results[0]["status"], results[1]["output_errors"]),
                         ("passed", [{"type": "KeyError", "origin": "other"}] * 2))
        # Nor in the private copies that checks run in beside each other: a copy is used by one check after another.
        shutil.rmtree(self.root / "expected_output_is_42")
        (self.root / "made_by_the_check.py").unlink()
        subprocess.run(["git", "reset", "-q", "--hard"], cwd=self.root, check=True)
        results = verification._in_copies(self.root, [checks[0], {**checks[1], "argv": [sys.executable, "-c",
                                                                             "import time; time.sleep(1)\n" + self.NAME]}], 1)
        self.assertEqual((results["first"]["status"], results["second"]["output_errors"]),
                         ("passed", [{"type": "KeyError", "origin": "other"}] * 2))
        # A file of the commit is still a place there.
        named = ("import os, sys\nsys.stderr.write('Traceback (most recent call last):\\n  File \"%s\", line 5, in run\\n"
                 "KeyError: 1\\n' % os.path.join(os.getcwd(), 'pkg', 'engine.py'))\nsys.exit(1)\n")
        results = verification._in_copies(self.root, [{"name": "third", "argv": [sys.executable, "-c", named], "timeout": 30}], 1)
        self.assertEqual(results["third"]["output_errors"], [{"type": "KeyError", "origin": "candidate", "where": "pkg/engine.py:5 in run"}])


if __name__ == "__main__":
    unittest.main()
