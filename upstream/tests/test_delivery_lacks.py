# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a delivery lacks against the original: the static record (delivery_lacks) and a job's result."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_execution as fixture
from nanolize import delivery_lacks, execution
from nanolize.job_tools import deliver


class Trees(unittest.TestCase):
    """Two commits of one small repository, built by the test: the original and what was delivered."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.git("init", "--quiet", "--initial-branch=main")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.test")

    def git(self, *arguments):
        return subprocess.check_output(["git", *arguments], cwd=self.root, text=True).strip()

    def commit(self, files):
        """A commit that holds exactly ``files`` ({path: text}); its id."""
        self.git("rm", "-r", "--quiet", "--ignore-unmatch", ".")
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.git("add", "-A")
        self.git("commit", "--quiet", "--allow-empty", "-m", "Tree")
        return self.git("rev-parse", "HEAD")

    def compare(self, original, delivered, selected=None, interface=(), carry=(), checks=(), left_out=(), source=None,
                **options):
        """The record for ``delivered`` ({path: text}) against ``original``: every Python file of the
        original outside tests/ is selected unless ``selected`` names the files. ``left_out``: the
        carried files that left with capabilities the selection leaves out, as a plan names them.
        ``source``: the plan's source inventory (what capabilities own and what every selection
        keeps), where the test gives one."""
        before, after = self.commit(original), self.commit(delivered)
        plan = {"git_head": before, **({"inventory": {name: {} for name in source}} if source is not None else {}),
                "selection": {"kept": ["core"], **({"carry_left_out": sorted(left_out)} if left_out else {}), "retained_files": sorted(
                    selected if selected is not None else [name for name in original if not name.startswith("tests/")])},
                "manifest": {"capabilities": [{"id": "core", "interface": list(interface)}], "carry": list(carry)},
                "checks": {"retained": list(checks)},
                "size_measurement": {"inventory": {name: {"tokens": len(text.split())} for name, text in original.items()}}}
        return delivery_lacks.compare(plan, self.root, after, **options)


PACKAGE = {"pkg/__init__.py": "from .api import run\n"}


class ComparisonTests(Trees):
    def test_a_delivery_that_keeps_every_file_and_name_lacks_nothing(self):
        files = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n"}
        found = self.compare(files, {**files, "pkg/api.py": "def run(value):\n    return value  # shorter\n"})
        self.assertEqual(found["status"], "computed")
        self.assertEqual({key: found[key] for key in delivery_lacks.LISTS}, {key: [] for key in delivery_lacks.LISTS})
        self.assertEqual(found["counts"], {key: 0 for key in delivery_lacks.LISTS})
        self.assertEqual(found["not_listed"], {"used_by_kept_source": 0, "named_by_kept_check": 0, "in_private_modules": 0,
                                               "defined_in_another_module": 0})
        self.assertEqual(found["compared"], {"selected_files": 2, "python_files": 2, "public_names": 1, "unread_files": 0,
                                             "unparsed_files": 0, "delivered_unread_or_unparsed": 0})
        self.assertIn("Nothing was imported or run", found["note"])
        self.assertIn("does not see a name that is kept and behaves differently", found["note"])

    def test_a_selected_file_with_no_file_at_its_path_is_gone_whatever_its_language(self):
        original = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n", "pkg/kernel.cu": "void run() {}\n",
                    "pkg/table.json": "{}\n", "pkg/old.cpp": "int old() { return 1; }\n"}
        delivered = {name: text for name, text in original.items() if name not in ("pkg/kernel.cu", "pkg/old.cpp")}
        found = self.compare(original, delivered, carry=["pkg/table.json"], ignore=["pkg/old.cpp"])
        self.assertEqual(found["files_gone"], ["pkg/kernel.cu"])
        self.assertEqual((found["files_gone_tokens"], found["module_paths_gone"]), (3, []))
        # A carried file is the verifier's to keep, and a file its caller ignores is not in this edition for a
        # reason another record gives: neither is compared, also where it is absent.
        gone = self.compare(original, {**PACKAGE, "pkg/api.py": original["pkg/api.py"]}, carry=["pkg/table.json"],
                            ignore=["pkg/old.cpp"])
        self.assertEqual((gone["files_gone"], gone["compared"]["selected_files"]), (["pkg/kernel.cu"], 3))

    def test_the_originals_other_files_that_a_delivery_has_no_file_for_are_listed_and_those_that_differ_counted(self):
        # A candidate starts empty: a file nobody is asked to write leaves with no signal. One delivered branch
        # had no README.md and a pyproject.toml two lines shorter, and the record listed selected source only.
        code = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n"}
        original = {**code, "pkg/extra.py": "def more():\n    return 1\n",          # of a capability that is not selected
                    "README.md": "# Project\n", "LICENSE": "MIT\n", "pyproject.toml": "[project]\nname = 'p'\nversion = '1'\n",
                    "examples/demo.cfg": "mode = fast\n", "data/table.csv": "a,b\n", "data/kept.csv": "c,d\n",
                    "scripts/hook.sh": "echo hook\n",                              # a file tools obey: no candidate holds it
                    "tests/test_api.py": "from pkg.api import run\n", "tests/data/sample.json": "{}\n"}
        delivered = {**code, "LICENSE": "MIT\n", "pyproject.toml": "[project]\nname = 'p'\n", "data/kept.csv": "c,d\n",
                     "data/table.csv": "a,b\n"}
        plan = dict(selected=sorted(code), source=[*code, "pkg/extra.py"], carry=["data/kept.csv"])
        found = self.compare(original, delivered, **plan)
        # Listed: documents, examples, data and configuration with no file at the same path. Not listed: a
        # selected file (files_gone's), a file of a capability that is not in this edition, a test and what
        # lies under tests, a carried file, and a file that is there (the changed one is counted, not named).
        self.assertEqual(found["other_files_gone"], ["README.md", "examples/demo.cfg", "scripts/hook.sh"])
        self.assertEqual((found["other_files_changed"], found["files_gone"], found["counts"]["other_files_gone"]), (1, [], 3))
        self.assertIn("other_files_gone lists the files the original tracks", found["other_note"])
        # A file its caller ignores is not in this edition for a reason another record gives.
        self.assertEqual(self.compare(original, delivered, ignore=["README.md"], **plan)["other_files_gone"],
                         ["examples/demo.cfg", "scripts/hook.sh"])
        # A delivery that holds every one of them, unchanged, lists and counts none.
        whole = self.compare(original, {**original, "pkg/api.py": "def run(value):\n    return value  # shorter\n"}, **plan)
        self.assertEqual((whole["other_files_gone"], whole["other_files_changed"]), ([], 0))
        # A plan without a source inventory (a caller's own): a file with a source suffix is source, selected or
        # not, and is none of the other files.
        plain = self.compare(original, delivered, selected=sorted(code))
        self.assertEqual((plain["other_files_gone"], plain["other_files_changed"]), (["README.md", "examples/demo.cfg"], 1))
        # Bounded like the other lists in a result, which counts what it cut.
        shown = delivery_lacks.shown(found, limit=2)
        self.assertEqual((shown["other_files_gone"], shown["omitted"]["other_files_gone"], shown["counts"]["other_files_gone"]),
                         (["README.md", "examples/demo.cfg"], 1, 3))
        # A record that was made before the list existed is shown with none of its rows.
        before = {key: value for key, value in found.items() if key != "other_files_gone"}
        self.assertEqual(delivery_lacks.shown(before)["other_files_gone"], [])

    def test_a_module_path_that_is_gone_says_where_its_names_are_defined_now(self):
        original = {**PACKAGE, "pkg/api.py": "from .samplers import Sampler\n\ndef run(value):\n    return Sampler(value)\n",
                    "pkg/samplers.py": "import logging\n\nlogger = logging.getLogger(__name__)\nLIMIT = 3\n\n"
                                       "class Sampler:\n    def take(self):\n        return LIMIT\n\n"
                                       "def shuffle(items):\n    return items[::-1]\n"}
        delivered = {**PACKAGE, "pkg/api.py": "import logging\n\nlogger = logging.getLogger(__name__)\n\n"
                                              "class Sampler:\n    def take(self):\n        return 3\n\n"
                                              "def run(value):\n    return Sampler(value)\n",
                     "pkg/other.py": "import logging\n\nlogger = logging.getLogger(__name__)\n"}
        found = self.compare(original, delivered)
        self.assertEqual(found["files_gone"], ["pkg/samplers.py"])
        # The class moved; ``logger`` is in two files and is placed in none; LIMIT and shuffle are defined nowhere.
        self.assertEqual(found["module_paths_gone"], [{
            "path": "pkg/samplers.py", "module": "pkg.samplers", "public_names": 4, "moved_to": {"pkg/api.py": ["Sampler"]},
            "defined_nowhere": ["LIMIT", "shuffle"], "contract_names": 0}])
        # shuffle was used by nothing; LIMIT only by the original's own code (restructuring).
        self.assertEqual(found["public_names_gone"], [
            {"path": "pkg/samplers.py", "name": "shuffle", "kind": "function", "used_by": "nothing"}])
        self.assertEqual(found["not_listed"]["used_by_kept_source"], 1)

    def test_a_module_that_became_a_package_or_stays_importable_is_no_module_path_gone(self):
        original = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n",
                    "pkg/sub/__init__.py": "", "pkg/sub/part.py": "def part():\n    return 1\n",
                    "pkg/_hidden.py": "def secret():\n    return 1\n", "tools/train-net.py": "print('train')\n"}
        delivered = {**PACKAGE, "pkg/api/__init__.py": "def run(value):\n    return value\n",
                     "pkg/sub/part.py": "def part():\n    return 1\n"}
        found = self.compare(original, delivered)
        # pkg.api is a package now; pkg.sub still imports as a namespace; a private module and a script are no
        # module paths a user imports. All four files are gone at their paths, and said so.
        self.assertEqual(found["files_gone"], ["pkg/_hidden.py", "pkg/api.py", "pkg/sub/__init__.py", "tools/train-net.py"])
        self.assertEqual(found["module_paths_gone"], [])
        self.assertEqual((found["public_names_gone"], found["not_listed"]["in_private_modules"]), ([], 1))

    def test_a_public_name_nothing_uses_is_listed_and_a_helper_of_the_originals_own_code_is_not(self):
        original = {**PACKAGE,
                    "pkg/api.py": "from .helpers import normalize\n\nDEFAULT = 4\n\n"
                                  "def run(value):\n    return normalize(value)\n\n"
                                  "def unused(value):\n    return value * 2\n\n"
                                  "class Reader:\n    def read(self):\n        return self.peek()\n\n"
                                  "    def peek(self):\n        return 1\n\n    def rewind(self):\n        return 0\n\n"
                                  "class Position:\n    def advance(self):\n        return 1\n",
                    "pkg/helpers.py": "def normalize(value):\n    return str(value).strip()\n"}
        delivered = {**PACKAGE, "pkg/api.py": "class Base:\n    def peek(self):\n        return 1\n\n"
                                              "class Reader(Base):\n    def read(self):\n        return self.peek()\n\n"
                                              "def run(value):\n    return str(value).strip()\n",
                     "pkg/helpers.py": ""}
        found = self.compare(original, delivered)
        # unused and DEFAULT: nothing uses them. Reader.rewind: no delivered class of that name has it (peek is
        # there through the delivered base). Position: a class that is gone is one name, not one per method.
        self.assertEqual(found["public_names_gone"], [
            {"path": "pkg/api.py", "name": "DEFAULT", "kind": "constant", "used_by": "nothing"},
            {"path": "pkg/api.py", "name": "Position", "kind": "class", "used_by": "nothing"},
            {"path": "pkg/api.py", "name": "Reader.rewind", "kind": "method", "used_by": "nothing"},
            {"path": "pkg/api.py", "name": "unused", "kind": "function", "used_by": "nothing"}])
        # normalize is defined nowhere either, and only the original's own code used it: counted, never listed.
        self.assertEqual(found["not_listed"], {"used_by_kept_source": 1, "named_by_kept_check": 0, "in_private_modules": 0,
                                               "defined_in_another_module": 0})
        self.assertEqual((found["files_gone"], found["contract_names_gone"], found["compared"]["public_names"]), ([], [], 10))

    def test_who_uses_a_name_that_is_gone_decides_whether_it_is_listed(self):
        original = {**PACKAGE,
                    "pkg/api.py": "def run(value):\n    return value\n\ndef for_plugins(value):\n    return value\n\n"
                                  "def for_tests(value):\n    return value\n\ndef for_kernel(value):\n    return value\n\n"
                                  "def for_inline(value):\n    return value\n\ndef recursive(value):\n    return recursive(value - 1)\n\n"
                                  "def moved(value):\n    return value\n",
                    "pkg/elsewhere.py": "def keep():\n    return 1\n",
                    "kernel/glue.py": "from pkg.api import for_kernel\n",
                    "plugins/extra.py": "from pkg.api import for_plugins, for_kernel\n# for_tests is only named in this comment\n",
                    "tests/conftest.py": "from pkg.api import for_tests\n",
                    "tests/test_api.py": "from pkg.api import run\n",
                    "tests/test_old.py": "from pkg.api import for_plugins\n"}  # a test no kept check runs
        delivered = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n",
                     "pkg/elsewhere.py": "def keep():\n    return 1\n\ndef moved(value):\n    return value\n",
                     "kernel/glue.py": original["kernel/glue.py"]}
        checks = [{"name": "tests", "argv": ["python", "-m", "pytest", "tests/test_api.py::test_run", "-q"], "inputs": ["tests/test_api.py"]},
                  {"name": "inline", "argv": ["python", "-c", "from pkg.api import for_inline; for_inline(1)"]}]
        found = self.compare(original, delivered, selected=["pkg/__init__.py", "pkg/api.py", "pkg/elsewhere.py"],
                             carry=["kernel/glue.py"], checks=checks)
        # A carried file that uses the name comes first: the delivery holds that file, and the name it uses is gone.
        self.assertEqual(found["public_names_gone"], [
            {"path": "pkg/api.py", "name": "for_kernel", "kind": "function", "used_by": "carried_files",
             "users": ["kernel/glue.py", "plugins/extra.py"]},
            {"path": "pkg/api.py", "name": "for_plugins", "kind": "function", "used_by": "outside_selection",
             "users": ["plugins/extra.py", "tests/test_old.py"]},
            {"path": "pkg/api.py", "name": "recursive", "kind": "function", "used_by": "nothing"}])  # its own body is no user
        # for_tests (the conftest.py beside a kept check's file) and for_inline (a check's inline program) are named by
        # kept checks; moved is defined in another module, and its own module is still there.
        self.assertEqual(found["not_listed"], {"used_by_kept_source": 0, "named_by_kept_check": 2, "in_private_modules": 0,
                                               "defined_in_another_module": 1})
        # A result is public: it says who uses a name that is gone and never which files, tests among them.
        shown = delivery_lacks.shown(found)
        self.assertEqual(shown["public_names_gone"], [{key: value for key, value in row.items() if key != "users"}
                                                      for row in found["public_names_gone"]])
        for private in ("plugins/extra.py", "tests/test_old.py", "kernel/glue.py"):
            self.assertNotIn(private, json.dumps(shown))
        # A kept file that left with a capability the selection leaves out is in no delivery: a name only it and
        # other files outside the selection used is used outside the selection. Before, the manifest's whole list
        # was read, and such a name was reported as "a kept file still uses it".
        without = {name: text for name, text in delivered.items() if name != "kernel/glue.py"}
        found = self.compare(original, without, selected=["pkg/__init__.py", "pkg/api.py", "pkg/elsewhere.py"],
                             carry=["kernel/glue.py"], checks=checks, left_out=["kernel/glue.py"])
        self.assertEqual(found["public_names_gone"][0], {
            "path": "pkg/api.py", "name": "for_kernel", "kind": "function", "used_by": "outside_selection",
            "users": ["kernel/glue.py", "plugins/extra.py"]})

    def test_a_name_the_contract_names_is_listed_apart(self):
        original = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n\ndef get(key):\n    return key\n\n"
                                             "class Store:\n    def get(self, key):\n        return key\n\n"
                                             "    def put(self, key):\n        return key\n",
                    "pkg/legacy.py": "def convert(value):\n    return value\n"}
        delivered = {"pkg/__init__.py": "", "pkg/api.py": "def convert(value):\n    return value\n\n"
                                                           "class Store:\n    def get(self, key):\n        return key\n"}
        interface = ["Public callable pkg.run(value)", "Public class pkg.api.Store", "Public callable pkg.api.Store.get(self, key)",
                     "Public callable pkg.api.Store.put(self, key)", "Public callable pkg.legacy.convert(value)"]
        found = self.compare(original, delivered, interface=interface)
        self.assertEqual(found["contract_names_gone"], [
            # The contract names Store.put at its place and run as the package exports it.
            {"path": "pkg/api.py", "name": "Store.put", "kind": "method", "state": "defined_nowhere", "contract": ["pkg.api.Store.put"]},
            {"path": "pkg/api.py", "name": "run", "kind": "function", "state": "defined_nowhere", "contract": ["pkg.run"]},
            # convert is defined in the delivery, and not where the contract fixes it: that module path is gone.
            {"path": "pkg/legacy.py", "name": "convert", "kind": "name", "state": "module_path_gone", "contract": ["pkg.legacy.convert"]}])
        self.assertEqual(found["module_paths_gone"][0]["contract_names"], 1)
        # The function get is no name of the contract (Store.get is another name that ends alike): listed with the others.
        self.assertEqual(found["public_names_gone"], [{"path": "pkg/api.py", "name": "get", "kind": "function", "used_by": "nothing"}])

    def test_a_platform_branch_that_is_removed_is_marked_to_be_looked_at(self):
        original = {**PACKAGE, "pkg/api.py": "import sys\n\ndef run(command):\n    if sys.platform == 'win32':\n"
                                             "        return ['cmd', '/c', command]\n    return ['sh', '-c', command]\n\n"
                                             "def place(model, device):\n    pinned = device.type == 'cuda'\n"
                                             "    return model.to(device, non_blocking=pinned)\n"}
        delivered = {**PACKAGE, "pkg/api.py": "def run(command):\n    return ['sh', '-c', command]\n\n"
                                              "def place(model, device):\n    return model.to(device)\n"}
        found = self.compare(original, delivered)
        self.assertEqual(found["hardware_decisions_changed"], [
            {"path": "pkg/api.py", "function": "run", "state": "fewer_decisions", "decisions": {"original": 1, "delivered": 0},
             "file_decisions": {"original": 2, "delivered": 0}, "markers": ["platform_test"], "marked": "look_at_it"},
            {"path": "pkg/api.py", "function": "place", "state": "fewer_decisions", "decisions": {"original": 1, "delivered": 0},
             "file_decisions": {"original": 2, "delivered": 0}, "markers": ["device_string"], "marked": "look_at_it"}])
        self.assertEqual((found["public_names_gone"], found["counts"]["hardware_decisions_changed"]), ([], 2))

    def test_a_platform_branch_kept_in_another_function_is_flagged_all_the_same_and_the_note_says_so(self):
        # The shape of the three rows the trial found: the branch is still there, inlined into another function.
        original = {**PACKAGE, "pkg/api.py": "import os, sys\n\ndef run(command):\n    return run_command(command)\n\n"
                                             "def run_command(command):\n    if sys.platform == 'win32':\n"
                                             "        return os.spawnv(os.P_WAIT, command[0], command)\n"
                                             "    return os.execvp(command[0], command)\n\n"
                                             "class Device:\n    def cpu(self, value):\n        def move(item):\n"
                                             "            return item.cpu() if item.is_cuda else item\n        return move(value)\n"}
        delivered = {**PACKAGE, "pkg/api.py": "import os, sys\n\ndef run(command):\n    if sys.platform == 'win32':\n"
                                              "        return os.spawnv(os.P_WAIT, command[0], command)\n"
                                              "    return os.execvp(command[0], command)\n\n"
                                              "def _move(item):\n    return item.cpu() if item.is_cuda else item\n\n"
                                              "class Device:\n    def cpu(self, value):\n        return _move(value)\n"}
        found = self.compare(original, delivered)
        self.assertEqual([(row["function"], row["state"], row["decisions"], row["file_decisions"], row["marked"])
                          for row in found["hardware_decisions_changed"]], [
            ("run_command", "no_function_of_that_name", {"original": 1, "delivered": None}, {"original": 2, "delivered": 2}, "look_at_it"),
            ("Device.cpu", "fewer_decisions", {"original": 1, "delivered": 0}, {"original": 2, "delivered": 2}, "look_at_it")])
        self.assertIn("A branch that was moved into another function, or merged with another test, counts as fewer here",
                      found["hardware_note"])
        self.assertIn("all three functions it flagged had kept their branch in another shape", found["hardware_note"])
        self.assertIn("no finding", found["hardware_note"])

    def test_a_guarded_vendor_import_and_a_branch_outside_every_function_are_decisions_too(self):
        original = {**PACKAGE, "pkg/api.py": "import os\n\nif os.name == 'nt':\n    import msvcrt as lock\nelse:\n    import fcntl as lock\n\n"
                                             "def backend():\n    try:\n        import torch_npu\n    except ImportError:\n"
                                             "        return 'cpu'\n    return 'npu'\n\n"
                                             "def pick(devices):\n    return [device for device in devices if device != 'mps']\n"}
        delivered = {**PACKAGE, "pkg/api.py": "import fcntl as lock\n\ndef backend():\n    return 'cpu'\n\n"
                                              "def pick(devices):\n    return [device for device in devices if device != 'mps']\n"}
        found = self.compare(original, delivered)
        self.assertEqual([(row["function"], row["decisions"], row["markers"]) for row in found["hardware_decisions_changed"]], [
            ("backend", {"original": 1, "delivered": 0}, ["device_string", "vendor_sdk_import"]),
            ("<module>", {"original": 1, "delivered": 0}, ["device_string", "platform_test", "vendor_sdk_import"])])

    def test_a_function_that_moved_with_its_branch_and_a_file_that_is_gone_whole_have_no_row(self):
        original = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n",
                    "pkg/devices.py": "import sys\n\ndef windows():\n    return sys.platform == 'win32'\n\n"
                                      "def moved():\n    return 1 if sys.platform == 'darwin' else 2\n"}
        delivered = {**PACKAGE, "pkg/api.py": "import sys\n\ndef run(value):\n    return value\n\n"
                                              "def moved():\n    return 1 if sys.platform == 'darwin' else 2\n"}
        found = self.compare(original, delivered)
        # windows went with its file (files_gone and public_names_gone say it); moved decides as before, elsewhere.
        self.assertEqual((found["files_gone"], found["hardware_decisions_changed"]), (["pkg/devices.py"], []))
        self.assertEqual([row["name"] for row in found["public_names_gone"]], ["windows"])

    def test_a_delivered_file_that_does_not_parse_is_not_compared_name_by_name(self):
        original = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n\ndef extra():\n    return 1\n"}
        found = self.compare(original, {**PACKAGE, "pkg/api.py": "def run(value)\n    return value\n"})
        self.assertEqual((found["public_names_gone"], found["compared"]["delivered_unread_or_unparsed"],
                          found["compared"]["python_files"]), ([], 1, 1))


class BoundTests(Trees):
    def test_a_result_holds_the_first_rows_of_each_list_and_says_how_many_it_cut(self):
        original = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n",
                    **{"pkg/part%02d.txt" % index: "x\n" for index in range(7)}}
        found = self.compare(original, {**PACKAGE, "pkg/api.py": original["pkg/api.py"]})
        self.assertEqual((len(found["files_gone"]), "limit" in found, "omitted" in found), (7, False, False))
        shown = delivery_lacks.shown(found, limit=5)
        self.assertEqual(shown["files_gone"], ["pkg/part%02d.txt" % index for index in range(5)])
        self.assertEqual((shown["limit"], shown["omitted"], shown["counts"]["files_gone"]),
                         (5, {**{key: 0 for key in delivery_lacks.LISTS}, "files_gone": 2}, 7))
        self.assertEqual(delivery_lacks.shown(found)["omitted"], {key: 0 for key in delivery_lacks.LISTS})
        self.assertEqual(delivery_lacks.shown(found)["limit"], delivery_lacks.LIMIT)

    def test_a_comparison_out_of_time_or_without_its_commits_says_not_computed_and_why(self):
        files = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n"}
        late = self.compare(files, files, seconds=0)
        self.assertEqual(late, {"status": "not_computed", "reason": "time_limit",
                                "note": "Not computed: the comparison did not end within its time limit. Nothing is said "
                                        "here of what the delivery lacks against the original."})
        self.assertEqual(delivery_lacks.shown(late), late)  # no list, no count: nothing was established
        head = self.git("rev-parse", "HEAD")
        plan = {"git_head": "0" * 40, "selection": {"retained_files": ["pkg/api.py"]}, "manifest": {}}
        self.assertEqual(delivery_lacks.compare(plan, self.root, head)["reason"], "unreadable")
        self.assertEqual(delivery_lacks.compare({**plan, "git_head": head}, self.root / "nowhere", head)["reason"], "unreadable")
        self.assertEqual(delivery_lacks.compare({"git_head": head}, self.root, head)["reason"], "no_plan")
        with patch.object(delivery_lacks, "MAX_BYTES", 10):
            self.assertEqual(self.compare(files, files)["reason"], "too_large")
        # A file over the bound for one file is left out and counted; the rest is compared.
        with patch.object(delivery_lacks, "MAX_FILE_BYTES", 30):
            large = self.compare(files, files)
        self.assertEqual((large["status"], large["compared"]["unread_files"], large["compared"]["python_files"]), ("computed", 1, 1))

    def test_the_sentence_of_the_event_counts_each_list(self):
        self.assertEqual(delivery_lacks.said({"files_gone": 1, "module_paths_gone": 2, "public_names_gone": 0,
                                              "contract_names_gone": 1, "hardware_decisions_changed": 1,
                                              "other_files_gone": 3}, 1),
                         "Against the original the delivery lacks 1 selected file at the same path, 2 module paths, 0 public "
                         "names that nothing kept uses and 1 name of the contract; 1 function makes fewer decisions on "
                         "hardware or platform markers (to be looked at, not a finding). Of the original's other files "
                         "(documents, licences, examples, data, configuration) 3 are not in the delivery and 1 differs. "
                         "A static record for the owner: no status changes for it.")
        self.assertIn("configuration) 1 is not in the delivery and 0 differ.", delivery_lacks.said({"other_files_gone": 1}))


ORIGINAL = ("import sys\n\n\ndef read(config, key, default):\n    if key in config:\n        return config[key]\n    return default\n\n\n"
            "def windows():\n    return sys.platform == 'win32'\n")


class PythonRecordTests(Trees):
    def test_a_selection_of_python_files_has_the_record_it_had_key_for_key(self):
        # Pinned before TypeScript and JavaScript files were compared by their exports: the whole record.
        original = {**PACKAGE, "pkg/api.py": ("def run(value):\n    return value\n\ndef gone(value):\n    return value\n\n"
                                              "class Box:\n    def open(self):\n        return 1\n    def shut(self):\n        return 0\n"),
                    "pkg/old.py": "def legacy():\n    return 1\n\nLIMIT = 3\n",
                    "pkg/hw.py": "import sys\n\ndef pick():\n    if sys.platform == 'darwin':\n        return 'mps'\n    return 'cpu'\n",
                    "docs/README.md": "read me\n", "native/op.c": "int op(void) { return 1; }\n"}
        delivered = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n\nclass Box:\n    def open(self):\n        return 1\n",
                     "pkg/new.py": "def legacy():\n    return 1\n", "pkg/hw.py": "def pick():\n    return 'cpu'\n"}
        found = self.compare(original, delivered, selected=["pkg/__init__.py", "pkg/api.py", "pkg/old.py", "pkg/hw.py"])
        nothing = {"kind": "function", "used_by": "nothing", "path": "pkg/api.py"}
        self.assertEqual(found, {
            "status": "computed", "files_gone": ["pkg/old.py"], "files_gone_tokens": 7, "other_files_gone": ["docs/README.md"],
            "module_paths_gone": [{"path": "pkg/old.py", "module": "pkg.old", "public_names": 2,
                                   "moved_to": {"pkg/new.py": ["legacy"]}, "defined_nowhere": ["LIMIT"], "contract_names": 0}],
            "public_names_gone": [{**nothing, "kind": "method", "name": "Box.shut"}, {**nothing, "name": "gone"},
                                  {"kind": "constant", "name": "LIMIT", "path": "pkg/old.py", "used_by": "nothing"}],
            "contract_names_gone": [],
            "hardware_decisions_changed": [{"path": "pkg/hw.py", "function": "pick", "state": "fewer_decisions",
                                            "decisions": {"original": 1, "delivered": 0},
                                            "file_decisions": {"original": 1, "delivered": 0},
                                            "markers": ["device_string", "platform_test"], "marked": "look_at_it"}],
            "counts": {"files_gone": 1, "module_paths_gone": 1, "public_names_gone": 3, "contract_names_gone": 0,
                       "hardware_decisions_changed": 1, "other_files_gone": 1},
            "other_files_changed": 0,
            "not_listed": {"used_by_kept_source": 0, "named_by_kept_check": 0, "in_private_modules": 0,
                           "defined_in_another_module": 0},
            "compared": {"selected_files": 4, "python_files": 4, "public_names": 8, "unread_files": 0, "unparsed_files": 0,
                         "delivered_unread_or_unparsed": 0},
            "note": delivery_lacks.NOTE, "hardware_note": delivery_lacks.HARDWARE_NOTE, "other_note": delivery_lacks.OTHER_NOTE})
        self.assertEqual(delivery_lacks.said(found["counts"], 0, found["compared"]), delivery_lacks.said(found["counts"], 0))


NODE_API = ("export function run() {}\nexport const LIMIT = 1;\nexport interface Opts {}\nexport function unused() {}\n"
            "export function forPlugin() {}\nexport function forTests() {}\nexport default class Api {}\n")
NODE_SELECTED = ["src/index.ts", "src/api.ts", "src/util.ts", "src/old.ts", "src/main.ts", "native/op.go"]


class NodeTests(Trees):
    """The original's selected TypeScript and JavaScript files against the delivery's, by their exports."""

    ORIGINAL = {"src/index.ts": 'export * from "./api";\nexport { helper } from "./util";\n', "src/api.ts": NODE_API,
                "src/util.ts": "export function helper() {}\nexport function moved() {}\n",
                "src/old.ts": "export function legacy() {}\nexport const shared = 1;\n",
                "src/main.ts": 'import { run } from "./api";\nimport { legacy } from "./old";\nimport { helper } from "./index";\n',
                "plugins/p.ts": 'import { forPlugin } from "../src/api";\n',
                "tests/api.test.ts": 'import { forTests } from "../src/api";\n', "native/op.go": "package native\n"}
    CHECKS = [{"name": "unit", "argv": ["npx", "vitest", "run", "tests/api.test.ts"]}]

    def test_the_exports_of_selected_files_are_held_against_the_delivery_and_a_module_path_is_a_file_without_its_suffix(self):
        # Before: these files were compared by their paths alone, and the record said "0 public names".
        delivered = {"src/index.ts": self.ORIGINAL["src/index.ts"],
                     # A .js file written for the .ts file: the same module path, though files_gone lists the old path.
                     "src/api.js": "export function run() {}\nexport default class Api {}\n",
                     "src/util.ts": "export function helper() {}\n", "src/extra.ts": "export function moved() {}\n",
                     "src/legacy.ts": "export function legacy() {}\n",
                     "src/main.ts": 'import { run } from "./api.js";\nimport { legacy } from "./legacy";\n',
                     "native/op.go": "package native\n"}
        found = self.compare(self.ORIGINAL, delivered, selected=NODE_SELECTED, checks=self.CHECKS)
        self.assertEqual(found["files_gone"], ["src/api.ts", "src/old.ts"])
        self.assertEqual(found["public_names_gone"], [
            {"path": "src/api.ts", "name": "LIMIT", "kind": "constant", "used_by": "nothing"},
            {"path": "src/api.ts", "name": "Opts", "kind": "interface", "used_by": "nothing"},
            {"path": "src/api.ts", "name": "forPlugin", "kind": "function", "used_by": "outside_selection", "users": ["plugins/p.ts"]},
            {"path": "src/api.ts", "name": "unused", "kind": "function", "used_by": "nothing"},
            {"path": "src/old.ts", "name": "shared", "kind": "constant", "used_by": "nothing"}])
        # src/old is a module path no delivered file has; src/api is still there as src/api.js.
        self.assertEqual(found["module_paths_gone"], [
            {"path": "src/old.ts", "module": "src/old", "public_names": 2, "moved_to": {"src/legacy.ts": ["legacy"]},
             "defined_nowhere": ["shared"], "contract_names": 0}])
        # forTests: a test file a kept check names uses it; moved: another module declares it, its own is still there.
        self.assertEqual(found["not_listed"], {"used_by_kept_source": 0, "named_by_kept_check": 1, "in_private_modules": 0,
                                               "defined_in_another_module": 1})
        self.assertEqual(found["compared"]["by_ecosystem"], {
            "python": {"files": 0, "public_names": 0},
            "node": {"files": 5, "public_names": 11, "unread_files": 0, "incomplete_files": 0, "delivered_incomplete_files": 0}})
        self.assertEqual(found["compared"]["not_compared"], {"files": 1, "listed": ["native/op.go"]})
        self.assertIn("a .js file written for a .ts file", found["note"])
        said = delivery_lacks.said(found["counts"], 0, found["compared"])
        self.assertIn("5 public names that nothing kept uses", said)
        self.assertIn("Public names were compared in 0 Python files and 5 TypeScript or JavaScript files. 1 selected file of "
                      "another language was compared by path alone (native/op.go).", said)

    def test_an_export_the_contract_fixes_is_held_against_the_delivered_file_of_its_module_path(self):
        # Before: "the contract's names are compared for Python files only", and a delivery of a TypeScript
        # project was said to lack no name of its contract, whatever it exported.
        interface = ["Export run of src/api.ts (function)", "Export LIMIT of src/api.ts (constant)",
                     "Export default of src/api.ts (class)", "Export helper of src/index.ts (function)",
                     "Export unused of src/index.ts (function)", "Export moved of src/util.ts (function)",
                     "Export legacy of src/old.ts (function)", "Export = of src/main.ts", "Export gone of plugins/p.ts",
                     "Public callable pkg.api.run(value)", "What a user reads in the log"]
        delivered = {"src/index.ts": 'export { run } from "./api.js";\nexport { helper } from "./util";\n',
                     "src/api.js": "export function run() {}\nexport default class Api {}\n",
                     "src/util.ts": "export function helper() {}\n", "src/extra.ts": "export function moved() {}\n",
                     "src/legacy.ts": "export function legacy() {}\n", "src/main.ts": "module.exports = 1;\n",
                     "native/op.go": "package native\n"}
        found = self.compare(self.ORIGINAL, delivered, selected=NODE_SELECTED, checks=self.CHECKS, interface=interface)
        self.assertEqual(found["contract_names_gone"], [
            # The file is there under another suffix, without the name.
            {"path": "src/api.ts", "name": "LIMIT", "kind": "constant", "state": "not_exported", "contract": ["src/api.ts:LIMIT"]},
            # The barrel passed it on with export *, and names what it passes on now.
            {"path": "src/index.ts", "name": "unused", "kind": "function", "state": "not_exported", "contract": ["src/index.ts:unused"]},
            # No delivered file has the module path, though another file declares the name.
            {"path": "src/old.ts", "name": "legacy", "kind": "function", "state": "module_path_gone", "contract": ["src/old.ts:legacy"]},
            # Another file declares it: the contract fixes the export of this one.
            {"path": "src/util.ts", "name": "moved", "kind": "function", "state": "not_exported", "contract": ["src/util.ts:moved"]}])
        # A name the contract fixes is no row of the public names, whoever uses it; the module path's row counts them.
        self.assertEqual([(row["path"], row["name"]) for row in found["public_names_gone"]],
                         [("src/api.ts", "Opts"), ("src/api.ts", "forPlugin"), ("src/api.ts", "unused"), ("src/old.ts", "shared")])
        self.assertEqual([(row["path"], row["contract_names"]) for row in found["module_paths_gone"]], [("src/old.ts", 1)])
        self.assertEqual(found["counts"]["contract_names_gone"], 4)
        self.assertIn("4 names of the contract", delivery_lacks.said(found["counts"], 0, found["compared"]))
        self.assertIn("An export the contract fixes", found["note"])
        # A delivery that keeps them lacks none; and a delivered file the reader cannot see whole says nothing.
        kept = self.compare(self.ORIGINAL, self.ORIGINAL, selected=NODE_SELECTED, checks=self.CHECKS, interface=interface)
        self.assertEqual(kept["contract_names_gone"], [])
        blind = self.compare(self.ORIGINAL, {**self.ORIGINAL, "src/api.ts": 'export * from "some-package";\n'},
                             selected=NODE_SELECTED, checks=self.CHECKS, interface=interface)
        self.assertEqual([(row["path"], row["name"], row["state"]) for row in blind["contract_names_gone"]],
                         [("src/api.ts", "LIMIT", "undecided"), ("src/api.ts", "default", "undecided"),
                          ("src/api.ts", "run", "undecided"), ("src/index.ts", "unused", "undecided")])

    def test_a_name_a_delivered_commonjs_file_may_export_unseen_is_undecided_and_never_not_exported(self):
        # Before: the reader gives no name for these forms and marks nothing undecided, so a delivery that
        # exports the contract's name by one of them was said not to export it.
        original = {"lib/x.js": "exports.add = 1;\nexports.sub = 2;\n", "lib/y.js": "exports.add = 1;\n"}
        interface = ["Export add of lib/x.js (commonjs)", "Export sub of lib/x.js (commonjs)", "Export add of lib/y.js (commonjs)"]
        def rows(text):
            found = self.compare(original, {"lib/x.js": text, "lib/y.js": "exports.other = 1;\n"},
                                 selected=["lib/x.js", "lib/y.js"], interface=interface)
            return found, [(row["path"], row["name"], row["state"]) for row in found["contract_names_gone"]]
        for text in ("const api = { add, sub };\nmodule.exports = api;\n", "Object.assign(module.exports, { add, sub });\n",
                     "Object.assign(exports, { add, sub });\n", 'exports["add"] = 1;\nexports["sub"] = 2;\n',
                     'Object.defineProperty(exports, "add", { get() { return 1; } });\n',
                     '__exportStar(require("./y"), exports);\n', "module.exports = { add, ...rest };\n"):
            with self.subTest(text=text):
                found, states = rows(text)
                self.assertEqual(states, [("lib/x.js", "add", "undecided"), ("lib/x.js", "sub", "undecided"),
                                          ("lib/y.js", "add", "not_exported")])
                self.assertEqual(found["compared"]["by_ecosystem"]["node"]["contract_undecided"], 2)
                self.assertEqual(found["public_names_gone"], [])  # nor is a public name of such a file said to be gone
        self.assertIn("Of the names of the contract counted above, 2 are undecided and may be there",
                      delivery_lacks.said(found["counts"], 0, found["compared"]))
        self.assertIn("Such a row is undecided, and no finding", found["note"])
        # The forms the reader reads are held as before: the line a compiler writes into every CommonJS file
        # opens nothing, and a name that such a file does not export is not exported.
        marked = 'Object.defineProperty(exports, "__esModule", { value: true });\n'
        for text, expected in ((marked + "exports.add = 1;\n", [("lib/x.js", "sub", "not_exported")]),
                               (marked + "exports.add = 1;\nmodule.exports.sub = 2;\n", []),
                               ("module.exports = { add, sub: 2 };\n", [])):
            with self.subTest(text=text):
                found, states = rows(text)
                self.assertEqual(states, [*expected, ("lib/y.js", "add", "not_exported")])
                self.assertNotIn("contract_undecided", found["compared"]["by_ecosystem"]["node"])

    def test_a_name_passed_on_or_used_by_kept_source_is_no_row(self):
        # The barrel re-exports a name the delivery declares elsewhere; main (selected) imports helper and legacy.
        delivered = {**{name: text for name, text in self.ORIGINAL.items() if name in NODE_SELECTED},
                     "src/util.ts": "export function moved() {}\n", "src/old.ts": "export const shared = 1;\n",
                     "src/api.ts": NODE_API.replace("export function run() {}\n", "")}
        found = self.compare(self.ORIGINAL, delivered, selected=NODE_SELECTED, checks=self.CHECKS)
        self.assertEqual(found["public_names_gone"], [])
        self.assertEqual(found["not_listed"]["used_by_kept_source"], 3)  # run, helper, legacy

    def test_a_delivered_file_the_reader_cannot_read_to_its_end_says_no_name_of_it_is_gone(self):
        delivered = {**{name: text for name, text in self.ORIGINAL.items() if name in NODE_SELECTED},
                     "src/api.ts": "export function run() {}\nconst s = `never closed\n"}
        found = self.compare(self.ORIGINAL, delivered, selected=NODE_SELECTED, checks=self.CHECKS)
        self.assertEqual(found["public_names_gone"], [])
        self.assertEqual(found["compared"]["by_ecosystem"]["node"]["delivered_incomplete_files"], 1)
        self.assertIn("The reader did not read 0 of the original's files and 1 delivered file to the end",
                      delivery_lacks.said(found["counts"], 0, found["compared"]))

    def test_a_file_that_became_a_directorys_index_keeps_its_module_path_and_a_namespace_uses_every_name(self):
        # Review finding W4: neither rule was pinned by a test.
        original = {"src/api.ts": "export function run() {}\nexport function gone() {}\nexport function spare() {}\n",
                    "plugins/ns.ts": 'import * as api from "../src/api";\n', "plugins/req.ts": 'import api = require("../src/api");\n'}
        delivered = {"src/api/index.ts": "export function run() {}\n"}
        found = self.compare(original, delivered, selected=["src/api.ts"])
        self.assertEqual((found["files_gone"], found["module_paths_gone"]), (["src/api.ts"], []))
        self.assertEqual([(row["name"], row["used_by"], row["users"]) for row in found["public_names_gone"]],
                         [("gone", "outside_selection", ["plugins/ns.ts", "plugins/req.ts"]),
                          ("spare", "outside_selection", ["plugins/ns.ts", "plugins/req.ts"])])

    def test_only_the_files_the_comparison_needs_are_parsed(self):
        # Review finding M2: every node file of both commits was parsed, also ones nothing selected names.
        from nanolize import es_modules
        bundle = "export function bundled() { return 1; }\n" * 50
        original = {**{name: text for name, text in self.ORIGINAL.items() if name in NODE_SELECTED},
                    **{"web/static/app%d.js" % number: bundle for number in range(5)}}
        delivered = {**original, "src/util.ts": "export function helper() {}\n"}
        parsed, read = [], es_modules.read
        with patch.object(es_modules, "read", lambda text, path="": parsed.append(path) or read(text, path)):
            found = self.compare(original, delivered, selected=NODE_SELECTED)
        self.assertEqual([row["name"] for row in found["public_names_gone"]], ["moved"])
        self.assertFalse([path for path in parsed if path.startswith("web/")], parsed)
        self.assertLessEqual(max(map(parsed.count, parsed)), 2)  # a file of each commit, each once

    def test_the_node_part_out_of_time_leaves_pythons_part_and_says_so(self):
        original = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n\ndef gone(value):\n    return value\n",
                    **{name: text for name, text in self.ORIGINAL.items() if name in NODE_SELECTED}}
        delivered = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n", "src/index.ts": original["src/index.ts"]}
        with patch.object(delivery_lacks, "NODE_SHARE", 0.0):
            found = self.compare(original, delivered, selected=["pkg/__init__.py", "pkg/api.py", *NODE_SELECTED])
        self.assertEqual((found["status"], [row["name"] for row in found["public_names_gone"]]), ("computed", ["gone"]))
        self.assertEqual(found["compared"]["by_ecosystem"]["node"], {"status": "not_computed", "reason": "time_limit"})
        self.assertIn("Public names were compared in 2 Python files; those of the TypeScript and JavaScript files were not "
                      "computed: the comparison did not end within its time limit.",
                      delivery_lacks.said(found["counts"], 0, found["compared"]))
        # Review finding W5: the note a page shows says what was compared, and there is one note.
        self.assertIn("TypeScript and JavaScript files by their exports", found["note"])
        self.assertNotIn("node_note", found)

    def test_a_python_selection_without_node_source_has_the_record_it_had_with_at_most_a_count_not_compared(self):
        # Review finding W6: a shell script or a stylesheet brought a zero node block and TypeScript words; nothing of
        # node is read for such a selection, and only source of a language that imports code is counted.
        from nanolize import es_modules
        python = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n\ndef gone(value):\n    return value\n"}
        delivered = {**PACKAGE, "pkg/api.py": "def run(value):\n    return value\n", "web/app.js": "export const a = 1;\n"}
        plain = self.compare({**python, "web/app.js": "export const a = 1;\n"}, delivered, selected=sorted(python))
        more = {"scripts/run.sh": "echo\n", "web/site.css": "a {}\n", "native/op.cu": "void op() {}\n"}
        with patch.object(es_modules, "read", side_effect=AssertionError("node read for a Python selection")):
            found = self.compare({**python, "web/app.js": "export const a = 1;\n", **more}, {**delivered, **more},
                                 selected=sorted([*python, *more]))
        self.assertEqual(found["compared"].pop("not_compared"), {"files": 1, "listed": ["native/op.cu"]})
        self.assertEqual({**found, "compared": {**found["compared"], "selected_files": 2}}, plain)
        self.assertEqual(delivery_lacks.said(found["counts"], 0, found["compared"]), delivery_lacks.said(plain["counts"]))


class DeliveryTests(unittest.TestCase):
    """A whole fixed job with the fixture's offline runner, which writes core.py with ``read`` alone."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job
    explain = fixture.ExecutionTests.explain

    def original(self, text):
        (self.root / "core.py").write_text(text)
        self.git("commit", "--quiet", "-am", "A public function nothing uses")

    def test_a_delivery_records_what_it_lacks_against_the_original(self):
        self.original(ORIGINAL)
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))  # as without the record: no gate, no gap
        lacks = result["result"]["lacks"]
        self.assertEqual({key: lacks[key] for key in ("status", "counts", "limit", "omitted", "files_gone", "module_paths_gone",
                                                      "public_names_gone", "contract_names_gone")}, {
            "status": "computed", "limit": delivery_lacks.LIMIT, "omitted": {key: 0 for key in delivery_lacks.LISTS},
            "counts": {"files_gone": 0, "module_paths_gone": 0, "public_names_gone": 1, "contract_names_gone": 0,
                       "hardware_decisions_changed": 1, "other_files_gone": 0},
            "files_gone": [], "module_paths_gone": [], "contract_names_gone": [],  # extra.py is deselected, not gone
            "public_names_gone": [{"path": "core.py", "name": "windows", "kind": "function", "used_by": "nothing"}]})
        self.assertEqual(lacks["hardware_decisions_changed"], [
            {"path": "core.py", "function": "windows", "state": "no_function_of_that_name",
             "decisions": {"original": 1, "delivered": None}, "file_decisions": {"original": 1, "delivered": 0},
             "markers": ["platform_test"], "marked": "look_at_it"}])
        self.assertEqual((lacks["note"], lacks["hardware_note"]), (delivery_lacks.NOTE, delivery_lacks.HARDWARE_NOTE))
        said = [event for event in result["events"] if "delivery_lacks" in (event.get("codes") or [])]
        self.assertEqual([(event["codes"], event["message"]) for event in said],
                         [(["delivery_lacks"], delivery_lacks.said(lacks["counts"]) + " The result lists them (lacks); the job's "
                           "delivery-lacks.json holds every row.")])
        # Every row is in the job's own record; the result's lists are its first rows.
        kept = json.loads(self.private(job, deliver.LACKS).read_text())
        self.assertEqual(delivery_lacks.shown(kept), lacks)
        self.assertFalse({"limit", "omitted"} & set(kept))
        # No author is shown it: nothing the author call was given names the function that went.
        self.assertFalse([path for path in self.private(job, "authoring").rglob("*")
                          if path.is_file() and path.name != "core.py" and "windows" in path.read_text(errors="replace")])

    def test_a_delivery_names_the_originals_documents_and_configuration_it_has_not(self):
        # The original has a README and a configuration file beside its source. No author is asked for either,
        # so the delivered commit has neither: the result lists them, the event counts them, and nothing else
        # changes for it (never a gate, never a gap). Before, the result said that the delivery lacks nothing.
        (self.root / "README.md").write_text("# Fixture\n")
        (self.root / "settings.cfg").write_text("[tool]\nmode = 1\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A document and a configuration file")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))  # as every job of this fixture
        lacks = result["result"]["lacks"]
        self.assertEqual((lacks["other_files_gone"], lacks["other_files_changed"], lacks["omitted"]["other_files_gone"]),
                         (["README.md", "settings.cfg"], 0, 0))
        self.assertEqual(lacks["counts"], {**{key: 0 for key in delivery_lacks.LISTS}, "other_files_gone": 2})
        self.assertEqual(lacks["other_note"], delivery_lacks.OTHER_NOTE)
        [said] = [event["message"] for event in result["events"] if "delivery_lacks" in (event.get("codes") or [])]
        self.assertIn("Of the original's other files (documents, licences, examples, data, configuration) 2 are not in the "
                      "delivery and 0 differ.", said)
        self.assertEqual(json.loads(self.private(job, deliver.LACKS).read_text())["other_files_gone"],
                         ["README.md", "settings.cfg"])

    def test_a_delivery_that_lacks_nothing_says_so_with_no_event_and_no_record(self):
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        lacks = result["result"]["lacks"]
        self.assertEqual((lacks["status"], lacks["counts"]), ("computed", {key: 0 for key in delivery_lacks.LISTS}))
        self.assertFalse([event for event in result["events"] if "delivery_lacks" in (event.get("codes") or [])])
        self.assertFalse(self.private(job, deliver.LACKS).exists())

    def test_a_comparison_that_fails_does_not_fail_the_delivery(self):
        self.original(ORIGINAL)
        controller = self.controller()
        job, config = self.direct_job(controller)
        with patch.object(delivery_lacks, "compare", side_effect=RecursionError("a file nobody here wrote")):
            execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(result["result"]["lacks"], delivery_lacks.not_computed("failed"))
        self.assertIn("Not computed: the comparison itself failed.", result["result"]["lacks"]["note"])
        self.assertFalse([event for event in result["events"] if "delivery_lacks" in (event.get("codes") or [])])
        self.assertFalse(self.private(job, deliver.LACKS).exists())

    def test_the_event_says_what_was_compared_by_path_alone(self):
        # A selection with source of another language: the comparison says so in its record, and the event says it too.
        self.original(ORIGINAL)
        controller = self.controller()
        job, config = self.direct_job(controller)
        real = delivery_lacks.compare

        def compare(*arguments, **options):
            found = real(*arguments, **options)
            found["compared"].update({"by_ecosystem": {"python": {"files": 1, "public_names": 2}, "node": {"files": 0}},
                                      "not_compared": {"files": 1, "listed": ["native/op.go"]}})
            return found
        with patch.object(delivery_lacks, "compare", compare):
            execution._pipeline(config)
        result = controller.status(job["job_id"])
        said, = [event["message"] for event in result["events"] if "delivery_lacks" in (event.get("codes") or [])]
        self.assertIn(" 1 selected file of another language was compared by path alone (native/op.go). A static record", said)

    def test_the_workers_own_stop_is_not_taken_for_a_failed_comparison_and_a_stale_record_is_removed(self):
        directory = self.base / "job"
        directory.mkdir()
        (directory / deliver.LACKS).write_text("{}")  # what an earlier, interrupted delivery wrote
        ctx, result = SimpleNamespace(job_dir=directory, worktree=self.root), {}
        with patch.object(delivery_lacks, "compare", side_effect=execution.JobHeld("held")), self.assertRaises(execution.JobHeld):
            deliver._lacks(ctx, {}, self.original_head, result)
        self.assertEqual((result, (directory / deliver.LACKS).exists()), ({}, False))
        # A plan that names nothing to compare is "not computed", in the result, with no event and no record.
        deliver._lacks(ctx, {}, self.original_head, result)
        self.assertEqual((result["lacks"]["status"], result["lacks"]["reason"]), ("not_computed", "no_plan"))
        self.assertEqual(list(directory.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
