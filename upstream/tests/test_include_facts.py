# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An include of C or C++ is a fact only where the language's own rule names the file the index names.

The structure index matches an include by rules of its own and calls the result an import or a file
path; a bind and the scope check read both as facts. On a real C++ tree that made a standard header's
name a use of a project file, a bare name that two directories hold a use of a back end that was left
out, and a path that ends with another one's text a use of that one. ``understanding.include_rule`` is
the one rule both readers ask. The cases: the rule itself, and a small tree of C and C++ files with an
index written by hand (no case runs the real tool), bound and checked.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import code_index_fixture as fixture
from nanolize import languages, scope_check, understanding
from nanolize.capabilities import plan_capabilities
from nanolize.understanding import bind_understanding


def git(root, *arguments):
    return subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                           "-c", "commit.gpgsign=false", *arguments], cwd=root, check=True, capture_output=True,
                          text=True).stdout.strip()


class RuleTests(unittest.TestCase):
    """The rule alone: (the including file, the file the index names, the include's text) over a list of files."""

    def fact(self, files, source, target, text):
        return understanding.include_rule(files)(source, target, text)

    def test_a_quoted_include_names_the_file_beside_the_including_file(self):
        files = ["cpu/ops.c", "cpu/common.h", "common/common.h", "cpu/tiled/tiled.h", "other/tiled/tiled.h"]
        self.assertTrue(self.fact(files, "cpu/ops.c", "cpu/common.h", '#include "common.h"'))
        # The file of the same name in another directory is not what the language takes.
        self.assertFalse(self.fact(files, "cpu/ops.c", "common/common.h", '#include "common.h"'))
        # A path is read from the including file's directory, as it is written.
        self.assertTrue(self.fact(files, "cpu/ops.c", "cpu/tiled/tiled.h", '#  include "tiled/tiled.h" // why'))
        self.assertFalse(self.fact(files, "cpu/ops.c", "other/tiled/tiled.h", '#include "tiled/tiled.h"'))
        self.assertTrue(self.fact(["common/fit.cpp", "src/ext.h"], "common/fit.cpp", "src/ext.h", '#include "../src/ext.h"'))

    def test_a_bracketed_include_does_not_look_beside_the_including_file(self):
        files = ["cpu/ops.c", "cpu/common.h", "common/common.h"]
        self.assertFalse(self.fact(files, "cpu/ops.c", "cpu/common.h", "#include <common.h>"))
        self.assertTrue(self.fact(files[:2], "cpu/ops.c", "cpu/common.h", "#include <common.h>"))  # the one such file

    def test_a_standard_header_is_no_file_of_the_project(self):
        files = ["common/jinja/string.h", "common/jinja/lexer.cpp", "ggml/src/ggml.c", "x/vector", "x/a.cpp"]
        for source, text in (("ggml/src/ggml.c", "#include <string.h>"), ("ggml/src/ggml.c", '#include "string.h"'),
                             ("common/jinja/lexer.cpp", "#include <string.h> // memcpy")):
            with self.subTest(source=source, text=text):
                self.assertFalse(self.fact(files, source, "common/jinja/string.h", text))
        # The project's own file of that name, quoted and beside the including file, is the project's.
        self.assertTrue(self.fact(files, "common/jinja/lexer.cpp", "common/jinja/string.h", '#include "string.h"'))
        # A path with a directory is no standard header's name.
        self.assertTrue(self.fact(files, "ggml/src/ggml.c", "common/jinja/string.h", "#include <jinja/string.h>"))

    def test_a_path_that_is_the_end_of_exactly_one_file_s_path_names_that_file(self):
        files = ["app/main.c", "lib/api.h", "lib/inc/deep/types.h", "tools/mtmd/mtmd.cpp", "src/llama-ext.h"]
        for text, target in (('#include "api.h"', "lib/api.h"), ("#include <api.h>", "lib/api.h"),
                             ("#include <lib/api.h>", "lib/api.h"), ('#include "deep/types.h"', "lib/inc/deep/types.h")):
            with self.subTest(text=text):
                self.assertTrue(self.fact(files, "app/main.c", target, text))
                self.assertFalse(self.fact(files, "app/main.c", "src/llama-ext.h", text))  # and no other file
        # A path that climbs and is no file from the including file's directory is read from an include root.
        self.assertTrue(self.fact(files, "tools/mtmd/mtmd.cpp", "src/llama-ext.h", '#include "../src/llama-ext.h"'))

    def test_a_name_that_two_directories_hold_names_neither(self):
        files = ["ggml/src/ggml-cpu/arch/x86/quants.c", "ggml/src/ggml-quants.h", "ggml/src/ggml-openvino/ggml-quants.h"]
        for target in files[1:]:
            self.assertFalse(self.fact(files, files[0], target, '#include "ggml-quants.h"'))
        self.assertTrue(self.fact(files[:2], files[0], files[1], '#include "ggml-quants.h"'))

    def test_the_end_of_a_path_is_whole_names(self):
        files = ["ggml/src/ggml-sycl/backend.hpp", "ggml/src/ggml-sycl/pad.hpp", "ggml/src/ggml-openvino/op.cpp"]
        self.assertFalse(self.fact(files, files[2], files[0], "#include <sycl/backend.hpp>"))
        self.assertFalse(self.fact(files, files[2], files[1], "#include <openvino/op/pad.hpp>"))
        self.assertTrue(self.fact(files, files[2], files[0], "#include <ggml-sycl/backend.hpp>"))

    def test_what_is_no_include_with_a_name_is_no_fact(self):
        files = ["a.c", "b.h"]
        for text in ("#include MACRO_HEADER", "", None, "import b"):
            with self.subTest(text=text):
                self.assertFalse(self.fact(files, "a.c", "b.h", text))

    def test_an_edge_with_an_end_that_is_no_file_of_c_or_c_plus_plus_is_not_this_rule_s(self):
        cpp = languages.get(languages.CPP)
        self.assertTrue(cpp.owns("a.c") and cpp.owns("B.HPP") and not cpp.owns("a.py") and not cpp.owns("a.metal"))
        files = ["a.c", "pkg/units.py", "pkg/app.py", "web/a.ts", "web/b.ts", "x/string.h", "k.metal", "dev/k.cu", "dev/k.cuh"]
        self.assertTrue(self.fact(files, "a.c", "pkg/units.py", '#include "units.h"'))
        self.assertTrue(self.fact(files, "pkg/app.py", "pkg/units.py", "from pkg import units"))
        self.assertTrue(self.fact(files, "web/a.ts", "web/b.ts", "import { b } from '#lib/b.ts'"))
        self.assertTrue(self.fact(files, "k.metal", "x/string.h", "#include <string.h>"))  # the table has no such suffix
        # A CUDA file is C++ to the table since its .cu and .cuh joined the entry (this test held the opposite
        # before): its includes are this rule's, a fact where the rule names the file and a hint elsewhere.
        self.assertTrue(cpp.owns("dev/k.cu") and cpp.owns("dev/k.cuh"))
        self.assertTrue(self.fact(files, "dev/k.cu", "dev/k.cuh", '#include "k.cuh"'))
        self.assertFalse(self.fact(files, "dev/k.cu", "x/string.h", "#include <string.h>"))

    def test_the_file_an_include_names_is_the_one_file_the_rule_confirms(self):
        # The rule has one reading of an include: the file it names (include_target, which planning asks of
        # every include line of a file) is the file an edge to which stays a fact, and no other.
        files = ["cpu/ops.c", "cpu/common.h", "common/common.h", "lib/api.h", "lib/inc/deep/types.h", "x/string.h",
                 "one/twice.h", "two/twice.h", "src/ext.h", "cpu/sub/win.h"]
        named = understanding.include_target(files)
        cases = (('#include "common.h"', "cpu/common.h"), ("#include <common.h>", None), ("#include <api.h>", "lib/api.h"),
                 ('  #  include "deep/types.h" // why', "lib/inc/deep/types.h"), ('#include "string.h"', None),
                 ("#include <string.h>", None), ('#include "twice.h"', None), ('#include "../src/ext.h"', "src/ext.h"),
                 ('// #include "api.h"', None), ("#include MACRO_HEADER", None), ("", None), (None, None),
                 ('#include "sub\\win.h"', "cpu/sub/win.h"), ("#include <deep\\types.h>", "lib/inc/deep/types.h"))
        for text, target in cases:
            with self.subTest(text=text):
                self.assertEqual(named("cpu/ops.c", text), target)
                self.assertEqual([path for path in files if path != "cpu/ops.c" and self.fact(files, "cpu/ops.c", path, text)],
                                 [target] if target else [])

    def test_the_standard_headers(self):
        names = understanding.STANDARD_HEADERS
        c_names = {name for name in names if name.endswith(".h")}
        self.assertEqual((len(c_names), len(names - c_names)), (31, 112))
        self.assertFalse([name for name in names if "/" in name or name != name.strip() or name != name.lower()])
        self.assertFalse([name for name in names - c_names if "." in name])
        for name in ("string.h", "stdint.h", "stddef.h", "limits.h", "threads.h", "stdckdint.h",
                     "vector", "string", "cstring", "algorithm", "stdfloat", "ciso646"):
            self.assertIn(name, names)
        for name in ("unistd.h", "windows.h", "sys/types.h", "pthread.h", "omp.h", "common.h", "json.hpp", "cstring.h"):
            self.assertNotIn(name, names)


# A small tree. Each capability is a directory; each include is one line of one file, and the index says of it
# what the real one said of such a line: the file it matched and how it calls the match.
INCLUDES = [
    # (including file, line, the include, the index's match, how the index resolved it)
    ("cpu/ops.c", 1, '#include "common.h"', "common/common.h", "import"),            # cpu/common.h lies beside it
    ("cpu/ops.c", 2, "#include <string.h>", "common/jinja/string.h", "file-path"),   # the C library's
    ("cpu/arch/quants.c", 1, '#include "quants.h"', "backend/quants.h", "file-path"),  # core/ holds one too
    ("openvino/op.cpp", 1, "#include <sycl/backend.hpp>", "ggml-sycl/backend.hpp", "file-path"),  # an SDK's
    ("common/jinja/lexer.cpp", 1, '#include "string.h"', "common/jinja/string.h", "import"),      # beside: its own
    ("common/fit.cpp", 1, '#include "../core/ext.h"', "core/ext.h", "file-path"),    # by its relative path
    ("app/main.cpp", 1, '#include "arg.h"', "common/arg.h", "import"),               # by an include root
    ("app/main.cpp", 2, "#include <core/core.h>", "core/core.h", "file-path"),       # bracketed, from the top
    ("app/main.cpp", 3, '#include "plugin/extra.h"', "plugin/extra.h", "file-path"),
    ("app/sub/run.cpp", 1, '#include "../core/ext.h"', "core/ext.h", "file-path"),   # climbs, from an include root
]
PYTHON = [("scripts/gen.py", 1, "from tools import helper", "tools/helper.py", "file-path")]
HEADERS = ("cpu/common.h", "common/common.h", "common/jinja/string.h", "core/quants.h", "backend/quants.h",
           "ggml-sycl/backend.hpp", "core/ext.h", "core/core.h", "common/arg.h", "plugin/extra.h")
FALSE = [("cpu/ops.c", "common/common.h"), ("cpu/ops.c", "common/jinja/string.h"),
         ("cpu/arch/quants.c", "backend/quants.h"), ("openvino/op.cpp", "ggml-sycl/backend.hpp")]
CAPABILITIES = [
    {"id": "core", "label": "Core", "required": True, "paths": ["core"]},
    {"id": "cpu", "label": "Processor back end", "paths": ["cpu"], "depends_on": ["core"]},
    {"id": "common", "label": "Helpers", "paths": ["common"], "depends_on": ["core"]},
    {"id": "app", "label": "Program", "paths": ["app"], "depends_on": ["common", "core"]},
    {"id": "openvino", "label": "One back end", "paths": ["openvino"], "depends_on": ["core"]},
    {"id": "backend", "label": "Another back end", "paths": ["backend"]},
    {"id": "sycl", "label": "A third", "paths": ["ggml-sycl"]},
    {"id": "plugin", "label": "Plugin", "paths": ["plugin"]},
    {"id": "scripts", "label": "Scripts", "paths": ["scripts"], "depends_on": ["tools"]},
    {"id": "tools", "label": "Tools", "paths": ["tools"]},
]


def written(root):
    """The tree's files under ``root`` as a repository with one commit: every include on its line."""
    lines = {}
    for source, line, text, _, _ in INCLUDES + PYTHON:
        lines.setdefault(source, {})[line] = text
    files = {name: "\n".join(found.get(number, "") for number in range(1, max(found) + 1)) + "\nint value;\n"
             for name, found in lines.items()}
    files["scripts/gen.py"] = "from tools import helper\n"
    files.update({name: "#pragma once\n" for name in HEADERS})
    files.update({"tools/__init__.py": "", "tools/helper.py": "VALUE = 1\n", "core/core.c": "int core;\n",
                  "backend/backend.cpp": "int backend;\n", "ggml-sycl/sycl.cpp": "int sycl;\n"})
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    git(root, "init", "--quiet")
    git(root, "add", "--all")
    git(root, "commit", "--quiet", "--message", "one")
    return git(root, "rev-parse", "HEAD")


def index(target, root, commit):
    """An index of the tree at ``target``, as the fixture's loader writes one: each tracked file with its
    content and its file node, each include with its statement and the edge the index made of it."""
    rows = []
    for name in git(root, "ls-files").split():
        data = (root / name).read_bytes()
        language = "python" if name.endswith(".py") else "c" if name.endswith(".c") else "cpp"
        rows.append({"table": "files", "path": name, "content_hash": hashlib.sha256(data).hexdigest(),
                     "language": language, "size": len(data), "node_count": 1})
        rows.append({"table": "nodes", "id": "file:" + name, "kind": "file", "name": Path(name).name,
                     "qualified_name": name, "file_path": name, "language": language, "start_line": 1,
                     "end_line": len(data.splitlines()) + 1, "start_column": 0, "end_column": 0})
    for number, (source, line, text, goal, resolved) in enumerate(INCLUDES + PYTHON):
        name = text.split()[1].strip('"<>')
        language = "python" if source.endswith(".py") else "c" if source.endswith(".c") else "cpp"
        # The index ends an include on the line after it.
        rows.append({"table": "nodes", "id": "import:%d" % number, "kind": "import", "name": name, "qualified_name": name,
                     "file_path": source, "language": language, "start_line": line, "end_line": line + 1,
                     "start_column": 0, "end_column": 0, "signature": text})
        rows.append({"table": "edges", "source": "file:" + source, "target": "file:" + goal, "kind": "imports",
                     "line": line, "col": 0,
                     "metadata": json.dumps({"confidence": 0.85, "resolvedBy": resolved, "refName": name})})
    rows.extend({"table": "project_metadata", "key": key, "value": value} for key, value in (
        ("index_state", "complete"), ("indexed_with_version", "1.6.4"), ("indexed_with_extraction_version", "29")))
    target = Path(target)
    lines = target.with_name(target.name + ".jsonl")
    lines.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return fixture.load(target, source=lines, commit=commit)


def manifest():
    check = {"name": "suite", "argv": [sys.executable, "-c", "pass"], "capabilities": ["core"], "compare": "exit"}
    return {"schema_version": 1, "name": "Small", "goal": "Keep the core and what a user asks for",
            "capabilities": json.loads(json.dumps(CAPABILITIES)), "checks": [check]}


def pair(report, name, source, target):
    return next((item for item in report[name] if (item["source"], item["target"]) == (source, target)), None)


class TreeTests(unittest.TestCase):
    """The tree bound and checked: what the index matched by a name relates no capability and holds no
    submission back, and every include the language's rule confirms is the fact it was."""

    @classmethod
    def setUpClass(cls):
        base = Path(cls.enterClassContext(tempfile.TemporaryDirectory(prefix="nanolize-include-facts-")))
        cls.root = base / "repo"
        cls.root.mkdir()
        cls.index = index(base / "index.db", cls.root, written(cls.root))
        cls.answer = bind_understanding(cls.root, manifest(), cls.index)

    def test_a_bind_relates_capabilities_by_the_includes_the_rule_confirms_alone(self):
        answer = self.answer
        self.assertEqual(answer["status"], "bound", answer)
        relations = {(item["source"], item["target"]): item["counts"] for item in answer["manifest"]["understanding"]["relations"]}
        # Before: cpu -> common (the header beside ops.c, and <string.h>), cpu -> backend (a name that two
        # directories hold) and openvino -> sycl (a path that ends with another one's text) were relations too.
        self.assertEqual(relations, {("common", "core"): {"imports": 1}, ("app", "common"): {"imports": 1},
                                     ("app", "core"): {"imports": 2}, ("app", "plugin"): {"imports": 1},
                                     ("scripts", "tools"): {"imports": 1}})
        report = answer["report"]
        self.assertEqual(report["counts"]["fact_references"], 6)
        # They are told as what they are: hints, with the rule's word for how they were resolved.
        hints = {name: [(site["path"], site["line"], site["to"], site["resolved_by"]) for site in found["sites"]]
                 for name, found in report["hints"].items()}
        self.assertEqual(hints, {
            "cpu -> backend": [("cpu/arch/quants.c", 1, "backend/quants.h", "include-name")],
            "cpu -> common": [("cpu/ops.c", 1, "common/common.h", "include-name"),
                              ("cpu/ops.c", 2, "common/jinja/string.h", "include-name")],
            "openvino -> sycl": [("openvino/op.cpp", 1, "ggml-sycl/backend.hpp", "include-name")]})
        self.assertEqual(report["undeclared_pairs"], ["app -> plugin"])

    def test_the_scope_check_holds_no_submission_back_for_an_include_the_index_matched_by_a_name(self):
        # The selection leaves out two back ends and keeps the plugin. Before: 2 pairs of kept_uses_removed (the
        # processor back end's "quants.h" as the left-out back end's, <sycl/backend.hpp> as the left-out
        # ggml-sycl/backend.hpp), a submission refused for them, and cpu -> common an undeclared dependency.
        plan = plan_capabilities(self.root, self.answer["manifest"], excluded=["backend", "sycl"])
        report = scope_check.check_scope(self.root, plan, self.index)
        self.assertEqual((report["index"], report["bind_missing"]["state"]), ("read", "bound"))
        self.assertEqual(report["kept_uses_removed"], [])
        self.assertEqual(scope_check.decide(report, "block")["decision"], "clear")
        # The one pair that declares nothing is a true one: the program includes the plugin's header.
        self.assertEqual([(item["from"], item["to"]) for item in report["undeclared_dependencies"]], [("app", "plugin")])
        hints = {(item["source"], item["target"]): [(site["line"], site["by"]) for site in item["sites"]]
                 for item in report["hints"]}
        self.assertEqual(hints, {("cpu/arch/quants.c", "backend/quants.h"): [(1, "include-name")],
                                 ("openvino/op.cpp", "ggml-sycl/backend.hpp"): [(1, "include-name")]})
        self.assertEqual(report["sources"]["index"]["fact_references"], 7)
        self.assertNotIn("closing", report)

    def test_a_true_include_of_a_left_out_capability_s_header_still_holds_a_submission_back(self):
        plan = plan_capabilities(self.root, self.answer["manifest"], excluded=["backend", "sycl", "plugin"])
        report = scope_check.check_scope(self.root, plan, self.index)
        self.assertEqual([(item["source"], item["target"]) for item in report["kept_uses_removed"]],
                         [("app/main.cpp", "plugin/extra.h")])
        used = pair(report, "kept_uses_removed", "app/main.cpp", "plugin/extra.h")
        self.assertEqual([(site["line"], site["kind"], site["name"], site["by"]) for site in used["sites"]],
                         [(3, "imports", "plugin/extra.h", "file-path")])
        with self.assertRaises(scope_check.ScopeBlocked):
            scope_check.decide(report, "block")
        self.assertEqual(report["closing"]["capabilities"], ["plugin"])

    def test_both_readers_read_every_edge_alike(self):
        inventory = set(git(self.root, "ls-files").split())
        graph = scope_check._index_references(scope_check._read_index(self.index), inventory)
        facts = sorted((here, there) for here, there, _, fact in graph["edges"] if fact)
        hints = sorted((here, there) for here, there, _, fact in graph["edges"] if not fact)
        self.assertEqual(hints, sorted(FALSE))
        self.assertEqual(facts, sorted({(item[0], item[3]) for item in INCLUDES + PYTHON} - set(FALSE)))
        read = understanding._read_index(self.index)
        owners = {name: [name] for name in inventory}  # every file a capability of its own: no edge is left out
        found = understanding._relations(read["nodes"], read["edges"], inventory, owners)
        self.assertEqual(sorted(found[0]), facts)
        self.assertEqual(sorted(found[1]), hints)
        # The rows a block's digest is made of hold the fact edges alone.
        self.assertEqual(sorted((row[0], row[6]) for row in found[3]["edges"]), facts)


if __name__ == "__main__":
    unittest.main()
