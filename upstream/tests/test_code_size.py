# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Token budgets include runtime data, with one frozen read-only tokenizer."""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import code_size
from nanolize import capability_verification as scoped
from nanolize import verification as legacy
from nanolize.capabilities import plan_capabilities
from nanolize.capability_verification import capture_capability_baseline, verify_capability_scope
from nanolize.repository import collect_snapshot

# How a PDF starts: the version line, then a comment of four bytes above 127 that marks the file as
# binary. Those four bytes are no UTF-8.
PDF = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n"


class CodeSizeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        (self.root / "runtime.json").write_text(json.dumps({"labels": ["left", "right"]}))
        self.manifest = {"schema_version": 1, "name": "Tiny runtime", "goal": "Compute",
            "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}],
            "checks": [{"name": "runtime", "argv": [sys.executable, "-B", "-c", "from core import run; assert run(3) == 6"],
                        "capabilities": ["core"], "compare": "output"}]}

    def plan(self, **kwargs):
        return plan_capabilities(self.root, self.manifest, **kwargs)

    def test_raw_source_configuration_and_unknown_text_use_same_encoder(self):
        (self.root / "labels.txt").write_bytes(b"first\r\nsecond\r\n")
        (self.root / "Makefile").write_text("all:\n\tpython core.py\n")
        (self.root / "README.md").write_text("Human documentation only.\n")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        value = code_size.measure_code_size(self.root)
        encoder = code_size._tokenizer()
        self.assertTrue(value["complete"])
        self.assertEqual(value["tokenizer"], code_size.TOKENIZER)
        self.assertEqual(value["inventory"]["labels.txt"]["tokens"], len(encoder.encode_ordinary("first\r\nsecond\r\n")))
        self.assertEqual(value["total_tokens"], sum(len(encoder.encode_ordinary(data.decode())) for name, data in before.items()
                                                    if name not in {"README.md", "Makefile"}))
        self.assertEqual(value["inventory"]["core.py"]["category"], "source")
        self.assertEqual(value["excluded_files"]["Makefile"]["category"], "launcher_configuration")
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_launcher_configuration_is_neither_production_source_nor_measured(self):
        (self.root / "noxfile.py").write_text("import nox\n\n@nox.session\ndef tests(session):\n    session.run('pytest')\n")
        (self.root / "Makefile").write_text("test:\n\tnox\n")
        original = code_size.measure_code_size(self.root)
        self.assertEqual({name: original["excluded_files"][name]["category"] for name in ("noxfile.py", "Makefile")},
                         {"noxfile.py": "launcher_configuration", "Makefile": "launcher_configuration"})
        plan = self.plan()
        # Planning and measurement agree: no capability must own check orchestration.
        self.assertEqual(plan["inventory"].keys(), {"core.py"})
        self.assertEqual(plan["protected_files"], [])
        self.assertEqual(code_size.measure_code_size(self.root, original=original)["total_tokens"],
                         original["total_tokens"])
        # Only unchanged launcher configuration stays free; a changed copy counts like other text.
        (self.root / "noxfile.py").write_text("import nox\n")
        changed = code_size.measure_code_size(self.root, original=original)
        self.assertEqual(changed["inventory"]["noxfile.py"]["category"], "source")

    TOOLS = {".github/workflows/ci.yml": "on: push\njobs: {}\n", ".devcontainer/setup.sh": "echo hi\n",
             ".pre-commit-config.yaml": "repos: []\n", "pkg/CLAUDE.md": "Instructions.\n",
             ".vscode/settings.json": '{"editor.rulers": [100]}\n'}

    def tools(self, **more):
        for name, text in {**self.TOOLS, **more}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)

    def test_source_that_other_tools_obey_is_neither_production_source_nor_measured(self):
        # No candidate holds an author's file at such a path (rewrite.acted_on), and no capability owns
        # one: a script there was production source by its suffix, to be mapped and counted.
        self.tools(**{"pkg/.github/workflows/run.sh": "echo below a package\n"})
        plain = code_size.measure_code_size(self.root)
        self.assertEqual({name for name, entry in plain["excluded_files"].items() if entry["category"] == "tool_file"},
                         {".devcontainer/setup.sh"})
        # A service reads the top of the repository only: the same name below a package is an ordinary file.
        self.assertEqual(plain["inventory"]["pkg/.github/workflows/run.sh"]["category"], "source")
        self.assertTrue(plain["complete"])
        self.manifest["capabilities"][0]["paths"].append("pkg/.github/workflows/run.sh")
        plan = self.plan()
        self.assertEqual(sorted(plan["inventory"]), ["core.py", "pkg/.github/workflows/run.sh"])
        self.assertEqual(plan["protected_files"], [])
        # A candidate holds the script only as the original's (a frozen input, a carried file): unchanged it
        # stays free, and what a candidate changed or added there counts like any file.
        self.assertEqual(code_size.measure_code_size(self.root, original=plain)["total_tokens"], plain["total_tokens"])
        (self.root / ".devcontainer/setup.sh").write_text("echo changed\n")
        (self.root / ".devcontainer/new.sh").write_text("echo new\n")
        changed = code_size.measure_code_size(self.root, original=plain)
        self.assertEqual({name: changed["inventory"][name]["category"]
                          for name in (".devcontainer/setup.sh", ".devcontainer/new.sh")},
                         {".devcontainer/setup.sh": "source", ".devcontainer/new.sh": "source"})
        self.assertGreater(changed["total_tokens"], plain["total_tokens"])

    def test_a_tools_configuration_file_is_measured_as_it_always_was(self):
        # What the original's size is compared by does not move with the rule for tool files: a workflow,
        # hook configuration and an editor's settings are configuration of the original and count, an
        # agent's instructions are documentation and do not. Only the source among them is left out.
        before = code_size.measure_code_size(self.root)
        self.tools()
        value = code_size.measure_code_size(self.root)
        encoder = code_size._tokenizer()
        counted = (".github/workflows/ci.yml", ".pre-commit-config.yaml", ".vscode/settings.json")
        self.assertEqual({name: value["inventory"][name]["category"] for name in counted},
                         dict.fromkeys(counted, "configuration"))
        self.assertEqual({name: value["inventory"][name]["tokens"] for name in counted},
                         {name: len(encoder.encode_ordinary(self.TOOLS[name])) for name in counted})
        self.assertEqual(value["excluded_files"]["pkg/CLAUDE.md"]["category"], "documentation")
        self.assertEqual(value["source_tokens"], before["source_tokens"])
        self.assertEqual(value["configuration_tokens"],
                         before["configuration_tokens"] + sum(len(encoder.encode_ordinary(self.TOOLS[name])) for name in counted))
        self.assertEqual(value["total_tokens"], value["source_tokens"] + value["configuration_tokens"])
        self.assertTrue(value["complete"])
        # Every category but the script's is the one the path and the suffix give without the rule.
        with patch("nanolize.rewrite.acted_on", return_value=False):
            unruled = code_size.measure_code_size(self.root)
        differing = {name for name in {**value["inventory"], **value["excluded_files"]}
                     if ({**value["inventory"], **value["excluded_files"]}[name]["category"]
                         != {**unruled["inventory"], **unruled["excluded_files"]}[name]["category"])}
        self.assertEqual(differing, {".devcontainer/setup.sh"})
        self.assertEqual(unruled["total_tokens"] - value["total_tokens"],
                         len(encoder.encode_ordinary(self.TOOLS[".devcontainer/setup.sh"])))

    def test_a_metal_shader_is_measured_as_source_and_owned_like_any_source_file(self):
        # Field: seven Metal kernels of a real project were no production source. No capability could
        # own them, and the measurement counted their tokens as configuration.
        text = "#include <metal_stdlib>\nusing namespace metal;\n\nkernel void add(texture2d<float, access::read> a) {}\n"
        (self.root / "kernels").mkdir()
        (self.root / "kernels/Add.metal").write_text(text)
        self.manifest["capabilities"][0]["paths"].append("kernels/Add.metal")
        encoder = code_size._tokenizer()
        tokens = {name: len(encoder.encode_ordinary((self.root / name).read_text()))
                  for name in ("core.py", "runtime.json", "kernels/Add.metal")}
        original = code_size.measure_code_size(self.root)
        self.assertEqual({key: original["inventory"]["kernels/Add.metal"][key] for key in ("category", "tokens", "lines")},
                         {"category": "source", "tokens": tokens["kernels/Add.metal"], "lines": 4})
        self.assertEqual((original["source_tokens"], original["configuration_tokens"]),
                         (tokens["core.py"] + tokens["kernels/Add.metal"], tokens["runtime.json"]))
        code_size.validate_measurement(original, snapshot=collect_snapshot(self.root))
        # Planning and measurement agree: the file is in the inventory, and the capability that names it owns it.
        plan = self.plan()
        self.assertEqual(plan["inventory"].keys(), {"core.py", "kernels/Add.metal"})
        self.assertEqual(plan["capabilities"][0]["files"], ["core.py", "kernels/Add.metal"])
        self.assertEqual(plan["protected_files"], [])
        # A candidate's rewritten shader is source as well, under any spelling of the suffix.
        (self.root / "kernels/Add.metal").write_text("kernel void add() {}\n")
        (self.root / "kernels/Mul.METAL").write_text("kernel void mul() {}\n")
        candidate = code_size.measure_code_size(self.root, original=original)
        self.assertEqual({name: candidate["inventory"][name]["category"] for name in ("kernels/Add.metal", "kernels/Mul.METAL")},
                         {"kernels/Add.metal": "source", "kernels/Mul.METAL": "source"})

    def test_serialized_inline_json_and_txt_do_not_escape_budget(self):
        data = json.dumps({"labels": [f"label_{n}" for n in range(150)]}, separators=(",", ":"))
        path = self.root / "runtime.json";path.write_text(data)
        first = code_size.measure_code_size(self.root)
        self.assertEqual(first["inventory"]["runtime.json"]["lines"], 1)
        self.assertGreater(first["configuration_tokens"], 500)
        path.rename(self.root / "serialized.txt")
        second = code_size.measure_code_size(self.root)
        self.assertEqual(first["total_tokens"], second["total_tokens"])

    def test_renaming_candidate_configuration_to_excluded_suffix_cannot_hide_tokens(self):
        original = code_size.measure_code_size(self.root)
        payload = (self.root / "runtime.json").read_bytes()
        (self.root / "runtime.json").unlink()
        for name in ("README.json", "catalog.md", "catalog.png", "catalog.so", "catalog.ai", "tests/test_runtime.txt"):
            with self.subTest(name=name):
                path = self.root / name;path.parent.mkdir(exist_ok=True)
                path.write_bytes(payload)
                measured = code_size.measure_code_size(self.root, original=original)
                self.assertTrue(measured["complete"])
                self.assertEqual(measured["total_tokens"], original["total_tokens"])
                self.assertEqual(measured["inventory"][name]["category"], "configuration")
                path.unlink()

    def test_original_json_names_and_text_disguised_as_binary_are_counted(self):
        path = self.root / "runtime.json"
        original = code_size.measure_code_size(self.root)
        for name in ("README.json", "catalog.png", "catalog.so", "catalog.ai"):
            path.rename(self.root / name);path = self.root / name
            measured = code_size.measure_code_size(self.root)
            self.assertTrue(measured["complete"])
            self.assertEqual(measured["total_tokens"], original["total_tokens"])
            self.assertIn(name, measured["inventory"])

    def test_only_unchanged_original_documentation_and_binary_assets_are_excluded(self):
        (self.root / "README.md").write_text("Original documentation.\n")
        (self.root / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00")
        original = code_size.measure_code_size(self.root)
        self.assertTrue(original["complete"])
        same = code_size.measure_code_size(self.root, original=original)
        self.assertEqual(same["total_tokens"], original["total_tokens"])
        (self.root / "README.md").write_text(json.dumps({"runtime": list(range(40))}))
        changed = code_size.measure_code_size(self.root, original=original)
        self.assertIn("README.md", changed["inventory"])
        self.assertGreater(changed["total_tokens"], original["total_tokens"])
        (self.root / "icon.png").write_bytes(b"\x89PNG\x00changed")
        changed_binary = code_size.measure_code_size(self.root, original=original)
        self.assertFalse(changed_binary["complete"])
        self.assertEqual(changed_binary["excluded_files"]["icon.png"]["category"], "unmeasured")

    def test_an_illustrator_file_that_holds_a_pdf_is_a_binary_asset_and_the_measurement_stays_complete(self):
        # Field: the two logos of a real project are `.ai` files that hold a PDF. The suffix was not
        # in the table, so they were read as configuration text, could not be decoded and left the
        # measurement of the original incomplete until their owner carried them by hand.
        (self.root / "logo.ai").write_bytes(PDF)
        (self.root / "logo.pdf").write_bytes(PDF)
        original = code_size.measure_code_size(self.root)
        self.assertTrue(original["complete"])
        self.assertEqual(original["warnings"], [])
        self.assertEqual({name: original["excluded_files"][name]["category"] for name in ("logo.ai", "logo.pdf")},
                         {"logo.ai": "binary_asset", "logo.pdf": "binary_asset"})
        self.assertNotIn("logo.ai", [item["path"] for item in code_size.carry_candidates(original)])
        code_size.validate_measurement(original, snapshot=collect_snapshot(self.root))
        # Unchanged in a candidate it stays out of the comparison.
        same = code_size.measure_code_size(self.root, original=original)
        self.assertTrue(same["complete"])
        self.assertEqual(same["excluded_files"]["logo.ai"]["category"], "binary_asset")
        self.assertEqual(same["total_tokens"], original["total_tokens"])
        # Changed in a candidate it is no free file any more and cannot be measured, as with an image.
        (self.root / "logo.ai").write_bytes(PDF + b"\x00changed")
        changed = code_size.measure_code_size(self.root, original=original)
        self.assertFalse(changed["complete"])
        self.assertEqual(changed["excluded_files"]["logo.ai"]["category"], "unmeasured")

    def test_a_compiled_webassembly_module_is_a_binary_asset_and_model_weights_are_not(self):
        # Field report (the issue's run of facebook/react): the project's one .wasm, the build of a library
        # its playground draws diagrams with, left the measurement of the original incomplete, and the
        # Submit of its review was refused for it. It is a compiled object, like a .so.
        wasm = b"\x00asm\x01\x00\x00\x00\x01\x04\x01\x60\x00\x00"
        (self.root / "graph.wasm").write_bytes(wasm)
        original = code_size.measure_code_size(self.root)
        self.assertEqual((original["complete"], original["warnings"]), (True, []))
        self.assertEqual(original["excluded_files"]["graph.wasm"]["category"], "binary_asset")
        self.assertIsNone(code_size.unmeasured_files(original))
        self.assertIsNone(code_size.unmeasured_refusal(original))
        # Left out is the original's file as it is: unchanged in a candidate it stays out of the comparison.
        same = code_size.measure_code_size(self.root, original=original)
        self.assertEqual((same["complete"], same["total_tokens"]), (True, original["total_tokens"]))
        # One that an author changes or adds is free no more. It is read as text, and it is none: the
        # candidate's size is incomplete, as with a .so, so nothing passes by code put into such a file.
        (self.root / "graph.wasm").write_bytes(wasm + b"\x00changed")
        (self.root / "added.wasm").write_bytes(wasm)
        changed = code_size.measure_code_size(self.root, original=original)
        self.assertFalse(changed["complete"])
        self.assertEqual({name: changed["excluded_files"][name]["category"] for name in ("graph.wasm", "added.wasm")},
                         {"graph.wasm": "unmeasured", "added.wasm": "unmeasured"})
        # The text format under that suffix is text: counted, as an old Illustrator file is.
        (self.root / "added.wasm").unlink()
        (self.root / "graph.wasm").write_text("(module (func (export \"run\") (result i32) i32.const 6))\n")
        text = code_size.measure_code_size(self.root)
        self.assertEqual((text["complete"], text["inventory"]["graph.wasm"]["category"]), (True, "configuration"))
        # Model weights and other data a program loads when it runs are not in the list: what cannot be decoded
        # of them leaves the measurement incomplete, and their owner says what becomes of them.
        (self.root / "graph.wasm").write_bytes(wasm)
        for name in ("model.gguf", "model.safetensors", "model.onnx", "table.npy", "blob.bin"):
            (self.root / name).write_bytes(b"\x00\x01\xff\xfe weights" + name.encode())
        weights = code_size.measure_code_size(self.root)
        self.assertFalse(weights["complete"])
        self.assertEqual(sorted(name for name, entry in weights["excluded_files"].items() if entry["category"] == "unmeasured"),
                         ["blob.bin", "model.gguf", "model.onnx", "model.safetensors", "table.npy"])

    def test_the_files_that_cannot_be_measured_are_named_with_their_sizes_in_bounded_form(self):
        self.assertIsNone(code_size.unmeasured_files(code_size.measure_code_size(self.root)))
        for number in range(25):
            (self.root / ("weights-%02d.bin" % number)).write_bytes(b"\x00\xff" * (number + 1))
        measured = code_size.measure_code_size(self.root)
        found = code_size.unmeasured_files(measured)
        self.assertEqual((found["count"], found["bytes"], found["more"]), (25, sum(2 * (number + 1) for number in range(25)), 5))
        # The largest first, each with its path and its size: what a host puts into the manifest's carry.
        self.assertEqual(found["files"][:2], [{"path": "weights-24.bin", "bytes": 50}, {"path": "weights-23.bin", "bytes": 48}])
        self.assertEqual((len(found["files"]), found["files"][-1]), (code_size.MAX_UNMEASURED, {"path": "weights-05.bin", "bytes": 12}))
        self.assertRegex(found["consequence"], "^A Submit of a review of this plan is refused while these files are in it")
        self.assertEqual(len(found["ways_out"]), 2)
        self.assertIn("carry list", found["ways_out"][0])
        # The sentence of the Submit, word for word as it always was: the first five and how many more.
        self.assertEqual(code_size.unmeasured_refusal(measured), (
            "The size of these files of the original cannot be measured (they are not text, or hold more text than a "
            "measurement reads), so no candidate's size could be compared with it: weights-24.bin, weights-23.bin, "
            "weights-22.bin, weights-21.bin, weights-20.bin and 20 more. Name them in carry to have them carried into "
            "every candidate unchanged and uncounted, or remove them from the reviewed tree."))
        few = code_size.unmeasured_files(measured, most=30)
        self.assertEqual((len(few["files"]), "more" in few), (25, False))
        # Carried, they are neither read nor counted, and nothing is left to say.
        carried = code_size.measure_code_size(self.root, carried=["weights-%02d.bin" % number for number in range(25)])
        self.assertEqual((carried["complete"], code_size.unmeasured_files(carried)), (True, None))
        # No link among them: no word of links, in the answer or in the Submit's sentence.
        self.assertNotIn("link", json.dumps(found))
        self.assertNotIn("symbolic", code_size.unmeasured_refusal(measured))

    def test_a_symbolic_link_among_the_files_that_cannot_be_measured_is_said_to_be_one(self):
        # Review round2-a, W3: a link to a binary file was listed with "name them in carry" as the way
        # out, and the plan refuses to carry a link. What is said of it is what clears it.
        (self.root / "blob.dat").write_bytes(b"\x00\xff" * 50)
        os.symlink("blob.dat", self.root / "link-in.dat")
        measured = code_size.measure_code_size(self.root)
        self.assertEqual({name: entry.get("link") for name, entry in measured["excluded_files"].items()
                          if entry["category"] == "unmeasured"}, {"blob.dat": None, "link-in.dat": True})
        found = code_size.unmeasured_files(measured)
        self.assertEqual(found["files"], [{"path": "blob.dat", "bytes": 100}, {"path": "link-in.dat", "bytes": 100, "link": True}])
        self.assertEqual(len(found["ways_out"]), 3)
        self.assertEqual(found["ways_out"][2], "A file marked link is not named in carry: " + code_size.LINK_WAY_OUT + ".")
        self.assertIn("replace by that file, which can then be carried, or to remove", found["ways_out"][2])
        self.assertTrue(code_size.unmeasured_refusal(measured).endswith(
            "or remove them from the reviewed tree. Of them, link-in.dat is a symbolic link: " + code_size.LINK_WAY_OUT + "."))
        # What the sentence says is what happens: with the file it points at carried, the link is still there.
        carried = code_size.measure_code_size(self.root, carried=["blob.dat"])
        self.assertEqual([item["path"] for item in code_size.unmeasured_files(carried)["files"]], ["link-in.dat"])
        # And replaced by the file, it is a file like the other, which is carried.
        (self.root / "link-in.dat").unlink()
        (self.root / "link-in.dat").write_bytes(b"\x00\xff" * 50)
        replaced = code_size.measure_code_size(self.root, carried=["blob.dat", "link-in.dat"])
        self.assertEqual((replaced["complete"], code_size.unmeasured_files(replaced)), (True, None))
        # Several links are named, the first three.
        for number in range(5):
            os.symlink("blob.dat", self.root / ("more-%d.dat" % number))
        self.assertIn(" Of them, more-0.dat, more-1.dat, more-2.dat and 2 more are symbolic links: ",
                      code_size.unmeasured_refusal(code_size.measure_code_size(self.root, carried=["link-in.dat"])))

    def test_images_fonts_and_design_files_of_the_original_that_are_not_text_are_binary_assets(self):
        names = ["art" + suffix for suffix in (".ai", ".eps", ".psd", ".bmp", ".tif", ".tiff", ".icns", ".otf",
                                                ".avif", ".heic")] + ["SHOUT.AI"]
        for name in names:
            (self.root / name).write_bytes(b"\x00\x01\xff\xfe not text")
        original = code_size.measure_code_size(self.root)
        self.assertTrue(original["complete"])
        self.assertEqual({name: original["excluded_files"][name]["category"] for name in names},
                         dict.fromkeys(names, "binary_asset"))
        # Runtime data that cannot be decoded is still not waved through by its name.
        for name in ("table.bin", "table.dat", "bundle.zip"):
            with self.subTest(name=name):
                (self.root / name).write_bytes(b"\x00\x01\xff\xfe not text")
                measured = code_size.measure_code_size(self.root)
                self.assertFalse(measured["complete"])
                self.assertEqual(measured["excluded_files"][name]["category"], "unmeasured")
                (self.root / name).unlink()

    def test_original_tests_frozen_new_test_named_implementation_is_counted(self):
        tests = self.root / "tests";tests.mkdir()
        (tests / "test_core.py").write_text("assert True\n")
        original = code_size.measure_code_size(self.root)
        (tests / "test_hidden_runtime.py").write_text("VALUES = " + repr(list(range(200))) + "\n")
        measured = code_size.measure_code_size(self.root, original=original)
        self.assertIn("tests/test_core.py", measured["excluded_files"])
        self.assertIn("tests/test_hidden_runtime.py", measured["inventory"])
        self.assertGreater(measured["source_tokens"], original["source_tokens"])
        (tests / "test_core.py").write_text("VALUES = [1, 2, 3]\n")
        self.assertIn("tests/test_core.py", code_size.measure_code_size(self.root, original=original)["inventory"])

    def test_undecodable_runtime_and_incomplete_snapshot_are_not_complete(self):
        (self.root / "serialized.bin").write_bytes(b"\x00\xff\x01")
        value = code_size.measure_code_size(self.root)
        self.assertFalse(value["complete"])
        self.assertEqual(value["excluded_files"]["serialized.bin"]["category"], "unmeasured")
        forged = copy.deepcopy(value);forged.update(complete=True, warnings=[])
        with self.assertRaises(ValueError):code_size.validate_measurement(forged)
        (self.root / "serialized.bin").unlink()
        snapshot = collect_snapshot(self.root);snapshot.update(complete=False, warnings=["Bounded snapshot incomplete"])
        self.assertFalse(code_size.measure_code_size(self.root, snapshot=snapshot)["complete"])

    def test_a_file_the_snapshot_only_hashed_is_measured_without_being_held_whole(self):
        # Review A-7: a file that is neither source, a test nor a dependency file counts nothing against the
        # snapshot's byte limit and is hashed there block by block. The measurement then read each such file
        # whole (to learn that a video is no text) and tokenized every text among them whole: 582 MiB for one
        # 256 MB video, where the limit had bounded every reader before. Now it reads them as the snapshot
        # did, with the same answers as the whole read gave.
        import tracemalloc
        block = 1024 * 1024
        media = bytes(range(256)) * (16 * 4096)  # 16 MiB, and no UTF-8 from its 129th byte on
        rows = "row 1\n" * ((block - 1) // 6) + " " * ((block - 1) % 6)  # one byte less than a block
        text = (rows + "\u00e9" + "tail\n") * 2  # a character of two bytes across the edge of the first block
        (self.root / "demo.mp4").write_bytes(media)  # by its suffix a binary asset where it is no text
        (self.root / "weights.bin").write_bytes(media)  # runtime data that cannot be decoded
        (self.root / "cut.bin").write_bytes(b"x" * block + b"\xc3")  # ends inside a character
        (self.root / "zero.dat").write_bytes(b"y" * (block + 5) + b"\0" + b"z" * 10)  # UTF-8, and a NUL
        (self.root / "late.dat").write_bytes(b"\0" + b"y" * (block + 5) + b"\xff")  # a NUL, and then no UTF-8
        (self.root / "rows.jsonl").write_text(text, encoding="utf-8")
        (self.root / "logo.eps").write_text("%!PS-Adobe-3.0\n" * 3)  # text behind a binary asset's suffix
        snapshot = collect_snapshot(self.root)
        self.assertTrue(snapshot["complete"])
        encoder = code_size._tokenizer()  # loaded before memory is watched
        tracemalloc.start()
        try:
            value = code_size.measure_code_size(self.root, snapshot=snapshot, carried=["rows.jsonl"])
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # 35 MiB of files that are no text were read, a block at a time; before, each was held whole.
        self.assertLess(peak, 8 * block, peak)
        self.assertEqual({name: entry["category"] for name, entry in value["excluded_files"].items()}, {
            "demo.mp4": "binary_asset", "weights.bin": "unmeasured", "cut.bin": "unmeasured", "zero.dat": "unmeasured",
            "late.dat": "unmeasured", "rows.jsonl": "carried"})
        # The words of the whole read: what decoding the file raised, a NUL only where it decodes.
        self.assertEqual(value["warnings"], ["Token measurement unavailable for cut.bin: UnicodeDecodeError",
                                             "Token measurement unavailable for late.dat: UnicodeDecodeError",
                                             "Token measurement unavailable for weights.bin: UnicodeDecodeError",
                                             "Token measurement unavailable for zero.dat: UnicodeError"])
        self.assertEqual(value["inventory"]["logo.eps"]["category"], "configuration")
        # Text is held and counted as it always was, also where a character lies across two blocks.
        counted = code_size.measure_code_size(self.root, snapshot=snapshot)
        self.assertEqual(counted["inventory"]["rows.jsonl"], {
            "category": "configuration", "tokens": len(encoder.encode_ordinary(text)),
            "lines": len(text.encode().splitlines()), "sha256": snapshot["files"]["rows.jsonl"]["sha256"],
            "bytes": len(text.encode())})
        # A file that changed since the snapshot, or grew, is said as before.
        (self.root / "logo.eps").write_text("%!PS-Adobe-3.1\n" * 3)
        (self.root / "runtime.json").write_text(json.dumps({"labels": ["left", "right", "middle"]}))
        changed = code_size.measure_code_size(self.root, snapshot=snapshot, carried=["rows.jsonl"])
        self.assertEqual(sorted(set(changed["warnings"]) - set(value["warnings"])), [
            "Token measurement unavailable for logo.eps: ValueError",
            "Token measurement unavailable for runtime.json: ValueError"])

    def test_a_measurement_holds_a_bounded_amount_of_text_of_the_files_a_snapshot_only_hashed(self):
        # Review A-7: a text file of any size (a table of rows, a log) passes the snapshot now, and the
        # measurement tokenized it whole: 16 times its bytes in memory. Of such text a measurement holds as
        # much in all as a snapshot reads of source, in the order of the paths; a file beyond that is
        # unmeasured by its name, and its owner carries it, as for a file that is no text.
        (self.root / "a.jsonl").write_text('{"row": 1}\n' * 6)   # 66 bytes
        (self.root / "b.jsonl").write_text('{"row": 2}\n' * 6)   # 66 bytes: beyond what is left of 110
        (self.root / "c.json").write_text('{"c": 3}\n')           # 9 bytes: fits again, and so do runtime.json's 29
        with patch.object(code_size, "MAX_TOTAL_BYTES", 110):
            value = code_size.measure_code_size(self.root)
            self.assertFalse(value["complete"])
            self.assertEqual(value["warnings"], [
                "Token measurement unavailable for b.jsonl: more text than a measurement holds of files that are "
                "neither source, tests nor dependency files (110 bytes in all)"])
            self.assertEqual({name: entry["category"] for name, entry in value["excluded_files"].items()},
                             {"b.jsonl": "unmeasured"})
            self.assertEqual(sorted(value["inventory"]), ["a.jsonl", "c.json", "core.py", "runtime.json"])
            self.assertEqual([item for item in code_size.carry_candidates(value) if item["reason"] == "unmeasured"],
                             [{"path": "b.jsonl", "reason": "unmeasured", "bytes": 66}])
            # Source counts against the snapshot's own limit and never against this one.
            (self.root / "wide.py").write_text("VALUE = '" + "v" * 200 + "'\n")
            self.assertEqual(code_size.measure_code_size(self.root)["inventory"]["wide.py"]["category"], "source")
            # Carried, the file is not read at all, and the measurement is complete.
            carried = code_size.measure_code_size(self.root, carried=["b.jsonl"])
            self.assertEqual((carried["complete"], carried["excluded_files"]["b.jsonl"]["category"]), (True, "carried"))
            # What the carried files hold is counted the same way: text within the bound, and nothing of a
            # file that is no text or of text beyond it.
            (self.root / "table.bin").write_bytes(bytes(range(256)) * 8)
            both = code_size.measure_code_size(self.root, carried=["a.jsonl", "b.jsonl", "table.bin"])
            encoder = code_size._tokenizer()
            self.assertEqual(code_size.carried_tokens(self.root, both), {
                "tokens": len(encoder.encode_ordinary('{"row": 1}\n' * 6)), "files": 1})
        self.assertEqual(code_size.carried_tokens(self.root, both), {
            "tokens": sum(len(encoder.encode_ordinary('{"row": %d}\n' % row * 6)) for row in (1, 2)), "files": 2})

    def test_a_link_to_a_directory_without_production_source_is_measured_as_nothing(self):
        # SWE-agent: docs/assets/readme_assets is a link to a directory of images. The snapshot holds it as
        # its link text, and the files it leads to are measured where they are: the entry has no bytes to
        # count. Read like a file it would be "Token measurement unavailable ...: IsADirectoryError", an
        # unmeasured file, and the plan's size baseline incomplete.
        import os
        import subprocess
        from nanolize.capabilities import discover_capabilities
        from nanolize.repository import fingerprint
        (self.root / "assets").mkdir()
        (self.root / "assets" / "logo.svg").write_text("<svg/>\n")
        (self.root / "docs").mkdir()
        os.symlink("../assets", self.root / "docs" / "readme_assets")
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        value = code_size.measure_code_size(self.root)
        self.assertEqual((value["complete"], value["warnings"]), (True, []))
        self.assertEqual(value["inventory"]["docs/readme_assets"], {
            "category": "configuration", "tokens": 0, "lines": 0, "sha256": fingerprint(b"", "../assets"), "bytes": 0})
        self.assertGreater(value["inventory"]["assets/logo.svg"]["tokens"], 0)
        self.assertNotIn("docs/readme_assets/logo.svg", value["inventory"])
        plan = self.plan()
        self.assertEqual((plan["complete"], plan["warnings"], plan["baseline"]["complete"]), (True, [], True))
        # A candidate that holds the same link measures it the same way.
        self.assertEqual(code_size.measure_code_size(self.root, original=value)["inventory"]["docs/readme_assets"]["tokens"], 0)
        # The discovery reads an excerpt of every file named like a readme: this entry is no file to read.
        self.assertEqual([item["path"] for item in discover_capabilities(self.root)["evidence"]], [])

    def test_a_file_that_does_not_parse_is_counted_and_what_was_not_read_leaves_a_subtotal(self):
        # A count is a subtotal where the tree was not listed or read as it is. A Python file that does not
        # parse was read: its tokens are counted like any file's, and the measurement is complete.
        (self.root / "broken.py").write_text("def broken(\n")
        snapshot = collect_snapshot(self.root)
        self.assertFalse(snapshot["complete"])
        value = code_size.measure_code_size(self.root, snapshot=snapshot)
        self.assertEqual((value["complete"], value["warnings"]), (True, []))
        self.assertEqual(value["inventory"]["broken.py"]["tokens"], len(code_size._tokenizer().encode_ordinary("def broken(\n")))
        # A file that was not read (a link out of the repository) still leaves a subtotal, and a measurement
        # that claims to be complete for such a snapshot is refused.
        outside = self.root.parent / (self.root.name + "-outside.py")
        outside.write_text("x = 1\n")
        self.addCleanup(outside.unlink)
        (self.root / "linked.py").symlink_to(outside)
        snapshot = collect_snapshot(self.root)
        value = code_size.measure_code_size(self.root, snapshot=snapshot)
        self.assertEqual((value["complete"], value["warnings"]), (False, ["Skipped external symbolic link: linked.py"]))
        forged = copy.deepcopy(value)
        forged.update(complete=True, warnings=[])
        with self.assertRaisesRegex(ValueError, "Incomplete repository cannot claim complete token measurement"):
            code_size.validate_measurement(forged, snapshot=snapshot)

    def test_policy_totals_and_file_coverage_tampering_rejected(self):
        snapshot = collect_snapshot(self.root);value = code_size.measure_code_size(self.root, snapshot=snapshot)
        for change in [lambda v: v.pop("tokenizer"), lambda v: v["tokenizer"].update(encoding="other"),
                       lambda v: v.update(total_tokens=v["total_tokens"] + 1), lambda v: v["inventory"].pop("runtime.json")]:
            forged=copy.deepcopy(value);change(forged)
            with self.assertRaises(ValueError):code_size.validate_measurement(forged, snapshot=snapshot)
        forged=copy.deepcopy(value);entry=forged["inventory"].pop("runtime.json")
        forged["excluded_files"]["runtime.json"]={"category":"documentation","sha256":entry["sha256"],"bytes":entry["bytes"]}
        forged["configuration_tokens"]-=entry["tokens"];forged["total_tokens"]-=entry["tokens"]
        with self.assertRaisesRegex(ValueError,"classification"):code_size.validate_measurement(forged,snapshot=snapshot)

    def test_plan_protects_config_cost_without_requiring_capability_mapping(self):
        plan = self.plan(retain_percent=50)
        self.assertEqual(plan["inventory"].keys(), {"core.py"})
        self.assertEqual(plan["protected_configuration_files"], ["runtime.json"])
        self.assertEqual(plan["selection"]["configuration_tokens"], plan["baseline"]["configuration_tokens"])
        self.assertEqual(plan["source_budget"]["target_tokens"], plan["baseline"]["total_tokens"] // 2)
        self.assertEqual(plan["source_budget"]["tokenizer"], code_size.TOKENIZER)

    def test_configuration_growth_fails_final_budget_with_identical_source(self):
        plan = self.plan(retain_percent=100)
        baseline = capture_capability_baseline(self.root, plan, allow_execution=True)
        (self.root / "runtime.json").write_text(json.dumps({"labels": list(range(400))}, separators=(",", ":")))
        result = verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual(result["tests"]["passed"], 1)
        self.assertEqual(result["actual_size"]["source_lines"], plan["baseline"]["source_lines"])
        self.assertEqual(result["actual_size"]["tokenizer"], plan["size_measurement"]["tokenizer"])
        self.assertEqual(result["budget_status"], "unmet")
        self.assertFalse(result["actual_size"]["target_met"])
        self.assertIn("runtime.json", result["actual_size"]["counted_files"])

    def test_forged_or_missing_original_policy_cannot_be_captured(self):
        original = self.plan(retain_percent=100)
        for mutate in [lambda p:p.pop("size_measurement"), lambda p:p["source_budget"].update(metric="lines"),
                       lambda p:p["size_measurement"]["tokenizer"].update(version="changed")]:
            plan=copy.deepcopy(original);mutate(plan)
            with self.assertRaises(ValueError):capture_capability_baseline(self.root, plan, allow_execution=True)

    def test_final_validation_cannot_drop_or_replace_original_measurement(self):
        baseline = capture_capability_baseline(self.root, self.plan(retain_percent=100), allow_execution=True)
        original = legacy._load_baseline(Path(baseline["original_baseline_path"]))
        wrapper = json.loads(Path(baseline["baseline_path"]).read_text())
        for mutate in (lambda p: p.pop("size_measurement"),
                       lambda p: p["size_measurement"]["tokenizer"].update(encoding="other")):
            plan = copy.deepcopy(wrapper["plan"]);mutate(plan)
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                scoped._validate_frozen_plan(plan, original)

    def test_unsupported_candidate_resource_cannot_pass_size_gate(self):
        baseline = capture_capability_baseline(self.root, self.plan(retain_percent=100), allow_execution=True)
        (self.root / "runtime.blob").write_bytes(b"\x00\xfe\x01")
        result = verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual(result["budget_status"], "unverified")
        self.assertFalse(result["actual_size"]["target_met"])

    def test_check_cannot_delete_large_runtime_config_to_pass_budget(self):
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c",
            "from pathlib import Path; p=Path('runtime.json'); p.unlink() if p.stat().st_size > 100 else None"]
        baseline = capture_capability_baseline(self.root, self.plan(retain_percent=100), allow_execution=True)
        (self.root / "runtime.json").write_text(json.dumps(list(range(500))))
        result = verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["budget_status"], "unverified")
        self.assertFalse(result["actual_size"]["target_met"])
        self.assertIn("checks_modified_token_inputs", {item["code"] for item in result["issues"]})
        self.assertGreater(result["actual_size"]["total_tokens"], result["actual_size"]["target_tokens"])


if __name__ == "__main__":
    unittest.main()
