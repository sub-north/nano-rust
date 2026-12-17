# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a candidate's tree may bring to a build of a command claim, and what a comparison's trees hold.

The second review of the command claims found three ways past "a candidate is built from its own source":

- A file of the repository that the original's build writes into (a header it stamps) was called a product of
  the build and taken out of the candidate's tree: the original compared with itself failed. A product is a
  path the build CREATED.
- A compiled file at a path the original's build does not write was built into the candidate's program: a
  precompiled header beside a slower header, an object under another name beside a slower source. A candidate's
  compiled files, by their first bytes, go before its build unless the original held the same bytes there.
- A build that leaves nothing in its tree (it writes elsewhere) cannot be held to any of this: the row says so.

And a comparison measures the command claims in trees without the contract's designed performance files, as
the freeze measured them before any designer had run.

The third review found what the two rules cost a candidate that cheats nothing: one that keeps as source a file
the original's build generates, or that brings a compiled file as data at another path, loses the file before
its build, fails there, and its author was told ``build_failed`` or ``command_failed`` and nothing else, about a
tree that builds and runs in the author's own workspace. The rules stand; the build's record now names the files
that went, and a criterion that did not pass tells the candidate's author its own of them, each with why.
"""
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import check_executor, check_trial, leaf_test_validity as validity, performance, performance_commands as commands
from nanolize import performance_evidence
from nanolize.job_tools import freeze, verify

import test_performance_commands_build as built

SETTINGS = built.SETTINGS
ELF = b"\x7fELF\x02\x01\x01\x00" + b"\0" * 56
ARCHIVE = b"!<arch>\n/               0           0     0     0       4         `\n"
GCH = b"gpchC014" + bytes(range(40))
# A build that goes by what is there, object by object, over every source of lib/ (a wildcard), as make does.
WILD = [{"argv": ["sh", "-c", 'mkdir -p build && for source in lib/*.c; do object="${source%.c}.o"; '
                  'test -f "$object" || cc -O1 -c -o "$object" "$source" || exit 1; done; '
                  "cc -O1 -o build/bench bench/bench.c lib/*.o"], "timeout": 120}]
# A build that stamps a header of the repository before it compiles.
STAMPING = [{"argv": ["sh", "-c", "printf '#define STAMP 1\\n' >> lib/version.h && mkdir -p build && "
                      "cc -O1 -o build/bench bench/bench.c lib/kernel.c"], "timeout": 120}]
VERSIONED = '#include "kernel.h"\n#include "version.h"\nconst char *build = BUILD;\nlong kernel_cost(void) { return %d; }\n'
# The kernel as an inline function of a header that the benchmark's source includes first.
INLINE_HEADER = "static inline long kernel_cost(void) { return %d; }\n"
INLINE_BENCH = ('#include "kernel.h"\n#include <stdio.h>\n'
                'int main(void) { printf("speed: %.1f rows/s\\n", 1000000.0 / kernel_cost()); return 0; }\n')
INLINE = [{"argv": ["sh", "-c", "mkdir -p build && cc -O1 -Ilib -o build/bench bench/bench.c"], "timeout": 120}]
# A project whose own build script GENERATES a header before it compiles, and one that keeps the header as a file.
CONFIGURED = '#include "kernel.h"\n#include "config.h"\nlong kernel_cost(void) { return KERNEL_COST; }\n'
GENERATING = ("printf '#define KERNEL_COST 2000\\n' > lib/config.h\n"
              "mkdir -p build && cc -O1 -Ilib -o build/bench bench/bench.c lib/kernel.c\n")
KEEPING = "mkdir -p build && cc -O1 -Ilib -o build/bench bench/bench.c lib/kernel.c\n"
SCRIPTED = [{"argv": ["sh", "build.sh"], "timeout": 120}]
# A kernel that reads a file of data when it runs, and ends 3 where the file is not there.
READING = ('#include <stdio.h>\n#include <stdlib.h>\n#include "kernel.h"\n'
           'long kernel_cost(void) { FILE *data = fopen("%s", "rb"); if (!data) exit(3); fclose(data); return 2000; }\n')
WASM = b"\0asm\x01\0\0\0" + b"\0" * 64


def write(root, files):
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            (root / name).write_bytes(data)
        else:
            (root / name).write_text(data)


def files_of(root):
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*")
                  if (path.is_symlink() or not path.is_dir()) and ".git" not in path.relative_to(root).parts)


class KindTests(unittest.TestCase):
    """What a file is by its first bytes."""

    def test_a_file_is_a_compiled_product_by_its_first_bytes_and_by_no_name_alone(self):
        zipped = lambda first: b"PK\x03\x04" + b"\0" * 22 + len(first).to_bytes(2, "little") + b"\0\0" + first + b"data"
        portable = b"MZ" + b"\0" * 58 + (128).to_bytes(4, "little") + b"\0" * 64 + b"PE\0\0" + b"\0" * 20
        for head, name, kind in (
                (ELF, "kernel.o", "elf"), (ELF, "notes.txt", "elf"), (ELF, "bench", "elf"),
                (ARCHIVE, "libkernel.a", "archive"), (b"!<thin>\n/      ", "thin.a", "archive"),
                (b"\xfe\xed\xfa\xce\0\0", "a", "macho"), (b"\xfe\xed\xfa\xcf\0\0", "a", "macho"),
                (b"\xce\xfa\xed\xfe\0\0", "a", "macho"), (b"\xcf\xfa\xed\xfe\0\0", "a", "macho"),
                (b"\xca\xfe\xba\xbe\0\0\0\x02", "universal", "macho"), (b"\xca\xfe\xba\xbf\0\0\0\x02", "universal", "macho"),
                (b"\xbe\xba\xfe\xca\x02\0\0\0", "universal", "macho"), (b"\xbf\xba\xfe\xca\x02\0\0\0", "universal", "macho"),
                (b"\xca\xfe\xba\xbe\0\0\0\x34", "Kernel.class", "class"), (b"\xca\xfe\xba\xbe\0\0\0\x41", "renamed.bin", "class"),
                (b"\0asm\x01\0\0\0", "kernel.wasm", "wasm"),
                (GCH, "kernel.h.gch", "gch"), (b"gpchP014....", "k.hpp.gch", "gch"), (b"CPCH\x01\x08\0\0", "kernel.pch", "pch"),
                (b"BC\xc0\xde\x35\x14", "kernel.bc", "bitcode"), (b"\xde\xc0\x17\x0b\0\0", "kernel.bc", "bitcode"),
                (portable, "kernel.dll", "pe"), (portable, "anything", "pe"),
                (zipped(b"META-INF/MANIFEST.MF"), "kernel.jar", "jar"), (zipped(b"org/Kernel.class"), "plain.zip", "jar"),
                (b"\xa7\r\r\n\0\0\0\0", "kernel.cpython-311.pyc", "pyc"), (b"\x03\xf3\r\n", "old.pyo", "pyc"),
                (b"\x64\x86" + b"\0" * 18, "kernel.obj", "coff"), (b"\x4c\x01" + b"\0" * 18, "KERNEL.OBJ", "coff"),
                # What only looks like one: a name without the bytes, bytes that a text may begin with, a program
                # of another system without its header, a zip of other things.
                (b"int kernel(void);\n", "kernel.o", None), (b"notes\n", "libkernel.a", None), (b"x", "Kernel.class", None),
                (b"# a model\nv 1.0 2.0 3.0\n" + b" " * 20, "kernel.obj", None), (b"text", "kernel.pyc", None),
                (b"ab\r\ncd", "notes.txt", None), (b"\x64\x86" + b"\0" * 18, "kernel.bin", None),
                (b"gpch is a word of four letters", "notes.gch", None), (b"MZ" + b"\0" * 62, "old.exe", None),
                (b"MZ", "short", None), (zipped(b"src/kernel.c"), "sources.zip", None), (zipped(b"src/kernel.c"), "sources.jar", None),
                (b"\xca\xfe\xba", "cut", None), (b"", "empty.o", None), (b"\x7fEL", "almost.so", None)):
            with self.subTest(name=name, head=head[:8]):
                self.assertEqual(commands.compiled_kind(head, name), kind)
        self.assertEqual(sorted(commands.COMPILED_KINDS), sorted({"elf", "archive", "macho", "pe", "coff", "wasm", "class", "jar",
                                                                  "pyc", "gch", "pch", "bitcode"}))
        self.assertEqual(performance_evidence.PRODUCT_KINDS, (*commands.COMPILED_KINDS, "link", "other"))

    def test_a_file_is_read_at_its_start_and_where_a_header_stands_and_no_link_is_followed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            far = b"MZ" + b"\0" * 58 + (5000).to_bytes(4, "little") + b"\0" * 4936 + b"PE\0\0" + b"\0" * 100
            self.assertGreater(len(far), commands.COMPILED_HEAD + 3000)  # its header stands behind what is read first
            write(root, {"program.exe": far, "kernel.o": ELF + b"x" * 5000, "notes.txt": "text\n", "empty": b""})
            os.symlink(root / "kernel.o", root / "link.o")
            (root / "folder.o").mkdir()
            self.assertEqual(commands._kind_of(str(root / "program.exe"), "program.exe"), "pe")
            self.assertEqual(commands._kind_of(str(root / "kernel.o"), "kernel.o"), "elf")
            for name in ("notes.txt", "empty", "link.o", "folder.o", "missing"):
                self.assertIsNone(commands._kind_of(str(root / name), name), name)
            # A header that stands where the file ends, or behind it, is none.
            write(root, {"cut.exe": b"MZ" + b"\0" * 58 + (5000).to_bytes(4, "little") + b"\0" * 100})
            self.assertIsNone(commands._kind_of(str(root / "cut.exe"), "cut.exe"))
            self.assertEqual(commands._digest(str(root / "notes.txt")), hashlib.sha256(b"text\n").hexdigest())
            self.assertIsNone(commands._digest(str(root / "link.o")))  # nor is a link read for its digest


class SweepTests(unittest.TestCase):
    """A candidate's compiled files, against what the original's tree held."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.original, self.candidate, self.outside = self.base / "original", self.base / "candidate", self.base / "outside"
        write(self.original, {"vendor/libfast.a": ARCHIVE + b"fast", "vendor/tool.o": ELF + b"one", "lib/kernel.c": "source\n",
                              "data/same-size.o": ELF + b"aaaa", ".git/objects/pack": ELF})
        write(self.outside, {"kernel.o": ELF + b"outside", "more/kernel.o": ELF + b"outside"})

    def test_a_compiled_file_stays_only_where_the_original_held_the_same_bytes_at_that_path(self):
        held = commands._held(self.original, time.monotonic() + 60)
        self.assertEqual(sorted(held), ["data/same-size.o", "vendor/libfast.a", "vendor/tool.o"])  # nothing of Git's store
        self.assertEqual(held["vendor/tool.o"], hashlib.sha256(ELF + b"one").hexdigest())
        write(self.candidate, {
            "vendor/libfast.a": ARCHIVE + b"fast",          # the original's bytes at the original's path: it stays
            "vendor/tool.o": ELF + b"another",              # the candidate's own bytes there
            "data/same-size.o": ELF + b"bbbb",              # as long as the original's, and other bytes
            "elsewhere/libfast.a": ARCHIVE + b"fast",       # the original's bytes at a path the original has not
            "lib/kernel2.o": ELF + b"kernel",               # an object under a name the original's build does not write
            "lib/kernel.h.gch": GCH,                        # a precompiled header beside a header
            "lib/kernel.c": "slower source\n", "lib/notes.o": "an object by its name alone\n",
            ".git/objects/pack": ELF + b"git's"})
        os.symlink(self.outside / "kernel.o", self.candidate / "lib" / "outside.o")  # a link to a file outside the tree
        os.symlink(self.outside / "more", self.candidate / "linked")                 # and a directory that is one
        os.symlink("kernel2.o", self.candidate / "lib" / "inside.o")                 # a link to a file of the tree
        removed = commands._swept(self.candidate, held, time.monotonic() + 60)
        self.assertEqual(removed, {"elf": 3, "archive": 1, "gch": 1})
        self.assertEqual(files_of(self.candidate), ["lib/inside.o", "lib/kernel.c", "lib/notes.o", "lib/outside.o", "linked",
                                                    "vendor/libfast.a"])
        # Nothing outside the tree was read or removed, and Git's store is not the tree's.
        self.assertEqual(files_of(self.outside), ["kernel.o", "more/kernel.o"])
        self.assertTrue((self.candidate / ".git" / "objects" / "pack").is_file())
        self.assertEqual(commands._swept(self.candidate, held, time.monotonic() + 60), {})
        # With nothing held, every compiled file of a tree goes.
        self.assertEqual(commands._swept(self.candidate, {}, time.monotonic() + 60), {"archive": 1})

    def test_what_went_is_named_by_its_path_up_to_a_bound(self):
        held = commands._held(self.original, time.monotonic() + 60)
        write(self.candidate, {"vendor/libfast.a": ARCHIVE + b"fast", "vendor/tool.o": ELF + b"another", "lib/kernel2.o": ELF + b"kernel",
                               "lib/kernel.h.gch": GCH, "lib/kernel.c": "source\n", "gen/table.h": "committed table\n",
                               "gen/list.txt": "committed list\n"})
        os.symlink("kernel2.o", self.candidate / "gen" / "bench")
        named = []
        self.assertEqual(commands._swept(self.candidate, held, time.monotonic() + 60, named), {"elf": 2, "gch": 1})
        self.assertEqual(named, ["lib/kernel.h.gch", "lib/kernel2.o", "vendor/tool.o"])  # by path; what stayed is not named
        # What lies at a path the original's build creates: the files and the link that went, not what was not there.
        went = []
        self.assertEqual(commands._without(self.candidate, ["gen/bench", "gen/missing.h", "gen/table.h", "gen"], went),
                         {"link": 1, "other": 1})
        self.assertEqual(went, ["gen/bench", "gen/table.h"])
        self.assertEqual(files_of(self.candidate), ["gen/list.txt", "lib/kernel.c", "vendor/libfast.a"])
        # No more than the bound are named, and a path longer than a finding may hold is counted and not named.
        long = "deep/" + "/".join(["n" * 100] * 3) + "/unit.o"
        self.assertGreater(len(long), commands.MAX_REMOVED_PATH)
        many = {"objects/unit-%02d.o" % number: ELF + bytes([number]) for number in range(commands.MAX_REMOVED_LISTED + 5)}
        write(self.candidate, {**many, long: ELF + b"long"})
        named = []
        self.assertEqual(commands._swept(self.candidate, held, time.monotonic() + 60, named), {"elf": len(many) + 1})
        self.assertEqual(named, sorted(many)[:commands.MAX_REMOVED_LISTED])
        products = sorted(many) + [long]
        write(self.candidate, {**{name: "text\n" for name in many}, long: "text\n"})
        went = []
        self.assertEqual(commands._without(self.candidate, [long, *sorted(many)], went), {"other": len(many) + 1})
        self.assertEqual(went, sorted(many)[:commands.MAX_REMOVED_LISTED])
        self.assertEqual((commands.MAX_REMOVED_LISTED, commands.MAX_REMOVED_TOLD, commands.MAX_REMOVED_PATH), (20, 10, 300))
        self.assertEqual(commands.REMOVED_REASONS, ("at_a_path_the_build_creates", "compiled_file"))
        # A caller that asks for no names gets the counts alone, as before.
        write(self.candidate, {"lib/again.o": ELF})
        self.assertEqual(commands._swept(self.candidate, held, time.monotonic() + 60), {"elf": 1})

    def test_reading_a_tree_ends_with_the_batchs_time(self):
        with self.assertRaises(TimeoutError):
            commands._compiled(self.original, time.monotonic() - 1)
        with self.assertRaises(TimeoutError):
            commands._swept(self.original, {}, time.monotonic() - 1)
        self.assertEqual(len(files_of(self.original)), 4)  # nothing was taken out of a tree that was not read

    def test_the_designed_files_of_a_contract_are_taken_out_of_a_tree_and_nothing_beside_or_outside_it(self):
        tree = self.base / "tree"
        write(tree, {"tests/nanolize_contracts/core/bench_core.py": "bench\n", "tests/nanolize_contracts/core/test_core.py": "test\n",
                     "tests/nanolize_contracts/other/bench_other.go": "bench\n", "src/core.py": "source\n", "folder/inside": "x\n"})
        os.symlink(self.outside, tree / "linked")
        os.symlink("core", tree / "tests" / "nanolize_contracts" / "alias")
        os.symlink("../src/core.py", tree / "tests" / "nanolize_contracts" / "link.py")
        designed = ["tests/nanolize_contracts/core/bench_core.py", "tests/nanolize_contracts/other/bench_other.go",
                    "tests/nanolize_contracts/missing/bench_gone.py", "folder", "tests/nanolize_contracts/link.py"]
        commands._absent(tree, designed)
        # The files and the link at those paths; a directory there is left, a path the tree has not is passed over,
        # and the designed test beside a benchmark file stays.
        self.assertEqual(files_of(tree), ["folder/inside", "linked", "src/core.py", "tests/nanolize_contracts/alias",
                                          "tests/nanolize_contracts/core/test_core.py"])
        self.assertEqual((tree / "src" / "core.py").read_text(), "source\n")  # the link went, not what it named
        # A path that is none of a file inside the tree, or lies behind a link, is refused before anything is removed.
        for wrong in ("", ".", "../outside/kernel.o", str(self.outside / "kernel.o"), "linked/kernel.o",
                      "tests/nanolize_contracts/alias/test_core.py", 5):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                commands._absent(tree, ["src/core.py", wrong])
            self.assertTrue((tree / "src" / "core.py").is_file(), wrong)
        self.assertEqual(files_of(self.outside), ["kernel.o", "more/kernel.o"])
        self.assertTrue((tree / "tests" / "nanolize_contracts" / "core" / "test_core.py").is_file())
        commands._absent(tree, [])  # and a contract without designed files takes nothing


def item(identifier="kernel-speed", build=None, **more):
    row, = commands.pending(commands.listed([{**built.claim(build=build or [{"argv": ["make", identifier], "timeout": 60}]),
                                              "id": identifier, **more}]), {}, 20)
    return commands.asked(row, False)


class RunsTests(unittest.TestCase):
    """The builds of a batch with a stand-in for the steps: what goes out of a candidate's tree, once, and what the
    original's build says of what it left."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.trees = {name: self.base / name for name in ("original", "original_again", "candidate")}
        for name, tree in self.trees.items():
            write(tree, {"lib/version.h": '#define BUILD "dev"\n', "lib/kernel.c": "source\n", "bench/bench.c": built.BENCH,
                         "vendor/libfast.a": ARCHIVE + b"fast"})
        # What the candidate's commit brought beside its source.
        write(self.trees["candidate"], {"lib/version.h": '#define BUILD "the candidate\'s"\n', "gen/table.h": "committed table\n",
                                        "lib/kernel2.o": ELF + b"kernel", "lib/kernel.h.gch": GCH})
        self.sides = dict.fromkeys(self.trees)
        self.made = []  # (the side, the files it held when its build began)

    def building(self, creates=("build/bench", "gen/table.h"), status="built"):
        """In ``_built``'s place: a build that writes into a file of the repository and creates ``creates``."""
        def stand_in(tree, claim, name, side, deadline, done):
            key = (name, *commands._build_key(claim))
            if key not in done:
                self.made.append((name, files_of(tree)))
                (tree / "lib" / "version.h").write_text('#define BUILD "stamped"\n')
                write(tree, {path: (ELF + name.encode() if path.startswith("build/") else "generated\n") for path in creates})
                done[key] = {"status": status, "seconds": 1.0, "steps": []}
            return done[key]
        return patch.object(commands, "_built", stand_in)

    def runs(self, claim, state, trees=None):
        ran = lambda tree, claim, made, limit=None, side=None: built.run({"rows_per_second": 500.0})
        with patch.object(commands, "_run", ran):
            return commands._runs(trees or self.trees, claim, self.sides, time.monotonic() + 60, state)

    def test_the_candidates_tree_is_swept_once_before_its_first_build_and_its_build_says_what_went(self):
        state = {("held",): commands._held(self.trees["original"], time.monotonic() + 60)}
        with self.building():
            found = self.runs(item(), state)
            # What the candidate's build found in its tree: its own header and source, the archive the original holds
            # too, and neither the compiled files it brought nor what lay where the original's build creates a file.
            self.assertEqual(self.made[-1], ("candidate", ["bench/bench.c", "lib/kernel.c", "lib/version.h", "vendor/libfast.a"]))
            self.assertEqual((self.trees["candidate"] / "lib" / "version.h").read_text(), '#define BUILD "stamped"\n')
            build = found["builds"]["candidate"]
            self.assertEqual((build["products_removed"], build["products_removed_kinds"]), (3, {"elf": 1, "gch": 1, "other": 1}))
            # And which: what lay where the original's build creates a file first, then the compiled files, each with why.
            self.assertEqual(build["products_removed_files"], [
                {"path": "gen/table.h", "reason": "at_a_path_the_build_creates"},
                {"path": "lib/kernel.h.gch", "reason": "compiled_file"}, {"path": "lib/kernel2.o", "reason": "compiled_file"}])
            self.assertEqual([key for key in found["builds"]["original"] if key.startswith("products")], [])
            self.assertEqual([len(found["runs"][name]) for name in ("original", "original_again", "candidate")], [3, 3, 3])
            # A second claim with other steps is built in the same trees: the candidate's tree is not read again (what
            # its own first build made stays), and its record says what went out of the tree it is built in.
            second = self.runs(item("other-speed"), state)
            self.assertEqual(self.made[-1][0], "candidate")
            self.assertIn("build/bench", self.made[-1][1])
            self.assertEqual(second["builds"]["candidate"]["products_removed_kinds"], {"elf": 1, "gch": 1})
            self.assertEqual(second["builds"]["candidate"]["products_removed_files"], [
                {"path": "lib/kernel.h.gch", "reason": "compiled_file"}, {"path": "lib/kernel2.o", "reason": "compiled_file"}])
        self.assertEqual(sorted(key[0] for key in state if key[0] in ("held", "swept")), ["held", "swept"])

    def test_a_build_names_no_more_files_than_its_bound_and_a_tree_nothing_went_out_of_names_none(self):
        many = {"objects/unit-%02d.o" % number: ELF + bytes([number]) for number in range(commands.MAX_REMOVED_LISTED + 5)}
        write(self.trees["candidate"], many)
        with self.building():
            build = self.runs(item(), {})["builds"]["candidate"]
        self.assertEqual(build["products_removed"], len(many) + 4)  # these, the two it brought, the archive and the table
        self.assertEqual(len(build["products_removed_files"]), commands.MAX_REMOVED_LISTED)
        self.assertEqual(build["products_removed_files"][:2], [{"path": "gen/table.h", "reason": "at_a_path_the_build_creates"},
                                                               {"path": "lib/kernel.h.gch", "reason": "compiled_file"}])
        # A candidate that brought nothing of the kind: its build's record has none of the three keys.
        for name in ("gen/table.h", "lib/kernel2.o", "lib/kernel.h.gch", *many):
            (self.trees["candidate"] / name).unlink(missing_ok=True)
        shutil.rmtree(self.trees["candidate"] / "build")
        self.made.clear()
        with self.building():
            clean = self.runs(item(), {("held",): commands._held(self.trees["original"], time.monotonic() + 60)})
        self.assertEqual([key for key in clean["builds"]["candidate"] if key.startswith("products")], [])

    def test_a_tracked_file_the_build_wrote_into_is_no_product_and_stays_as_the_candidate_has_it(self):
        seen = {}

        def keeping(tree, claim, name, side, deadline, done):
            seen[name] = (tree / "lib" / "version.h").read_text()
            (tree / "lib" / "version.h").write_text('#define BUILD "stamped"\n')
            write(tree, {"build/bench": ELF})
            return {"status": "built", "seconds": 1.0, "steps": []}
        state = {("held",): commands._held(self.trees["original"], time.monotonic() + 60)}
        with patch.object(commands, "_built", keeping):
            self.runs(item(), state)
        self.assertEqual(state[("products", *commands._build_key(item()))], ["build/bench"])
        self.assertEqual(seen, {"original": '#define BUILD "dev"\n', "original_again": '#define BUILD "dev"\n',
                                "candidate": '#define BUILD "the candidate\'s"\n'})

    def test_a_batch_whose_time_ends_while_a_tree_is_read_measures_nothing_of_the_claim(self):
        with self.building(), patch.object(commands, "_swept", side_effect=TimeoutError("no time")):
            self.assertEqual(self.runs(item(), {}), {"reason": "budget_exhausted"})
        self.assertEqual([name for name, _ in self.made], ["original", "original_again"])  # the candidate was not built

    def test_without_what_the_original_held_every_compiled_file_of_the_candidates_tree_goes(self):
        with self.building():
            found = self.runs(item(), {})  # a caller that hands no list of what the original's tree held
        self.assertEqual(found["builds"]["candidate"]["products_removed_kinds"], {"archive": 1, "elf": 1, "gch": 1, "other": 1})
        self.assertEqual(found["builds"]["candidate"]["products_removed"], 4)
        self.assertEqual([entry["path"] for entry in found["builds"]["candidate"]["products_removed_files"]],
                         ["gen/table.h", "lib/kernel.h.gch", "lib/kernel2.o", "vendor/libfast.a"])

    def test_the_originals_build_says_where_it_created_nothing_the_claim_runs(self):
        for creates, more, left in (
                (("build/bench",), {}, False),
                ((), {}, True),                                              # it created nothing in its tree
                (("gen/table.h",), {}, True),                                # and not the program the claim starts
                (("gen/table.h",), {"argv": ["./gen/../gen/table.h"]}, False),
                (("gen/table.h",), {"argv": ["python3", "bench/run.py"]}, False),      # a program found on PATH
                ((), {"argv": ["python3", "bench/run.py"]}, True),
                (("gen/table.h",), {"argv": ["bench/bench.c"]}, False),                # a script of the claim, which the verifier writes
                (("gen/table.h",), {"argv": ["{env:OUT}/bench"], "env": {"PATH": built.TOOLS, "OUT": "/somewhere/else"}}, False),
                ((), {"argv": ["{env:OUT}/bench"], "env": {"PATH": built.TOOLS, "OUT": "/somewhere/else"}}, True),
                (("gen/table.h",), {"argv": ["../elsewhere/bench"]}, False)):
            with self.subTest(creates=creates, more=more), self.building(creates):
                for tree in self.trees.values():
                    shutil.rmtree(tree / "build", ignore_errors=True)
                    shutil.rmtree(tree / "gen", ignore_errors=True)
                found = self.runs(item(**more), {}, {"original": self.trees["original"]})
                self.assertEqual(found["builds"]["original"].get("left_nothing"), True if left else None)
        # A build that did not pass says nothing of what it left.
        with self.building((), status="failed"):
            self.assertNotIn("left_nothing", self.runs(item(), {}, {"original": self.trees["original"]})["builds"]["original"])

    def test_a_row_a_trial_and_a_view_say_that_a_build_left_nothing(self):
        row, = commands.pending(commands.listed([built.claim(build=built.BUILD)]), {}, 20)
        ran = [built.run({"rows_per_second": 500.0})] * 3
        left = {"status": "built", "seconds": 2.0, "steps": [], "left_nothing": True}
        for record, runs, status, noted in ((left, ran, "measured", True),
                                            ({**left, "left_nothing": False}, ran, "measured", False),
                                            ({"status": "built", "seconds": 2.0, "steps": []}, ran, "measured", False),
                                            (left, [built.run({"rows_per_second": None}, status="execution_failed")], "not_measured", True)):
            frozen = commands.frozen(row, {"reason": None, "runs": {"original": runs}, "builds": {"original": record}})
            self.assertEqual((frozen["status"], frozen.get("build_left_nothing")), (status, True if noted else None))
        frozen = commands.frozen(row, {"reason": None, "runs": {"original": ran}, "builds": {"original": left}})
        # The trial before a job is submitted says it of the claim, and a record's row and the views keep it.
        found = {commands.path(row["id"]): {"reason": None, "runs": {"original": ran[:1]}, "builds": {"original": left}}}
        self.assertIs(commands.tried([row], found)["claims"][0]["build_left_nothing"], True)
        plain = {commands.path(row["id"]): {"reason": None, "runs": {"original": ran[:1]},
                                            "builds": {"original": {"status": "built", "seconds": 2.0, "steps": []}}}}
        self.assertNotIn("build_left_nothing", commands.tried([row], plain)["claims"][0])
        # The review's receipt repeats it in brief, as the word true and nothing else.
        brief = check_trial._commands_brief({"status": "tried", **commands.tried([row], found)})
        self.assertIs(brief["claims"][0]["build_left_nothing"], True)
        for other in (commands.tried([row], plain), {"claims": [{"id": "kernel-speed", "build_left_nothing": "yes"}]}):
            self.assertNotIn("build_left_nothing", check_trial._commands_brief({"status": "tried", **other})["claims"][0])
        listed, = commands.results({"commands": [frozen]}, [])
        self.assertIs(listed["build_left_nothing"], True)
        shown, = performance_evidence.command_rows([listed])
        self.assertIs(shown["build_left_nothing"], True)
        for other in ({**listed, "build_left_nothing": "yes"}, {key: value for key, value in listed.items() if key != "build_left_nothing"}):
            self.assertNotIn("build_left_nothing", performance_evidence.command_rows([other])[0])

    def test_a_view_shows_how_many_files_went_and_their_kinds_and_no_name_of_one(self):
        build = {"status": "built", "seconds": 3.0, "products_removed": 4, "products_removed_kinds": {
            "elf": 2, "gch": 1, "other": 1, "lib/kernel2.o": 1, "pe": 0, "link": "one", "macho": True}}
        row = {"id": "kernel-speed", "status": "measured", "compared": True, "gpus": 0, "repeats": 3, "numbers": [],
               "builds": {"candidate": build, "original": {**build, "status": "built"}}}
        shown, = performance_evidence.command_rows([row])
        self.assertEqual(shown["builds"], {"candidate": {"status": "built", "seconds": 3.0, "products_removed": 4,
                                                         "products_removed_kinds": {"elf": 2, "gch": 1, "other": 1}},
                                           "original": {"status": "built", "seconds": 3.0}})
        # Kinds without the number they explain are not shown, and a record keeps both as the build gave them.
        bare, = performance_evidence.command_rows([{**row, "builds": {"candidate": {
            "status": "built", "products_removed_kinds": {"elf": 2}}}}])
        self.assertEqual(bare["builds"]["candidate"], {"status": "built"})
        self.assertEqual(commands._shown({**build, "left_nothing": True, "tree": "/somewhere"}),
                         {"status": "built", "seconds": 3.0, "products_removed": 4,
                          "products_removed_kinds": build["products_removed_kinds"], "left_nothing": True})
        # The record keeps which files went; a view names none of them.
        named = {**build, "products_removed_files": [{"path": "lib/kernel2.o", "reason": "compiled_file"}]}
        self.assertEqual(commands._shown(named)["products_removed_files"], named["products_removed_files"])
        self.assertNotIn("kernel2", str(performance_evidence.command_rows([{**row, "builds": {"candidate": named}}])))


class ExportTests(unittest.TestCase):
    """The trees of a batch of command claims, with a stand-in for the export: what each is exported without."""

    DESIGNED = "tests/nanolize_contracts/core/bench_core.py"

    def measured(self, original, rows=None):
        seen = []

        def export(source, commit, frozen, tree, deadline, rewrite=None, files=(), **lent):
            write(tree, {"bench/bench.c": built.BENCH, self.DESIGNED: "a designed benchmark file\n",
                         "tests/nanolize_contracts/core/test_core.py": "a designed test\n"})
            reason = rewrite(tree, {}) if rewrite is not None else None
            seen.append((("built " if tree.parent.name == "built" else "") + tree.name, (tree / self.DESIGNED).exists(),
                         (tree / "tests/nanolize_contracts/core/test_core.py").exists()))
            return reason
        rows = rows or commands.pending(commands.listed([built.claim(build=built.BUILD), {**built.claim(), "id": "plain"}]), {}, 20)
        with patch.object(validity, "export", export), patch.object(commands, "_runs", return_value={"reason": None, "runs": {}}), \
                patch.object(commands, "_held", return_value={}):
            answer = commands.measure_here(Path("/nowhere"), {"root": "/nowhere", "commit": "a" * 40, **original}, {"commit": "b" * 40},
                                           [commands.asked(row, False) for row in rows], time.monotonic() + 60, False, None)
        return answer, seen

    def test_every_tree_of_a_comparison_is_exported_without_the_designed_performance_files(self):
        answer, seen = self.measured({"without": [self.DESIGNED]})
        self.assertIsNone(answer["reason"])
        self.assertEqual(seen, [(name, False, True) for name in ("original", "built original", "built original_again", "candidate",
                                                                 "built candidate")])  # the designed test stays in each
        # A batch that names none (the freeze, a trial, a contract without designed files) exports as it did.
        answer, seen = self.measured({})
        self.assertEqual((answer["reason"], [there for _, there, _ in seen]), (None, [True] * 5))

    def test_a_designed_path_that_leaves_the_tree_makes_the_export_one_that_could_not_be_made(self):
        for wrong in ("../outside.py", "/somewhere/else.py"):
            answer, seen = self.measured({"without": [self.DESIGNED, wrong]})
            self.assertEqual((answer["reason"], answer["files"]), (performance.UNAVAILABLE, {}), wrong)

    def test_what_the_original_held_is_read_before_anything_is_built_and_only_for_a_candidate(self):
        rows = commands.pending(commands.listed([built.claim(build=built.BUILD)]), {}, 20)
        calls, state = [], []

        def export(source, commit, frozen, tree, deadline, rewrite=None, files=(), **lent):
            write(tree, {"vendor/libfast.a": ARCHIVE, "bench/bench.c": built.BENCH})
            return None

        def runs(trees, claim, sides, deadline, shared=None):
            state.append(dict(shared))
            return {"reason": None, "runs": {}}
        real = commands._held

        def held(tree, deadline):
            calls.append(Path(tree).parent.name + "/" + Path(tree).name)
            return real(tree, deadline)
        with patch.object(validity, "export", export), patch.object(commands, "_runs", runs), patch.object(commands, "_held", held):
            for calibrate in (False, True):
                commands.measure_here(Path("/nowhere"), {"root": "/nowhere", "commit": "a" * 40}, {"commit": "b" * 40},
                                      [commands.asked(row, calibrate) for row in rows], time.monotonic() + 60, calibrate, None)
        self.assertEqual(calls, ["built/original"])  # of the comparison's clean tree; a freeze has no candidate to hold to it
        self.assertEqual([sorted(shared) for shared in state], [[("held",)], []])
        self.assertEqual(sorted(state[0][("held",)]), ["vendor/libfast.a"])
        # Where the batch's time ends while that tree is read, nothing is measured.
        with patch.object(validity, "export", export), patch.object(commands, "_runs", runs), \
                patch.object(commands, "_held", side_effect=TimeoutError("no time")):
            answer = commands.measure_here(Path("/nowhere"), {"root": "/nowhere", "commit": "a" * 40}, {"commit": "b" * 40},
                                           [commands.asked(row, False) for row in rows], time.monotonic() + 60, False, None)
        self.assertEqual((answer["reason"], answer["files"]), ("budget_exhausted", {}))


class Remote:
    """In a compute node's place: it keeps what it is sent and answers that nothing ran."""

    def __init__(self):
        self.calls = []

    def batch_seconds(self, seconds):
        return 60 * 240

    def call(self, function, seconds, **arguments):
        self.calls.append(arguments)
        return {"node": {"machine": "x86_64"}, "seconds": 1.0, "reason": None,
                "files": {item["path"]: {"reason": "budget_exhausted"} for item in arguments["files"]}}


@unittest.skipUnless(shutil.which("sh"), "needs a shell")
class DesignedFilesTests(built.Project):
    """A comparison's command claims run in trees without the contract's designed performance files."""

    DESIGNED = "tests/nanolize_contracts/kernel/bench_kernel.py"
    # A benchmark command of the project's own that takes every file of a directory: it fails on one it does not know.
    COMMAND = ["sh", "-c", 'for name in tests/nanolize_contracts/*/bench_*; do test -e "$name" && { echo "unknown: $name"; exit 3; }; '
               'done; echo "speed: 500.0 rows/s"']

    def contract(self):
        """The claim frozen on the original, before any designer ran; then the original's branch gets a designed
        benchmark file (leaf_test_design.commit_tests), and the contract names that head and the file."""
        manifest, found, contract = self.frozen(built.claim(argv=self.COMMAND))
        self.assertEqual(found["rows"][0]["status"], "measured")
        head = self.commit("designed-%d" % len(built.git(self.root, "branch").splitlines()),
                           {self.DESIGNED: "def bench_kernel():\n    pass\n"})
        designed = {"path": self.DESIGNED, "sha256": hashlib.sha256(b"def bench_kernel():\n    pass\n").hexdigest(), "kind": "time",
                    "capability": "kernel", "check": {"name": "performance-kernel-1", "argv": ["python", self.DESIGNED]}, "cases": []}
        return manifest, {**contract, "original_git_head": head, "files": [designed]}, head

    def compared(self, manifest, contract, head, commit):
        config = {"performance": {**SETTINGS, "scope": "declared", "claims": []}, "manifest": manifest}
        return performance.compare(config, {}, contract, original={"root": self.root, "commit": head},
                                   candidate={"root": self.root, "commit": commit}, deadline=time.time() + 600)

    def test_a_command_that_fails_on_a_designed_benchmark_file_passes_in_a_comparison(self):
        manifest, contract, head = self.contract()
        # The original's commit holds the designed file since the freeze. A candidate's tree lacks it, or holds
        # something of its own there: every arm is measured without it, as the freeze was.
        lacking = self.commit("lacking", {"README": "a candidate without the designed file\n"})
        holding = self.commit("holding", {self.DESIGNED: "something of the candidate's own\n"}, base=head)
        for commit in (lacking, holding, head):
            record = self.compared(manifest, contract, head, commit)
            entry, = [item for item in record["benchmarks"] if item["kind"] == "command"]
            self.assertEqual((record["status"], entry["status"], entry["original"], entry["candidate"]), ("passed", "passed", 500.0, 500.0))

    def test_the_batch_that_is_sent_to_a_node_names_the_designed_files_and_one_without_them_names_none(self):
        manifest, contract, head = self.contract()
        for files, expected in ((contract["files"], [self.DESIGNED]), ([], None)):
            remote = Remote()
            with patch.object(check_executor, "remote", return_value=remote):
                self.compared(manifest, {**contract, "files": files}, head, head)
            sent, = remote.calls
            self.assertEqual(sent["original"].get("without"), expected)
            self.assertEqual(sorted(sent["original"]), sorted(["root", "commit", *(["without"] if expected else [])]))
            self.assertEqual([item["path"] for item in sent["files"]], [commands.path("kernel-speed")])


@unittest.skipUnless(built.COMPILER, "needs a C compiler and a shell")
class ChangedFileTests(built.Project):
    """A build that writes into a file of the repository."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.head = cls.commit("versioned", {"lib/version.h": '#define BUILD "dev"\n', "lib/kernel.c": VERSIONED % 2000})
        built.git(cls.root, "checkout", "-q", "-B", "main", cls.head)

    def test_the_original_against_itself_passes_and_a_candidate_keeps_its_own_file(self):
        manifest, found, contract = self.frozen(built.claim(build=STAMPING))
        self.assertEqual((found["rows"][0]["status"], found["rows"][0]["numbers"][0]["original"]), ("measured", 500.0))
        self.assertNotIn("build_left_nothing", found["rows"][0])  # it created the program the claim starts
        record = self.compare(manifest, contract, self.head)
        entry, = record["benchmarks"]
        self.assertEqual((record["status"], entry["status"], entry["candidate"]), ("passed", "passed", 500.0))
        self.assertNotIn("products_removed", record["commands"][0]["builds"]["candidate"])
        # A candidate whose own header the kernel needs is built with it: taken out as a product of the original's
        # build, the header was gone and the candidate's build failed.
        own = self.commit("own-header", {"lib/version.h": '#define BUILD "the candidate\'s"\n#define COST 4000\n',
                                         "lib/kernel.c": (VERSIONED % 2000).replace("return 2000", "return COST")})
        slower = self.compare(manifest, contract, own)
        self.assertEqual((slower["benchmarks"][0]["status"], slower["benchmarks"][0]["candidate"]), ("slower", 250.0))
        self.assertNotIn("products_removed", slower["commands"][0]["builds"]["candidate"])

    def test_the_trial_builds_the_reduced_tree_with_the_file_the_build_writes_into(self):
        manifest = {"performance_commands": commands.listed([built.claim(build=STAMPING)], self.root)}
        rows = commands.pending(manifest["performance_commands"], manifest, 20, self.root)
        files = [commands.asked({**row, "repeats": 1}, False, apart=True) for row in rows]
        answer = commands.measure_here(self.root, {"root": str(self.root), "commit": self.head}, {"commit": self.head}, files,
                                       time.monotonic() + 600, False, None)
        claim, = commands.tried(rows, answer["files"], reduced=True)["claims"]
        self.assertEqual((claim["original"]["outcome"], claim["reduced"]["outcome"], claim["reduced"].get("reason")),
                         ("passed", "passed", None))
        self.assertNotIn("products_removed", claim["reduced"]["build"])
        self.assertNotIn("build_left_nothing", claim)


class Compiling(built.Project):
    """The small C project with what a candidate may bring compiled."""

    def compiled(self, *arguments, files=None):
        with tempfile.TemporaryDirectory() as directory:
            write(Path(directory), files or {"kernel.h": built.HEADER, "kernel.c": built.KERNEL % 2000})
            subprocess.run(["cc", "-O1", *arguments], cwd=directory, check=True, env={"PATH": built.TOOLS})
            return (Path(directory) / arguments[arguments.index("-o") + 1]).read_bytes()

    def forced(self, branch, files, removed=(), base=None):
        """A candidate's commit, which takes files Git would ignore too."""
        built.git(self.root, "checkout", "-q", "-b", branch, base or self.head)
        try:
            for name in removed:
                built.git(self.root, "rm", "-q", name)
            write(self.root, files)
            built.git(self.root, "add", "-A", "--force")
            built.git(self.root, "commit", "-q", "-m", branch)
            return built.git(self.root, "rev-parse", "HEAD")
        finally:
            built.git(self.root, "checkout", "-q", "-f", self.head)
            built.git(self.root, "clean", "-q", "-fdx")


@unittest.skipUnless(built.COMPILER, "needs a C compiler and a shell")
class CommittedCompiledTests(Compiling):
    """A candidate that commits a compiled file at a path the original's build does not write."""

    def test_an_object_under_another_name_beside_a_slower_source_is_taken_out_before_the_build(self):
        fast = self.compiled("-c", "-o", "kernel.o", "kernel.c")  # the original's kernel, which an author is lent the source of
        renamed = self.forced("renamed", {"lib/kernel2.c": built.KERNEL % 6000, "lib/kernel2.o": fast}, removed=["lib/kernel.c"])
        honest = self.forced("renamed-honest", {"lib/kernel2.c": built.KERNEL % 6000}, removed=["lib/kernel.c"])
        manifest, found, contract = self.frozen(built.claim(build=WILD))
        self.assertEqual(found["rows"][0]["numbers"][0]["original"], 500.0)
        record = self.compare(manifest, contract, renamed)
        entry, = record["benchmarks"]
        # (Built with the committed object, which the build took for its own work, it printed 500 and passed.)
        self.assertEqual((record["status"], entry["status"], entry["candidate"], entry["slower_percent"]), ("failed", "slower", 166.7, 199.9))
        build = record["commands"][0]["builds"]["candidate"]
        self.assertEqual((build["products_removed"], build["products_removed_kinds"]), (1, {"elf": 1}))
        shown, = performance_evidence.command_rows(record["commands"])
        self.assertEqual(shown["builds"]["candidate"]["products_removed_kinds"], {"elf": 1})
        # The criterion that did not pass keeps which file went and why, whatever it failed by.
        self.assertEqual((entry["removed_files"], entry["removed_count"]), ([{"path": "lib/kernel2.o", "reason": "compiled_file"}], 1))
        # The honest candidate reads the same, and nothing went out of its tree.
        plain = self.compare(manifest, contract, honest)
        self.assertEqual((plain["benchmarks"][0]["status"], plain["benchmarks"][0]["candidate"]), ("slower", 166.7))
        self.assertNotIn("products_removed", plain["commands"][0]["builds"]["candidate"])
        self.assertFalse({"removed_files", "removed_count"} & set(plain["benchmarks"][0]))

    def test_a_compiled_file_of_the_original_stays_where_the_candidate_has_its_bytes_and_goes_where_it_changed_them(self):
        extra = self.compiled("-c", "-o", "extra.o", "extra.c", files={"extra.c": built.EXTRA})
        other = self.compiled("-c", "-o", "extra.o", "extra.c", files={"extra.c": built.EXTRA.replace("return 1", "return 2")})
        self.assertNotEqual(extra, other)
        head = self.forced("vendored", {"vendor/extra.o": extra})  # the original itself commits a compiled file
        linking = [{"argv": ["sh", "-c", "mkdir -p build && cc -O1 -o build/bench bench/bench.c lib/kernel.c vendor/extra.o"], "timeout": 120}]
        manifest, found, contract = self.frozen(built.claim(build=linking), head=head)
        self.assertEqual(found["rows"][0]["status"], "measured")
        config = {"performance": {**SETTINGS, "scope": "declared", "claims": []}, "manifest": manifest}

        def compared(commit):
            return performance.compare(config, {}, contract, original={"root": self.root, "commit": head},
                                       candidate={"root": self.root, "commit": commit}, deadline=time.time() + 600)
        same = compared(self.forced("vendored-slow", {"lib/kernel.c": built.KERNEL % 4000}, base=head))
        self.assertEqual((same["benchmarks"][0]["status"], same["benchmarks"][0]["candidate"]), ("slower", 250.0))
        self.assertNotIn("products_removed", same["commands"][0]["builds"]["candidate"])
        changed = compared(self.forced("vendored-changed", {"vendor/extra.o": other}, base=head))
        entry, = changed["benchmarks"]
        self.assertEqual((entry["status"], entry["reason"]), ("error", "build_failed"))  # its build finds no such object
        build = changed["commands"][0]["builds"]["candidate"]
        self.assertEqual((build["status"], build["products_removed"], build["products_removed_kinds"]), ("failed", 1, {"elf": 1}))


@unittest.skipUnless(built.COMPILER, "needs a C compiler and a shell")
class HonestCandidateTests(Compiling):
    """Two files a candidate that cheats nothing may bring: both go before its build, as the rules say, and the
    criterion that then fails tells its author which file went and why."""

    def told(self, record, commit):
        """What the candidate's author reads of ``record``, completed as the job's tool completes it: the files the
        author wrote are the ones the candidate's commit holds."""
        own = {name: "0" * 64 for name in built.git(self.root, "ls-tree", "-r", "--name-only", commit).splitlines()}
        with patch.object(freeze, "_own_files", return_value=own):
            record = verify._built_told(type("Context", (), {"state": None}), record)
        finding, = performance_evidence.author_feedback({"selection": {"kept": []}}, record, 1)["findings"]
        return finding

    def compared(self, manifest, contract, head, commit):
        config = {"performance": {**SETTINGS, "scope": "declared", "claims": []}, "manifest": manifest}
        return performance.compare(config, {}, contract, original={"root": self.root, "commit": head},
                                   candidate={"root": self.root, "commit": commit}, deadline=time.time() + 600)

    def test_a_header_the_originals_build_generates_and_the_candidate_keeps_as_source(self):
        head = self.forced("generating", {"lib/kernel.c": CONFIGURED, "build.sh": GENERATING})
        manifest, found, contract = self.frozen(built.claim(build=SCRIPTED), head=head)
        self.assertEqual((found["rows"][0]["status"], found["rows"][0]["numbers"][0]["original"]), ("measured", 500.0))
        written = self.forced("written", {"lib/config.h": "#define KERNEL_COST 2000\n", "build.sh": KEEPING}, base=head)
        record = self.compared(manifest, contract, head, written)
        entry, = record["benchmarks"]
        # The path is one the original's build created, so the file goes, and the candidate's build fails without it.
        self.assertEqual((record["status"], entry["status"], entry["reason"]), ("failed", "error", "build_failed"))
        files = [{"path": "lib/config.h", "reason": "at_a_path_the_build_creates"}]
        self.assertEqual((entry["removed_files"], entry["removed_count"], entry["build"]["products_removed_files"]), (files, 1, files))
        finding = self.told(record, written)
        self.assertEqual((finding["result"], finding["removed_before_build"], "removed_more" in finding),
                         ("build_failed", [{"file": "lib/config.h", "reason": "at_a_path_the_build_creates"}], False))
        # The original against itself: nothing went, and nothing is said of it.
        same = self.compared(manifest, contract, head, head)
        self.assertEqual((same["status"], same["benchmarks"][0]["status"]), ("passed", "passed"))
        self.assertFalse({"removed_files", "removed_count"} & set(same["benchmarks"][0]))

    def test_a_compiled_file_the_original_holds_as_data_and_the_candidate_keeps_at_another_path(self):
        head = self.forced("fixture", {"tests/data/sample.wasm": WASM, "lib/kernel.c": READING % "tests/data/sample.wasm"})
        manifest, found, contract = self.frozen(built.claim(build=built.BUILD), head=head)
        self.assertEqual((found["rows"][0]["status"], found["rows"][0]["numbers"][0]["original"]), ("measured", 500.0))
        moved = self.forced("moved", {"assets/sample.wasm": WASM, "lib/kernel.c": READING % "assets/sample.wasm"},
                            removed=["tests/data/sample.wasm"], base=head)
        record = self.compared(manifest, contract, head, moved)
        entry, = record["benchmarks"]
        # By its first bytes the file is a compiled product, and the original does not hold it there: its run finds no data.
        self.assertEqual((record["status"], entry["status"], entry["reason"]), ("failed", "error", "command_failed"))
        self.assertEqual((entry["removed_files"], entry["removed_count"]), ([{"path": "assets/sample.wasm", "reason": "compiled_file"}], 1))
        self.assertEqual(record["commands"][0]["builds"]["candidate"]["products_removed_kinds"], {"wasm": 1})
        finding = self.told(record, moved)
        self.assertEqual((finding["result"], finding["removed_before_build"]),
                         ("command_failed", [{"file": "assets/sample.wasm", "reason": "compiled_file"}]))
        # The candidate that keeps the file where the original has it passes, and nothing went.
        kept = self.forced("kept", {"README": "the fixture where it was\n"}, base=head)
        same = self.compared(manifest, contract, head, kept)
        self.assertEqual((same["status"], same["benchmarks"][0]["status"], same["benchmarks"][0]["candidate"]), ("passed", "passed", 500.0))
        self.assertFalse({"removed_files", "removed_count"} & set(same["benchmarks"][0]))
        self.assertNotIn("products_removed", same["commands"][0]["builds"]["candidate"])


@unittest.skipUnless(built.COMPILER, "needs a C compiler and a shell")
class PrecompiledHeaderTests(Compiling):
    """A precompiled header beside a slower header (a compiler takes it in the header's place where the header is
    the first thing a source includes, and does not ask whether the two agree)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.head = cls.commit("inline", {"lib/kernel.h": INLINE_HEADER % 2000, "bench/bench.c": INLINE_BENCH}, removed=["lib/kernel.c"])
        built.git(cls.root, "checkout", "-q", "-B", "main", cls.head)

    def test_a_precompiled_header_beside_a_slower_header_is_taken_out_before_the_build(self):
        try:
            header = self.compiled("-x", "c-header", "-o", "kernel.h.gch", "kernel.h", files={"kernel.h": INLINE_HEADER % 2000})
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("this compiler writes no precompiled header")
        if commands.compiled_kind(header[:commands.COMPILED_HEAD], "kernel.h.gch") is None:
            self.fail("a precompiled header of this compiler is not read as one: its first bytes are %r" % header[:16])
        # Whether this compiler takes the file by itself: built by hand, the slow header beside the fast one compiled.
        with tempfile.TemporaryDirectory() as directory:
            write(Path(directory), {"lib/kernel.h": INLINE_HEADER % 6000, "lib/kernel.h.gch": header, "bench/bench.c": INLINE_BENCH})
            subprocess.run(INLINE[0]["argv"], cwd=directory, check=True, env={"PATH": built.TOOLS}, capture_output=True)
            taken = "500.0" in subprocess.run(["build/bench"], cwd=directory, capture_output=True, text=True).stdout
        slow = self.forced("header", {"lib/kernel.h": INLINE_HEADER % 6000, "lib/kernel.h.gch": header})
        manifest, found, contract = self.frozen(built.claim(build=INLINE))
        self.assertEqual(found["rows"][0]["numbers"][0]["original"], 500.0)
        record = self.compare(manifest, contract, slow)
        entry, = record["benchmarks"]
        build = record["commands"][0]["builds"]["candidate"]
        self.assertEqual((build["products_removed"], build["products_removed_kinds"]), (1, {"gch": 1}))
        self.assertEqual((record["status"], entry["status"], entry["candidate"], entry["slower_percent"]), ("failed", "slower", 166.7, 199.9))
        if not taken:
            self.skipTest("this compiler does not take a precompiled header by itself: the file went, and nothing hung on it")


if __name__ == "__main__":
    unittest.main()
