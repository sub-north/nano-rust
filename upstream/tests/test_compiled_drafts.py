# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A draft that is a compiled product, in a job that builds a candidate from its source.

What an author hands in is source: the job builds it, verifies what it built and delivers the source. A draft
that is a compiled product by its content (an object, an archive, a program, byte code:
performance_commands.compiled_kind) could stand in the built program for what the source says: an object of
the original's source, linked by the draft's own build file, passed every benchmark of a source three times
slower. So where the job builds a candidate (a selected leaf of a compiled language that has a build shell, or
a command claim with a build), such a draft is a problem of the draft that its author is told
(rewrite.integrate's ``built``; the category ``compiled_file``), unless the original's commit holds the same
bytes at the same path: it reaches no commit, and no tree is swept after the job bound it.

A job that builds nothing takes such a file as the data it is, as it always did, and a job whose drafts hold
no such file is not changed by one byte. Both are held here, beside the rule.

IntegrationTests: rewrite.integrate itself. SaveTests: a controller job without a design step on a toy C
leaf, with a scripted author: which jobs say ``built``, what a refused save tells the author, and the
parity. Nothing is built here, so no compiler is needed."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import execution, job_tools, performance, rewrite, verification
from nanolize.job_tools import freeze, invoke
from nanolize.knowledge_operations import build_agent_knowledge

# Files that are compiled products by their first bytes: an ELF object, an ``ar`` archive, a WebAssembly module.
# Their content is no code: only what they begin with counts, and where they lie.
OBJECT = "\x7fELF\x02\x01\x01" + "\0" * 57 + "compiled from the original's lib/core.c"
ARCHIVE = "!<arch>\n" + "core.o/          0           0     0     644     40        `\n"
MODULE = "\0asm\x01\0\0\0" + "a module"
SOURCE = "unsigned long core_sum(unsigned long count) {\n    return count * 2;\n}\n"
HEADER = "unsigned long core_sum(unsigned long count);\n"
# The original: a C leaf of one source file, and an object the project itself ships built.
ORIGINAL = {"lib/core.c": SOURCE, "lib/core.h": HEADER, "data/shipped.o": OBJECT}
REWRITTEN = SOURCE.replace("count * 2", "count + count")
SHELL = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"], "flags": ["-O2"]}
SAID = "compiled files (objects, libraries, archives, programs, byte code); hand in the source, the job builds it"


def write(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def committed(root, files):
    """A repository at ``root`` with one commit that holds ``files``."""
    root.mkdir(parents=True)
    write(root, files)
    for argv in (["init", "-q", "--initial-branch=main"], ["add", "-A", "-f"],
                 ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
        subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
    return root


def held(root):
    """What a tree holds outside Git's store: path -> bytes."""
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*"))
            if path.is_file() and ".git" not in path.relative_to(root).parts}


class IntegrationTests(unittest.TestCase):
    """rewrite.integrate with ``built``: a draft that is a compiled product is refused, but one of the original's own."""

    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.shared.cleanup)
        # The frozen original's baseline, whose snapshot says what the original's commit holds: of the one original
        # every candidate below is a copy of.
        frozen = committed(Path(cls.shared.name).resolve() / "frozen", ORIGINAL)
        checks = [{"name": "core-own", "argv": [sys.executable, "-B", "-c", "open('lib/core.c')"]}]
        captured = verification.capture_baseline(frozen, checks, output=Path(cls.shared.name) / "baseline.json", allow_execution=True)
        cls.baseline = {"original_baseline_path": captured["baseline_path"]}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.number = 0

    def integrate(self, drafts, frozen=False, **named):
        """One integration of ``drafts`` (beside the rewritten source) into a fresh candidate of the original;
        ``frozen``: with the original's baseline, which says what its commit holds. The candidate's tree
        afterwards and what the integration returned."""
        self.number += 1
        candidate = committed(self.base / ("candidate-%d" % self.number), ORIGINAL)
        workspace = self.base / ("workspace-%d" % self.number)
        write(workspace, {"lib/core.c": REWRITTEN, "lib/core.h": HEADER, **drafts})
        if frozen:
            named["baseline"] = self.baseline
        self.candidate = candidate
        result = rewrite.integrate(workspace, candidate, [], **named)
        return held(candidate), result

    def refused(self, drafts, **named):
        with self.assertRaises(rewrite.GeneratedOutputRejected) as caught:
            self.integrate(drafts, **named)
        # Nothing of a refused output was written: the candidate is the original.
        self.assertEqual(held(self.candidate), {name: text.encode() for name, text in ORIGINAL.items()})
        return caught.exception

    def test_a_draft_that_is_a_compiled_product_is_a_problem_of_the_draft_where_the_job_builds_its_candidate(self):
        for name, content in (("lib/core.o", OBJECT),           # an object beside its source
                              ("lib/libcore.a", ARCHIVE),      # an archive
                              ("lib/core.wasm", MODULE),
                              ("docs/notes.txt", OBJECT)):       # by what it begins with, whatever its name
            error = self.refused({name: content}, built=True)
            self.assertEqual(error.reasons, {"compiled_file": [name]}, name)
            self.assertEqual(str(error), "Generated output was rejected. It contains " + SAID + ": " + name + ".")
        self.assertEqual(rewrite.rejection_words("compiled_file"), SAID)
        # Every such draft is named.
        error = self.refused({"lib/core.o": OBJECT, "lib/libcore.a": ARCHIVE}, built=True)
        self.assertEqual(error.reasons, {"compiled_file": ["lib/core.o", "lib/libcore.a"]})
        # A file that only has an object's name is a file like any other.
        tree, _ = self.integrate({"lib/notes.o": "notes on the objects\n"}, built=True)
        self.assertEqual((tree["lib/notes.o"], tree["lib/core.c"]), (b"notes on the objects\n", REWRITTEN.encode()))

    def test_a_compiled_file_of_the_originals_own_is_taken_with_the_same_bytes_at_the_same_path(self):
        # The project ships an object: a draft that holds it unchanged where the original has it is the project's.
        tree, _ = self.integrate({"data/shipped.o": OBJECT}, frozen=True, built=True)
        self.assertEqual((tree["data/shipped.o"], tree["lib/core.c"]), (OBJECT.encode(), REWRITTEN.encode()))
        # With other bytes at that path, or with the same bytes at another path, it is the draft's own.
        for drafts, named in (({"data/shipped.o": OBJECT + " and more"}, ["data/shipped.o"]),
                              ({"data/copy.o": OBJECT}, ["data/copy.o"]),
                              ({"data/shipped.o": OBJECT, "lib/shipped.o": OBJECT}, ["lib/shipped.o"])):
            self.assertEqual(self.refused(drafts, frozen=True, built=True).reasons, {"compiled_file": named}, drafts)
        # Without the original's baseline nothing says what its commit holds: no such file is the original's.
        self.assertEqual(self.refused({"data/shipped.o": OBJECT}, built=True).reasons, {"compiled_file": ["data/shipped.o"]})

    def test_a_job_that_builds_nothing_takes_such_a_file_as_the_data_it_is(self):
        drafts = {"lib/core.o": OBJECT, "lib/libcore.a": ARCHIVE, "data/shipped.o": OBJECT + " and more"}
        for named in ({}, {"built": False}):
            for frozen in (False, True):
                tree, result = self.integrate(drafts, frozen=frozen, **named)
                self.assertEqual({name: tree[name] for name in drafts}, {name: text.encode() for name, text in drafts.items()}, named)
                self.assertEqual(tree["lib/core.c"], REWRITTEN.encode())

    def test_an_integration_whose_drafts_hold_no_such_file_is_what_it_was_byte_for_byte(self):
        drafts = {"lib/more.c": "int more(void) { return 1; }\n", "data/table.bin": "\x01\x02\x03 no product\n", "README.md": "# Toy\n"}
        for frozen in (False, True):
            plain, result = self.integrate(drafts, frozen=frozen)
            built, again = self.integrate(drafts, frozen=frozen, built=True)
            # The same tree, and the same answer.
            self.assertEqual(plain, built)
            self.assertEqual(json.dumps(result, sort_keys=True, default=str), json.dumps(again, sort_keys=True, default=str))
        # A rejection for any other reason names the categories it named, and reads as it read.
        said = []
        for named in ({}, {"built": True}):
            self.number += 1
            workspace = self.base / ("linked-%d" % self.number)
            write(workspace, {"lib/core.c": REWRITTEN})
            (workspace / "lib" / "alias.c").symlink_to("core.c")
            candidate = committed(self.base / ("target-%d" % self.number), ORIGINAL)
            with self.assertRaises(rewrite.GeneratedOutputRejected) as caught:
                rewrite.integrate(workspace, candidate, [], **named)
            said.append((caught.exception.reasons, str(caught.exception)))
        self.assertEqual(said[0], said[1])
        self.assertEqual(said[0][0], {"symbolic_link": ["lib/alias.c"]})


# The author of a job: it writes the files it is given (a JSON file names them) into its workspace.
AUTHOR = ("import json, sys\nfrom pathlib import Path\nsys.stdin.read()\nroot = Path(sys.argv[1])\n"
          "for name, text in json.loads(Path(sys.argv[2]).read_text()).items():\n"
          "    (root / name).parent.mkdir(parents=True, exist_ok=True)\n    (root / name).write_text(text)\n")
LEAF = {"lib/core.c": SOURCE, "lib/core.h": HEADER}
DRAFTS = {"lib/core.c": REWRITTEN, "lib/core.h": HEADER}


class SaveTests(unittest.TestCase):
    """A controller job's save of a candidate (job_tools.authoring.save): it says ``built`` to the integration only
    where the job builds a candidate from its source. The jobs have no design step and no performance acceptance,
    so nothing is built or measured: the plan alone says whether the job builds."""

    def setUp(self):
        lifted = patch("nanolize.strategies.advice.compared", return_value=True)  # the tools are called here, as an owner calls them
        lifted.start()
        self.addCleanup(lifted.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        job_tools._load()
        (self.base / "author.py").write_text(AUTHOR)
        self.jobs = 0

    def job(self, shells, files=None):
        """A job on the C leaf (``files``: another project's), frozen and ready for its author: its configuration
        and its directory. ``shells``: the manifest's build shells, or None for a manifest that names none."""
        self.jobs += 1
        files = LEAF if files is None else files
        root = committed(self.base / ("repo-%d" % self.jobs), files)
        raw = {"schema_version": 1, "name": "Fixture", "goal": "Drafts of a leaf",
               "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": sorted(files)}],
               "checks": [{"name": "core-own", "capabilities": ["core"],
                           "argv": [sys.executable, "-B", "-c", "open(%r)" % sorted(files)[0]]}],
               **({"build_shells": shells} if shells else {})}
        self.written = self.base / ("drafts-%d.json" % self.jobs)
        owner = execution.ExecutionController(
            root, build_agent_knowledge(root, raw)["manifest"], self.base / ("state-%d" % self.jobs),
            runner_argv=[sys.executable, "-B", str(self.base / "author.py"), "{worktree}", str(self.written)], allow_execution=True,
            strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"], "owner_attends": True},
            max_attempts=4)
        with patch.object(owner, "_launch"):
            job = owner.submit({"schema_version": 3, "manifest_sha256": owner.plan["manifest_sha256"], "retain_percent": 100,
                                "locked": [], "excluded": []}, "drafts")
        directory = self.base / ("state-%d" % self.jobs) / "jobs" / job["job_id"]
        config = json.loads((directory / "config.json").read_text())
        self.assertEqual(freeze.order(config), ("create_workspace", "capture_baseline", "seal_contract"))  # no design step
        for name in freeze.order(config):
            self.assertNotIn(invoke(config, name, None)["outcome"], ("blocked", "failed"), name)
        return config, directory

    def saved(self, config, drafts, role="implement"):
        """The author writes ``drafts`` and the job saves them: the save's answer, and the words the integration
        was called with."""
        self.written.write_text(json.dumps(drafts))
        self.assertEqual(invoke(config, "run_agent", {"role": role})["outcome"], "completed")
        calls, real = [], rewrite.integrate

        def integrate(*given, **named):
            calls.append(sorted(named))
            return real(*given, **named)
        with patch.object(rewrite, "integrate", integrate):
            answer = invoke(config, "save_candidate", {"reason": "What the author wrote"})
        (words,) = calls
        return answer, words

    def test_a_job_that_builds_its_candidate_refuses_a_compiled_draft_and_tells_its_author_why(self):
        # A C leaf and a build shell for its language: the job builds every candidate from its source.
        config, directory = self.job({"cpp": SHELL})
        answer, words = self.saved(config, {**DRAFTS, "lib/core.o": OBJECT})
        self.assertEqual((answer["outcome"], answer["codes"], "built" in words), ("rejected", ["integration_rejected", "compiled_file"], True),
                         answer)
        # No candidate was made, and nothing of the draft reached the job's worktree.
        self.assertNotIn("candidate_id", answer)
        self.assertEqual(held(directory / "worktree")["lib/core.c"], SOURCE.encode())
        self.assertFalse((directory / "worktree" / "lib/core.o").exists())
        # The author's next call is told what was refused and why, and then hands in the source alone.
        (directory / "authoring" / "lib/core.o").unlink()
        answer, words = self.saved(config, DRAFTS, role="repair")
        told = " ".join((directory / "authoring/.nanolize-rewrite/feedback.json").read_text().split())
        self.assertIn(SAID, told)
        self.assertIn("lib/core.o", told)
        self.assertEqual((answer["outcome"], "built" in words), ("done", True), answer)
        self.assertEqual(held(directory / "worktree")["lib/core.c"], REWRITTEN.encode())

    def test_a_job_that_builds_nothing_saves_such_a_draft_as_it_always_did(self):
        drafts = {**DRAFTS, "lib/core.o": OBJECT}
        # The same leaf where the manifest names no build shell for its language (the job builds no designed
        # file of it), and a Python leaf: the integration is not told that the job builds, and the object is a
        # file of the candidate like any other.
        for shells, files, written in ((None, None, drafts),
                                       (None, {"pkg/core.py": "def value():\n    return 1\n"},
                                        {"pkg/core.py": "def value():\n    return 2 - 1\n", "pkg/data.o": OBJECT})):
            config, directory = self.job(shells, files)
            answer, words = self.saved(config, written)
            self.assertEqual((answer["outcome"], words), ("done", ["baseline", "carried", "designed", "submodules"]), answer)
            tree = held(directory / "worktree")
            self.assertEqual({name: tree[name] for name in written}, {name: text.encode() for name, text in written.items()})

    def test_a_command_claim_with_a_build_makes_the_job_one_that_builds(self):
        # The plan has no compiled leaf with a build shell; what the job measures decides. A command claim whose
        # benchmark program is built from the candidate's tree: the job builds. One that only runs a command: not.
        config, directory = self.job(None)
        for rows, built in (([{"id": "kernel-speed", "build": {"steps": [["make", "bench"]]}}], True),
                            ([{"id": "kernel-speed"}], False), ([], False)):
            with patch.object(performance, "commands", return_value=rows):
                answer, words = self.saved(config, {**DRAFTS, "lib/core.o": OBJECT}, role="repair" if (directory / "candidates.json").exists() else "implement")
            self.assertEqual("built" in words, built, rows)
            self.assertEqual(answer["outcome"], "rejected" if built else "done", (rows, answer))
            if built:
                self.assertEqual(answer["codes"], ["integration_rejected", "compiled_file"])

    def test_a_job_whose_drafts_hold_no_compiled_file_is_the_same_with_and_without_a_build(self):
        # Two jobs on the same leaf, one that builds its candidates and one that does not, and the same drafts
        # without a compiled file: the same candidate, file for file and byte for byte, and the same answer.
        trees, answers = [], []
        for shells in ({"cpp": SHELL}, None):
            config, directory = self.job(shells)
            answer, words = self.saved(config, {**DRAFTS, "lib/more.c": "int more(void) { return 1; }\n", "data/table.bin": "\x01\x02 a table\n"})
            trees.append(held(directory / "worktree"))
            answers.append((answer["outcome"], sorted(answer), answer["candidate_id"], answer["unchanged"]))
            self.assertEqual("built" in words, shells is not None)
        self.assertEqual(trees[0], trees[1])
        self.assertEqual(answers[0], answers[1])
        self.assertEqual(sorted(trees[0]), ["data/table.bin", "lib/core.c", "lib/core.h", "lib/more.c"])


if __name__ == "__main__":
    unittest.main()
