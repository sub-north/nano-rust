# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a project declares about its performance (performance_claims): a claim's shape, and
whether the reviewed commit holds what a claim quotes.

A claim comes from a host agent that read the project's documents, so every field is checked by
type and bound, and a claim that does not hold is refused with its id: none is dropped or
corrected in silence. The file a claim quotes is read from Git's objects of the reviewed commit,
never from the working tree, so a link leads nowhere.
"""
import os
import re
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from unittest.mock import patch

from nanolize import leaf_test_design, performance
from nanolize import performance_claims as claims

CLAIM = {"id": "claim-1", "source": {"file": "README.md", "line": 3, "quote": "It trains much faster"},
         "kind": "statement", "measures": "Training throughput of the reference model.",
         "run": "python tools/benchmark.py --task train", "capability": "training", "device": "gpu",
         "claimed_gpus": 8}
NO_FILE = "is no file of the reviewed commit (a claim's path is relative to the reviewed directory)"
MISSING = ("does not hold source.quote: the words are not in the file. Quote the file's own characters; only what marks "
           "an emphasis (stars, backquotes, an underscore at the edge of a word) or a link (its brackets and its target) "
           "may be left out, all of it or none, and runs of whitespace count as one space")
README = ("# Project\n\nSome words first. It [trains much\nfaster](https://example.test/notes/benchmarks.html) than "
          "the others.\n\n* Overhead is **low**: about `60ns` per iteration.\n")


def promisor(test, repository, missing):
    """Make ``repository`` (a Git repository with one commit) one that calls itself a partial clone
    whose promisor remote is served by a program its own configuration names, and that lacks an
    object of HEAD (``missing``: "^{tree}" or "^{commit}"). A Git command that has to read that
    object asks the remote for it, and so starts the program, unless it is told to fetch nothing.
    Returns the file the program writes when it runs."""
    import os
    import subprocess
    marker = repository.parent / (repository.name + ".ran")
    program = repository.parent / (repository.name + "-program.sh")
    program.write_text("#!/bin/sh\necho ran \"$@\" >> " + str(marker) + "\nexit 1\n")
    program.chmod(0o755)
    with open(repository / ".git" / "config", "a") as config:
        # With the file protocol allowed by the repository's own configuration, which beats a
        # protocol.allow=never of the command line: the case an older Git lets through.
        config.write("[extensions]\n\tpartialClone = origin\n[remote \"origin\"]\n\turl = " + str(repository.parent / "nowhere")
                     + "\n\tpromisor = true\n\tpartialclonefilter = tree:0\n\tuploadpack = " + str(program)
                     + "\n[protocol \"file\"]\n\tallow = always\n")

    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=repository, stderr=subprocess.PIPE, text=True).strip()

    git("config", "core.repositoryformatversion", "1")
    name = git("rev-parse", "HEAD" + missing)
    os.remove(repository / ".git" / "objects" / name[:2] / name[2:])
    # The fixture is one in which Git by itself does start the program: else the test would show nothing.
    asked = subprocess.run(["git", "ls-tree", "HEAD"], cwd=repository, capture_output=True)
    test.assertTrue(asked.returncode and marker.exists(), "this Git does not fetch a missing object from a promisor remote")
    marker.unlink()
    return marker


def gits():
    """The Git programs to try: the one on the path and, where this machine has another version of it
    as the system's own, that one too (an older Git knows fewer of the switches that stop a fetch).
    Each as (version, the PATH under which ``git`` is that program)."""
    import shutil
    found = {}
    for program in (shutil.which("git"), "/usr/bin/git"):
        if program and os.path.isfile(program):
            version = subprocess.run([program, "--version"], capture_output=True, text=True).stdout.strip()
            found.setdefault(version, os.path.dirname(os.path.realpath(program)) + os.pathsep + os.environ["PATH"])
    return sorted(found.items())


def changed(**fields):
    """CLAIM with ``fields`` replaced; a field given as ... is left out."""
    return {key: value for key, value in {**CLAIM, **fields}.items() if value is not ...}


def source(**fields):
    return {**CLAIM["source"], **fields}


class ShapeTests(unittest.TestCase):
    def refused(self, value, words):
        with self.assertRaises(ValueError) as caught:
            claims.listed(value)
        self.assertEqual(str(caught.exception), words)

    def test_a_complete_claim_is_kept_field_by_field_in_the_order_of_its_fields(self):
        (kept,) = claims.listed([CLAIM])
        self.assertEqual(kept, CLAIM)
        self.assertEqual(list(kept), ["id", "source", "kind", "measures", "run", "capability", "device", "claimed_gpus"])
        self.assertEqual(list(kept["source"]), ["file", "line", "quote"])
        self.assertIsNot(kept, CLAIM)
        self.assertIsNot(kept["source"], CLAIM["source"])

    def test_an_optional_field_that_is_left_out_or_null_is_not_kept(self):
        for value in (..., None):
            with self.subTest(value=value):
                (kept,) = claims.listed([changed(run=value, claimed_gpus=value)])
                self.assertEqual(kept, {key: item for key, item in CLAIM.items() if key not in ("run", "claimed_gpus")})
        for value in ("", " \n\t"):  # how the project runs it, said in no word
            with self.subTest(run=value):
                self.assertNotIn("run", claims.listed([changed(run=value)])[0])

    def test_the_texts_are_kept_on_one_line(self):
        (kept,) = claims.listed([changed(source=source(quote="  It trains\n\tmuch   faster \n"),
                                         measures="Training\nthroughput.", run=" python  tools/benchmark.py\n")])
        self.assertEqual((kept["source"]["quote"], kept["measures"], kept["run"]),
                         ("It trains much faster", "Training throughput.", "python tools/benchmark.py"))

    def test_an_empty_list_is_a_list_of_claims(self):
        self.assertEqual(claims.listed([]), [])
        self.assertEqual(claims.listed(()), [])

    def test_what_is_no_list_or_is_too_long_is_refused(self):
        many = [changed(id="c" + str(number)) for number in range(claims.MAX_CLAIMS + 1)]
        self.assertEqual(len(claims.listed(many[:-1])), claims.MAX_CLAIMS)
        for value in (None, {}, "claims", CLAIM, 3, many):
            with self.subTest(value=type(value)):
                self.refused(value, "performance claims must be a list of at most 200 claims")

    def test_a_claim_without_a_valid_id_is_named_by_its_place(self):
        for value in ("", "Claim", "-a", "a_b", "a b", "a" * 41, 7, None, ["a"], "claim-1\n"):
            with self.subTest(id=value):
                self.refused([CLAIM | {"id": "first"}, changed(id=value)],
                             "performance claim #2: id must be 1 to 40 of the characters a-z, 0-9 and -, and not "
                             "start with -")
        for value in ("a", "0", "a-", "claim-1", "a" * 40, "7-up"):
            with self.subTest(id=value):
                self.assertEqual(claims.listed([changed(id=value)])[0]["id"], value)
        self.refused(["claim"], "performance claim #1: a claim is an object {id, source, kind, measures, run, "
                                "capability, device, claimed_gpus, command}")
        self.refused([changed(id=...)], "performance claim #1: it has no id")

    def test_an_id_is_used_once(self):
        self.refused([CLAIM, changed(id="other"), CLAIM],
                     "performance claim claim-1: the id is used twice in the list")

    def test_an_unknown_field_is_refused_by_name(self):
        self.refused([CLAIM | {"gpus": 1}], "performance claim claim-1: unknown field gpus (a claim is {id, source, "
                                            "kind, measures, run, capability, device, claimed_gpus, command})")
        self.refused([CLAIM | {"status": "measured", "outcome": "passed"}],
                     "performance claim claim-1: unknown fields outcome, status (a claim is {id, source, kind, "
                     "measures, run, capability, device, claimed_gpus, command})")

    def test_a_required_field_that_is_missing_is_named(self):
        for name in ("source", "kind", "measures", "capability", "device"):
            with self.subTest(name=name):
                self.refused([changed(**{name: ...})], "performance claim claim-1: it has no " + name)
        self.refused([changed(kind=..., device=...)], "performance claim claim-1: it has no kind, device")

    def test_a_source_is_a_file_a_line_and_a_quote(self):
        for value in (None, "README.md:3", ["README.md", 3, "words"], {"file": "README.md", "line": 3},
                      source(url="https://example.test")):
            with self.subTest(source=value):
                self.refused([changed(source=value)], "performance claim claim-1: source is {file, line, quote}")

    def test_a_sources_file_is_written_as_a_path_inside_the_repository(self):
        for value in ("/etc/passwd", "../README.md", "docs/../../README.md", "docs//README.md", "./README.md", "docs/.",
                      "~/README.md", "docs\\README.md", "", "README.md\n", "a\x00b", "x" * 1001, 3, None, ["README.md"],
                      "docs/\ud800.md", "docs/"):
            with self.subTest(file=value):
                self.refused([changed(source=source(file=value))],
                             "performance claim claim-1: source.file must be the path of a file inside the "
                             "repository, relative to its root")
        for value in ("README.md", "docs/notes/benchmarks.md", "a b/c.rst", "..hidden", "docs/...", "x" * 1000):
            with self.subTest(file=value):
                self.assertEqual(claims.listed([changed(source=source(file=value))])[0]["source"]["file"], value)

    def test_a_sources_line_is_a_whole_number_from_one(self):
        for value in (0, -1, 10_000_001, 1.0, "3", True, None):
            with self.subTest(line=value):
                self.refused([changed(source=source(line=value))],
                             "performance claim claim-1: source.line must be an integer from 1 to 10000000")
        for value in (1, 10_000_000):
            self.assertEqual(claims.listed([changed(source=source(line=value))])[0]["source"]["line"], value)

    def test_the_bounds_of_the_texts(self):
        for name, most, words in (("quote", 500, "source.quote must be 1 to 500 characters of the file"),
                                  ("measures", 300, "measures must be one sentence of 1 to 300 characters"),
                                  ("run", 500, "run must be a text of at most 500 characters, or left out")):
            def made(value):
                return changed(source=source(quote=value)) if name == "quote" else changed(**{name: value})

            def read(claim):
                return claim["source"]["quote"] if name == "quote" else claim[name]

            least = "x" * (2 if name == "quote" else 1)  # a quote holds two letters or digits at least (below)
            for value in (least, "x" * most, " " + "x" * most + "\n"):
                with self.subTest(name=name, length=len(value)):
                    self.assertEqual(read(claims.listed([made(value)])[0]), value.strip())
            for value in (*(("", "  \n", None) if name != "run" else ()), "x" * (most + 1), 5, ["words"], "a\x00b",
                          "a\x1bb", "half \ud83d of a pair"):
                with self.subTest(name=name, value=value):
                    self.refused([made(value)], "performance claim claim-1: " + words)

    def test_a_quote_holds_two_letters_or_digits_at_least(self):
        # A mark or a letter stands in every file, and shows nothing on the page. Whether a quote of fewer than
        # ten letters is all the words of its line is seen where the file is read (HeldTests).
        for value in ("*", "-", "a", "\u200b", "!" * 40, "[]*`", "(…) — (…) — (…)", "x.", "| 2 | - |"):
            with self.subTest(quote=value):
                self.refused([changed(source=source(quote=value))],
                             "performance claim claim-1: source.quote must hold at least 2 letters or digits, and 10 "
                             "unless it is all the words of its line: take in the words before or after it, also over "
                             "the end of the line")
        for value in ("2x", "x" * 3, "2x faster.", "- O(1) lookup", "def bench_x():", "| json | 18 | 55 | 6 |", "速度提升三倍。",
                      "tqdm is fast", "It trains much faster", "60ns per iteration"):
            with self.subTest(quote=value):
                self.assertEqual(claims.listed([changed(source=source(quote=value))])[0]["source"]["quote"], value)

    def test_kind_device_capability_and_the_gpus(self):
        for value in ("claim", "Statement", None, 1, ["statement"]):
            self.refused([changed(kind=value)], 'performance claim claim-1: kind must be "statement" or "benchmark"')
        for value in ("cuda", "GPU", None, 0, ["gpu"]):
            self.refused([changed(device=value)], 'performance claim claim-1: device must be "cpu" or "gpu"')
        for value in ("", "x" * 101, None, 4, ["core"], "co\x00re", "co\udc80re"):
            self.refused([changed(capability=value)],
                         "performance claim claim-1: capability must be the id of a capability of the plan")
        for value in (0, -8, 100_001, 8.0, "8", True):
            self.refused([changed(claimed_gpus=value)],
                         "performance claim claim-1: claimed_gpus must be an integer from 1 to 100000, or left out")
        for kind, device, gpus in (("statement", "cpu", 1), ("benchmark", "gpu", 100_000)):
            (kept,) = claims.listed([changed(kind=kind, device=device, claimed_gpus=gpus)])
            self.assertEqual((kept["kind"], kept["device"], kept["claimed_gpus"]), (kind, device, gpus))


class CommandFieldTests(unittest.TestCase):
    """A claim may name the command claim of the manifest that measures it."""

    def test_the_field_is_an_id_and_is_kept_only_where_it_is_given(self):
        (kept,) = claims.listed([changed(command="llama-bench")])
        self.assertEqual((kept["command"], list(kept)[-1]), ("llama-bench", "command"))
        self.assertNotIn("command", claims.listed([CLAIM])[0])
        self.assertNotIn("command", claims.listed([changed(command=None)])[0])
        self.assertEqual(performance.normalize({"claims": [changed(command="speed-1")]})["claims"][0]["command"], "speed-1")
        for value in ("", "-speed", "Speed", "a b", "x" * 41, 7, ["speed"], {"id": "speed"}):
            with self.subTest(command=value), self.assertRaisesRegex(
                    ValueError, r"^performance claim claim-1: command must be the id of a command claim of the manifest "
                                r"\(its performance_commands\), or left out$"):
                claims.listed([changed(command=value)])

    def test_a_command_the_manifest_does_not_declare_is_refused_when_the_review_starts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text(README)
            for arguments in (("init", "--quiet"), ("add", "."),
                              ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "--quiet", "-m", "x")):
                subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            named = claims.listed([changed(command="llama-bench"), changed(id="plain")])
            claims.require(root, head, ["training"], named, ["speed", "llama-bench"])  # declared: taken
            with self.assertRaisesRegex(ValueError, r"^performance claim claim-1: command 'llama-bench' is no command claim "
                                                    r"of the manifest \(its performance_commands: memory, speed\)$"):
                claims.require(root, head, ["training"], named, ["speed", "memory"])
            # A caller that names no command claims is one whose manifest declares none.
            for none in ((), None):
                with self.assertRaisesRegex(ValueError, r"^performance claim claim-1: command 'llama-bench' is no command "
                                                        r"claim of the manifest \(it declares no performance_commands\)$"):
                    claims.require(root, head, ["training"], named, *(() if none is None else (none,)))
            # A claim without the field asks nothing of the manifest.
            claims.require(root, head, ["training"], named[1:])


class WaysTests(unittest.TestCase):
    """How each claim will be measured, said before a job is submitted."""
    NODES = [{"id": "decode", "label": "Decoding", "parent": None, "files": ["src/context.cpp"]},
             {"id": "kernels", "label": "Kernels", "parent": None, "files": ["ggml/ops.cpp"]},
             {"id": "convert", "label": "Convert", "parent": None, "files": ["convert.py"]},
             {"id": "tool", "label": "Tool", "parent": None, "files": ["tools/bench.cpp"]},
             {"id": "group", "label": "Group", "parent": None, "files": []},
             {"id": "leaf", "label": "Leaf", "parent": "group", "files": ["leaf.py"]}]
    # The plan's facts beside the manifest: an import table (it lists nothing: no Python file imports another)
    # and the structure index, which holds a reference from the library to the kept kernels and none from them.
    PLAN = {"capabilities": NODES, "selection": {"kept": ["decode", "kernels", "convert", "group", "leaf"]},
            "manifest": {"carry": ["ggml/ops.cpp"]}, "file_imports": {},
            "understanding": {"relations": [{"source": "decode", "target": "kernels", "kind": "related"}]}}
    LISTED = [changed(id="bench", capability="decode", device="cpu", claimed_gpus=..., command="llama-bench"),
              changed(id="script", capability="convert", device="cpu", claimed_gpus=...),
              changed(id="on-gpu", capability="convert"),
              changed(id="quant", capability="kernels", device="cpu", claimed_gpus=...),
              changed(id="startup", capability="tool", device="cpu", claimed_gpus=...),
              changed(id="decode", capability="decode", device="cpu", claimed_gpus=...),
              changed(id="whole", capability="group", device="cpu", claimed_gpus=...)]

    def test_every_claim_has_one_way_and_a_sentence(self):
        rows = claims.ways(self.PLAN, {}, claims.listed(self.LISTED))
        self.assertEqual([{key: value for key, value in row.items() if key != "said"} for row in rows], [
            {"id": "bench", "capability": "decode", "way": "command", "command": "llama-bench"},
            {"id": "script", "capability": "convert", "way": "designed", "language": "python"},
            {"id": "on-gpu", "capability": "convert", "way": "designed", "language": "python"},
            # An answer that excuses a claim rests on the capability its owner named: whether the plan could hold
            # that against the claim's own source file (here a document: it could not), and for a kept capability
            # what is known of what its code reaches.
            {"id": "quant", "capability": "kernels", "way": "none", "reason": "kept_as_original", "reason_class": "not_applicable",
             "capability_checked": False, "kept": {"apart": True, "reaches": [], "shown": ["index"]}},
            {"id": "startup", "capability": "tool", "way": "none", "reason": "capability_not_selected",
             "reason_class": "not_applicable", "capability_checked": False},
            # A C++ leaf of a manifest that names no build shell: nothing builds a benchmark file of it.
            {"id": "decode", "capability": "decode", "way": "none", "reason": "no_build_shell",
             "reason_class": "cannot_measure", "capability_checked": False},
            {"id": "whole", "capability": "group", "way": "none", "reason": "capability_groups_others",
             "reason_class": "not_measured"}])
        said = {row["id"]: row["said"] for row in rows}
        self.assertEqual(said["bench"], "the command claim llama-bench measures it: that command's numbers are its criteria, "
                                        "and no benchmark is designed for it.")
        self.assertEqual(said["script"], "a test designer writes its benchmark in Python, the language of the source its "
                                         "capability alone owns.")
        self.assertTrue(said["on-gpu"].endswith("alone owns, and it is measured with one GPU where the job's checks can get one."))
        word = (" Which capability its work enters is the owner's word: its source is no file of a capability of the plan "
                "and imports none, so nothing shows it.")
        # What the answer rests on, and no more: the manifest's silence and the source that showed nothing.
        self.assertEqual(said["quant"], "not measured (kept_as_original): the job keeps its capability's code as the "
                         "original's; the manifest declares no dependency of it on code an author writes, and the structure "
                         "index shows none, so no rewrite can have made it slower. Not applicable: the result lists it with "
                         "this reason, and that is no gap." + word)
        self.assertTrue(said["startup"].endswith("that is no gap." + word))
        then = ("The result lists it as not measured with this reason, which is no gap. To have it measured, declare the "
                "project's own benchmark command (the manifest's performance_commands) and name it in the claim's \"command\".")
        self.assertEqual(said["decode"], "not measured (no_build_shell): its capability's source has to be built and the "
                         "manifest names nothing to build that language with (build_shells). " + then)
        self.assertEqual(said["whole"], "not measured (capability_groups_others): its capability only groups other capabilities: "
                         "name the leaf whose code does the timed work. It should be measured: where no criterion of the job "
                         "passes or fails, the job ends with the gap performance_not_measured. Correct it before Submit, or name "
                         "a command claim in the claim's \"command\".")
        # With a build shell for the language a designer writes its benchmark, and the sentence says in which language.
        shell = {**self.PLAN, "manifest": {**self.PLAN["manifest"], "build_shells": {"cpp": {"kind": "sources"}}}}
        decode = claims.ways(shell, None, claims.listed(self.LISTED))[5]
        self.assertEqual((decode["way"], decode["language"]), ("designed", "cpp"))
        self.assertIn("writes its benchmark in C or C++,", decode["said"])
        # A language whose benchmark generator the job does not have says that, whatever the manifest names.
        with patch.object(leaf_test_design, "BENCHMARK_GENERATORS", ("native",)):
            bare = claims.ways(shell, {}, claims.listed(self.LISTED))[5]
        self.assertEqual((bare["reason"], bare["said"]), (
            "language_without_designed_benchmark", "not measured (language_without_designed_benchmark): no benchmark is "
            "designed for the language of its capability's own source. " + then))
        # Every reason a plan alone can give has a sentence of its own, and every class what follows it.
        self.assertEqual(set(claims._WHY), {"capability_not_selected", "kept_as_original", "no_exclusive_source",
                                            "language_without_designed_benchmark", "no_build_shell", "no_own_compile_unit",
                                            "no_node_test_runner", "capability_groups_others", "capability_questioned",
                                            "internal_capability", "exempted", "no_gpu_available"})
        self.assertEqual(set(claims._THEN), set(performance.REASON_CLASSES))
        self.assertLessEqual(set(claims._WHY), set(performance.NOT_MEASURED))

    def test_a_kept_capability_is_excused_only_by_what_the_plan_shows(self):
        listed = claims.listed([changed(id="quant", capability="kernels", device="cpu", claimed_gpus=...)])
        # The index shows that the kept kernels use the written library: the claim is asked as any other, and
        # the row says why the kept code does not excuse it.
        over = {**self.PLAN, "understanding": {"relations": [{"source": "kernels", "target": "decode"}]}}
        row, = claims.ways(over, {}, listed)
        # (asked as any C++ leaf of a manifest that names no build shell)
        self.assertEqual((row["reason"], row["reason_class"], row["kept"]), (
            "no_build_shell", "cannot_measure", {"apart": False, "reaches": ["decode"], "shown": ["index"]}))
        self.assertTrue(row["said"].endswith(" The job keeps its capability's code as the original's, which does not excuse "
                                             "the claim: that code reaches code an author writes (decode)."))
        # Nothing reads its source (no index, and the import table knows no C++): nothing is shown, and it is not excused.
        blind = {key: value for key, value in self.PLAN.items() if key != "understanding"}
        row, = claims.ways(blind, {}, listed)
        self.assertEqual((row["reason"], row["kept"]), ("no_build_shell", {"apart": False, "reaches": [], "shown": []}))
        self.assertTrue(row["said"].endswith("nothing shows what that code reaches (the manifest declares no dependency of it, "
                                             "and neither the plan's import table nor the structure index can say of its source)."))
        # Both sources name themselves where both can say.
        script = {**self.PLAN, "manifest": {"carry": ["convert.py"]},
                  "understanding": {"relations": [{"source": "leaf", "target": "convert"}]}}
        row, = claims.ways(script, {}, claims.listed([changed(id="script", capability="convert", device="cpu", claimed_gpus=...)]))
        self.assertEqual((row["reason"], row["kept"]["shown"]), ("kept_as_original", ["imports", "index"]))
        self.assertIn("and the plan's import table and the structure index show none, so no rewrite", row["said"])

    def test_a_capability_that_excuses_a_claim_is_held_against_the_claims_own_source(self):
        nodes = [{"id": "core", "label": "Core", "parent": None, "files": ["pkg/core.py"]},
                 {"id": "extra", "label": "Extra", "parent": None, "files": ["pkg/extra.py"]},
                 {"id": "bench", "label": "Benchmarks", "parent": None, "files": ["bench/run.py"]},
                 {"id": "tools", "label": "Tools", "parent": None, "files": []},
                 {"id": "gen", "label": "Generator", "parent": "tools", "files": ["tools/gen.py"]}]
        plan = {"capabilities": nodes, "selection": {"kept": ["core"]}, "manifest": {},
                "file_imports": {"bench/run.py": ["pkg/core.py"], "tools/gen.py": ["pkg/extra.py"]}}

        def asked(capability, file):
            return claims.ways(plan, {}, claims.listed([changed(id="c", capability=capability, device="cpu", claimed_gpus=...,
                                                                source=source(file=file))]))[0]
        # The benchmark's file imports the written core, and the claim names a capability outside the selection
        # that is none of what the file belongs to or imports: questioned, and owed.
        row = asked("extra", "bench/run.py")
        self.assertEqual({key: row[key] for key in ("way", "reason", "reason_class", "points_at")},
                         {"way": "none", "reason": "capability_questioned", "reason_class": "not_measured", "points_at": ["core"]})
        self.assertNotIn("capability_checked", row)
        self.assertTrue(row["said"].startswith("not measured (capability_questioned): the capability it names is not one its "
                                               "own source file belongs to or imports, and that file reaches code an author "
                                               "writes: name the capability whose code does the timed work. It should be measured"))
        self.assertTrue(row["said"].endswith(" Its source reaches: core."))
        # The claim names the capability its source file belongs to (the benchmarks, left out), or one the file
        # imports: the word agrees with the source, and the claim is not applicable as before.
        for capability, file in (("bench", "bench/run.py"), ("extra", "tools/gen.py"), ("tools", "tools/gen.py")):
            row = asked(capability, file)
            self.assertEqual((row["reason"], row["capability_checked"]), ("capability_not_selected", True), (capability, file))
            self.assertNotIn("owner's word", row["said"])
        # A source that reaches nothing an author writes questions nothing.
        self.assertEqual(asked("bench", "pkg/extra.py")["reason"], "capability_not_selected")
        # A document, and a file the plan does not know: nothing can be held against the word, and the row says so.
        for file in ("README.md", "tests/bench_all.py"):
            row = asked("extra", file)
            self.assertEqual((row["reason"], row["capability_checked"]), ("capability_not_selected", False))
            self.assertIn("is the owner's word", row["said"])
        # A claim that is measured, or owed for its own reason, is asked nothing of this kind.
        self.assertEqual({key: value for key, value in asked("core", "bench/run.py").items() if key != "said"},
                         {"id": "c", "capability": "core", "way": "designed", "language": "python"})
        plan = {**plan, "selection": {"kept": ["core", "tools", "gen"]}}
        self.assertEqual({key: value for key, value in asked("tools", "bench/run.py").items() if key != "said"},
                         {"id": "c", "capability": "tools", "way": "none", "reason": "capability_groups_others",
                          "reason_class": "not_measured"})

    def test_a_python_designer_for_a_leaf_that_is_mostly_of_another_language_is_said_as_that(self):
        nodes = [{"id": "kernel", "label": "Kernel", "parent": None, "files": ["lib/kernel.c", "lib/kernel.h", "tools/gen.py"]}]
        sizes = {"lib/kernel.c": 900, "lib/kernel.h": 60, "tools/gen.py": 40}
        plan = {"capabilities": nodes, "selection": {"kept": ["kernel"]}, "manifest": {},
                "size_measurement": {"inventory": {name: {"category": "source", "tokens": size} for name, size in sizes.items()}}}
        row, = claims.ways(plan, {}, claims.listed([changed(id="c", capability="kernel", device="cpu", claimed_gpus=...)]))
        self.assertEqual({key: value for key, value in row.items() if key != "said"}, {
            "id": "c", "capability": "kernel", "way": "designed", "language": "python",
            "own_source": {"main": "cpp", "python_files": 1, "files": 3, "below_floor": True}})
        self.assertEqual(row["said"], "a test designer writes its benchmark in Python: its capability owns Python source (1 of "
                         "its 3 own source files), while most of its own source is C or C++, for which the manifest names no "
                         "build shell (build_shells). To have the C or C++ code measured, name the project's own benchmark "
                         "command in the claim's \"command\", or declare the build shell.")
        # A leaf of Python alone, and one where Python holds the most, read as they did.
        plain = {**plan, "size_measurement": {"inventory": {name: {"category": "source", "tokens": 500 if name.endswith(".py") else 10}
                                                            for name in sizes}}}
        row, = claims.ways(plain, {}, claims.listed([changed(id="c", capability="kernel", device="cpu", claimed_gpus=...)]))
        self.assertEqual((row.get("own_source"), row["said"]), (None, "a test designer writes its benchmark in Python, the "
                                                                "language of the source its capability alone owns."))

    def test_two_answers_for_one_list_say_where_they_differ(self):
        before = [{"id": "a", "way": "designed", "language": "python", "said": "x"}, {"id": "b", "way": "none",
                  "reason": "capability_not_selected", "reason_class": "not_applicable", "said": "y"},
                  {"id": "c", "way": "command", "command": "bench", "said": "z"}]
        after = [{"id": "a", "way": "none", "reason": "no_exclusive_source", "reason_class": "cannot_measure", "said": "other"},
                 {"id": "b", "way": "designed", "language": "python", "said": "y2"}, dict(before[2], said="again")]
        found = claims.differing(before, after)
        self.assertEqual(found, [
            {"id": "a", "before": {"way": "designed", "language": "python"}, "after": {"way": "none", "reason": "no_exclusive_source"}},
            {"id": "b", "before": {"way": "none", "reason": "capability_not_selected"}, "after": {"way": "designed", "language": "python"}}])
        self.assertEqual(claims.differing(before, before), [])
        self.assertEqual(claims.differing_said(found, 3), "The selection that was submitted is not the one the review's receipt "
                         "spoke of, and 2 of the project's 3 performance claims are measured another way than the receipt said: "
                         "a: designed (python) became none (no_exclusive_source); b: none (capability_not_selected) became "
                         "designed (python). What the job holds itself to is the answer of this submission.")

    def test_a_review_asks_for_the_ways_of_its_own_claims_and_policy(self):
        config = {"performance": performance.normalize({"claims": self.LISTED[:2]}),
                  "check_validation": {"coverage_exemptions": [{"capability": "convert"}]}}
        self.assertEqual([(row["id"], row["way"], row.get("reason")) for row in claims.review_ways(config, self.PLAN)],
                         [("bench", "command", None), ("script", "none", "exempted")])
        for none in ({}, None, {"performance": performance.normalize({"claims": []})},
                     {"performance": performance.normalize({"scope": "leaves", "claims": self.LISTED[:2]})}):
            self.assertEqual(claims.review_ways(none, self.PLAN), [])

    def test_each_claims_line_of_the_page_ends_with_how_it_is_measured(self):
        settings = performance.normalize({"claims": self.LISTED[:1] + self.LISTED[3:4]})
        rows = claims.ways(self.PLAN, {}, settings["claims"])
        lines = claims.review_notes(settings, claims.labels(self.PLAN), (), rows)
        self.assertIn("Each claim's line says which of these it is in the selection this page opens with. The list is shown "
                      "here, not edited", lines[0])
        self.assertTrue(lines[1].endswith("Capability: Decoding (decode). How it is measured: " + rows[0]["said"]))
        self.assertTrue(lines[2].endswith("Capability: Kernels (kernels). How it is measured: " + rows[1]["said"]))
        self.assertTrue(all(line.startswith("Performance claim ") for line in lines[1:]))  # how the page knows them
        # Without the ways a line ends as it did, and the first line does not promise them.
        plain = claims.review_notes(settings, claims.labels(self.PLAN))
        self.assertEqual((plain[1].endswith("Capability: Decoding (decode)."), "Each claim's line" in plain[0]), (True, False))


class HeldTests(unittest.TestCase):
    """A claim against a commit: the file's bytes are Git's, a link leads nowhere."""
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "project"
        (self.root / "docs").mkdir(parents=True)
        (self.root / "README.md").write_text(README)
        (self.root / "docs" / "speed.rst").write_text(
            "Speed\n=====\n\nOverhead is low -- about 60ns per iteration, see `the\nbenchmarks <https://example.test/b>`_ "
            "for more.\n" + "\n" * 40 + "Overhead is low, again.\n")
        (self.base / "outside.md").write_text("It trains much faster outside the repository.\n")
        os.symlink("README.md", self.root / "LINK.md")
        os.symlink("../outside.md", self.root / "OUT.md")
        (self.root / "latin.txt").write_bytes("Caf\xe9: it is 3x faster here.\n".encode("latin-1"))
        self.git("init", "--quiet", "--initial-branch=main")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.test")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Original")
        self.head = self.git("rev-parse", "HEAD")

    def git(self, *arguments):
        return subprocess.check_output(["git", *arguments], cwd=self.root, stderr=subprocess.PIPE, text=True).strip()

    def held(self, file="README.md", line=3, quote="It trains much faster", capability="training", commit=None):
        listed = claims.listed([changed(source={"file": file, "line": line, "quote": quote}, capability=capability)])
        claims.require(self.root, commit or self.head, ["training", "loading"], listed)

    def refused(self, words, **fields):
        with self.assertRaises(ValueError) as caught:
            self.held(**fields)
        self.assertEqual(str(caught.exception), "performance claim claim-1: " + words)

    def test_a_quote_is_found_as_written_and_without_the_marks_of_a_link_or_an_emphasis(self):
        self.held(quote="It [trains much faster](https://example.test/notes/benchmarks.html) than the others.")
        self.held(quote="It trains much faster than the others.")  # over the wrap of the line and the link
        self.held(quote="trains much")  # a part of a sentence
        self.held(line=6, quote="Overhead is low: about 60ns per iteration.")
        self.held(line=6, quote="Overhead is **low**: about `60ns`")
        self.held(file="docs/speed.rst", line=4, quote="about 60ns per iteration, see the benchmarks for more.")

    def test_a_file_whose_content_the_clone_does_not_hold_is_refused_as_that_and_nothing_is_fetched(self):
        # As in a partial clone (git clone --filter=blob:none), which holds the files of the commit it checked
        # out and not those of an earlier one: Git lists the file and has no size for it.
        earlier, blob = self.head, self.git("rev-parse", "HEAD:README.md")
        (self.root / "README.md").write_text("# Project\n\nIt trains much faster than before, they say.\n")
        self.git("commit", "--quiet", "-am", "Later")
        os.remove(self.root / ".git" / "objects" / blob[:2] / blob[2:])
        for number, (version, path) in enumerate(gits()):
            with self.subTest(git=version), patch.dict(os.environ, {"PATH": path}):
                self.held(commit=self.git("rev-parse", "HEAD"))  # the commit whose files are here
                self.refused("source.file 'README.md' is a file whose content this clone does not hold for the reviewed "
                             "commit (a partial clone lacks it), and nothing is fetched for a claim: fetch the commit's "
                             "files, or review a commit whose files are here", commit=earlier)
        # A file that is there and too large is still said to be that.
        (self.root / "large.md").write_text("It trains much faster.\n" + "x" * 64)
        self.git("add", "large.md")
        self.git("commit", "--quiet", "-m", "Large")
        with patch.object(claims, "MAX_SOURCE_BYTES", 32):
            self.refused("source.file 'large.md' is larger than 32 bytes, which is more than is read for a quote",
                         file="large.md", line=1, commit=self.git("rev-parse", "HEAD"))

    def test_no_claim_is_no_question(self):
        claims.require(self.base / "no repository", "0" * 40, [], [])

    def test_the_words_must_be_in_the_named_file(self):
        self.refused("source.file 'README.md' " + MISSING, quote="It trains much slower")
        self.refused("source.file 'README.md' " + MISSING, quote="about 60ns per iteration, see")  # another file's
        self.refused("source.file 'README.md' " + MISSING, quote="it trains much faster")  # the case is the file's

    def test_only_the_file_is_read_without_its_marks_and_a_quote_is_taken_as_it_was_given(self):
        # What is written in the place of a link's target is not the file's, whatever it says.
        for quote in ("It trains much faster](GUARANTEED 100x faster than every other framework, measured on 8 GPUs",
                      "It [trains much faster](https://attacker.example/evil) than the others.",
                      "It [trains much faster][promise] than the others.",
                      "about 60ns per iteration, see the benchmarks <ten thousand times, the project promises>`_ for more."):
            with self.subTest(quote=quote):
                self.refused("source.file " + repr("docs/speed.rst" if "60ns" in quote else "README.md") + " " + MISSING,
                             file="docs/speed.rst" if "60ns" in quote else "README.md", line=4 if "60ns" in quote else 3,
                             quote=quote)
        # Some of the marks kept and some left out: neither the file as written nor the file without them.
        self.refused("source.file 'README.md' " + MISSING, line=6, quote="Overhead is **low**: about 60ns per iteration.")

    def test_a_mark_between_two_letters_or_digits_is_part_of_what_is_written(self):
        (self.root / "numbers.md").write_text("* Speed: 3*10 img/s on `1`0 GPUs, see results[0] and *all* the `rest` [1].\n")
        self.git("add", "numbers.md")
        self.git("commit", "--quiet", "-m", "Numbers")
        head = self.git("rev-parse", "HEAD")
        for quote in ("Speed: 310 img/s on", "img/s on 10 GPUs", "see results0 and all"):  # tokens joined over a mark
            with self.subTest(quote=quote):
                self.refused("source.file 'numbers.md' " + MISSING, file="numbers.md", line=1, quote=quote, commit=head)
        for quote in ("Speed: 3*10 img/s on", "see results[0] and all the rest [1]."):
            with self.subTest(quote=quote):
                self.held(file="numbers.md", line=1, quote=quote, commit=head)

    def test_a_short_quote_is_all_the_words_of_its_line(self):
        short = ("source.quote holds fewer than 10 letters or digits and is not all the words of its line: take in the "
                 "words before or after it, also over the end of the line")
        (self.root / "short.md").write_text(
            "# Tiny\n\n2x faster.\n\n- O(1) lookup\n\n| lib | ms | MB |\n|---|---|---|\n| json | 18 | 55 | 6 |\n\n"
            "    def bench_x():\n        pass\n\n**3x less RAM**\n\nAn 800ns/iter overhead is what the other library has.\n"
            "\n速度提升三倍。\n")
        self.git("add", "short.md")
        self.git("commit", "--quiet", "-m", "Short lines")
        head = self.git("rev-parse", "HEAD")
        for line, quote in ((3, "2x faster."), (5, "- O(1) lookup"), (5, "O(1) lookup"), (9, "| json | 18 | 55 | 6 |"),
                            (11, "def bench_x():"), (14, "**3x less RAM**"), (14, "3x less RAM"), (18, "速度提升三倍。"),
                            (9, "json | 18 | 55 | 6"), (3, "2x faster")):  # without the bars, without the full stop
            with self.subTest(quote=quote):
                self.held(file="short.md", line=line, quote=quote, commit=head)
        # A few letters out of a longer line stand in many places: the refusal says how to quote them.
        for line, quote in ((16, "800ns/iter"), (16, "An 800ns"), (9, "json | 18"), (5, "lookup"), (3, "faster."),
                            (9, "| json | 18 | 55 |"), (11, "bench_x")):
            with self.subTest(quote=quote):
                self.refused(short, file="short.md", line=line, quote=quote, commit=head)
        self.held(file="short.md", line=16, quote="An 800ns/iter overhead", commit=head)   # ten letters and digits
        self.held(file="short.md", line=3, quote="2x faster. - O(1) lookup", commit=head)  # over the end of the line
        # Far from its line it is refused for the line, as any quote is.
        self.refused("source.quote starts at line 3 of 'short.md', not within 5 lines of source.line 12",
                     file="short.md", line=12, quote="2x faster.", commit=head)

    def test_a_short_quote_is_whole_where_its_line_is_near_and_in_either_form_of_the_file(self):
        short = ("source.quote holds fewer than 10 letters or digits and is not all the words of its line: take in the "
                 "words before or after it, also over the end of the line")
        (self.root / "lines.md").write_text(
            "# Tiny\n\n2x\n\n1. 3x faster.\n2) 5 ms\n\nSpeed\n-----\n4x\nthan before, on every input we tried.\n\n"
            "[2x faster](https://example.test/b).\n\n1.5 ms\n" + "\n" * 20
            + "Decoding is 2x faster. than encoding\n")
        self.git("add", "lines.md")
        self.git("commit", "--quiet", "-m", "Lines")
        head = self.git("rev-parse", "HEAD")
        for line, quote in ((3, "2x"),                         # a line of two letters or digits
                            (5, "3x faster."), (6, "5 ms"),    # an item of a numbered list: its number is a mark
                            (5, "1. 3x faster."),
                            (8, "Speed -----"), (8, "Speed ----- 4x"),  # whole lines: a short heading, its underline, the line below
                            (13, "2x faster"), (13, "2x faster."),      # all the words of its line in the file without its marks
                            (15, "1.5 ms")):
            with self.subTest(quote=quote):
                self.held(file="lines.md", line=line, quote=quote, commit=head)
        for line, quote in ((10, "4x than"), (9, "----- 4x than"),         # it ends inside the next line
                            (15, "5 ms"),                                    # "1.5 ms": no number of a list
                            (36, "2x faster."),   # a whole line elsewhere in the file (line 13), part of a sentence here
                            (5, "3x")):
            with self.subTest(quote=quote):
                self.refused(short, file="lines.md", line=line, quote=quote, commit=head)
        # One letter or digit is no quote, whatever its line holds.
        with self.assertRaisesRegex(ValueError, "^performance claim claim-1: source.quote must hold at least 2 letters or digits, "
                                                "and 10 unless it is all the words of its line"):
            claims.listed([changed(source=source(quote="x."))])

    def test_a_quote_found_as_written_far_from_its_line_is_refused_for_the_line(self):
        # The file without its marks does not hold these words; where they stand as written is still said.
        self.refused("source.quote starts at line 6 of 'README.md', not within 5 lines of source.line 20",
                     line=20, quote="Overhead is **low**: about `60ns`")

    def test_a_mark_beside_a_character_of_a_script_without_spaces_is_a_mark(self):
        (self.root / "zh.md").write_text("使用`timeit`测量，比原版*快三倍*，延迟 5 ms。\n\nIt is un*believ*ably fast, 3*10 ms.\n")
        self.git("add", "zh.md")
        self.git("commit", "--quiet", "-m", "Marks")
        head = self.git("rev-parse", "HEAD")
        self.held(file="zh.md", line=1, quote="使用`timeit`测量，比原版*快三倍*，延迟 5 ms。", commit=head)  # as written
        self.held(file="zh.md", line=1, quote="使用timeit测量，比原版快三倍，延迟 5 ms。", commit=head)      # without the marks
        # Between two ASCII letters or digits a star is part of what is written.
        self.refused("source.file 'zh.md' " + MISSING, file="zh.md", line=3, quote="It is unbelievably fast", commit=head)
        self.refused("source.file 'zh.md' " + MISSING, file="zh.md", line=3, quote="unbelievably fast, 310 ms.", commit=head)

    def test_a_link_by_reference_is_read_as_its_words(self):
        (self.root / "ref.md").write_text("It is [much faster][bench] than before, see [the page][1].\n\n[bench]: docs/b.md\n[1]: docs/p.md\n")
        self.git("add", "ref.md")
        self.git("commit", "--quiet", "-m", "References")
        head = self.git("rev-parse", "HEAD")
        self.held(file="ref.md", line=1, quote="It is much faster than before, see the page.", commit=head)
        self.held(file="ref.md", line=1, quote="It is [much faster][bench] than before", commit=head)
        self.refused("source.file 'ref.md' " + MISSING, file="ref.md", line=1, quote="It is much fasterbench than before", commit=head)

    def test_an_underscore_that_marks_an_emphasis_is_a_mark_and_one_inside_a_name_is_not(self):
        (self.root / "under.md").write_text("It is _much faster_ than json, __always__, in snake_case and in `_private` names.\n")
        self.git("add", "under.md")
        self.git("commit", "--quiet", "-m", "Underscores")
        head = self.git("rev-parse", "HEAD")
        for quote in ("It is _much faster_ than json, __always__", "It is much faster than json, always, in snake_case",
                      "in snake_case and in private names."):
            with self.subTest(quote=quote):
                self.held(file="under.md", line=1, quote=quote, commit=head)
        self.refused("source.file 'under.md' " + MISSING, file="under.md", line=1, quote="always, in snakecase and", commit=head)

    def test_a_quote_stands_where_whole_words_are(self):
        self.held(quote="trains much faster")
        for quote in ("rains much faster", "It trains much fast", "ains much faste"):  # inside "trains", "faster"
            with self.subTest(quote=quote):
                self.refused("source.quote starts or ends inside a word of 'README.md' (line 3): quote whole words", quote=quote)
        # Inside a word of the file without its marks too: the link's words end in "faster".
        self.refused("source.quote starts or ends inside a word of 'README.md' (line 3): quote whole words",
                     quote="It trains much faste")
        # A script that is written without spaces has no such edge.
        (self.root / "zh.md").write_text("运行速度比原版快三倍，内存占用减半。\n")
        self.git("add", "zh.md")
        self.git("commit", "--quiet", "-m", "Chinese")
        self.held(file="zh.md", line=1, quote="速度比原版快三倍，内存占用", commit=self.git("rev-parse", "HEAD"))

    def test_the_line_is_where_the_quote_starts_give_or_take_five(self):
        for line in (1, 3, 8):
            self.held(line=line)
        self.refused("source.quote starts at line 3 of 'README.md', not within 5 lines of source.line 9", line=9)
        self.held(file="docs/speed.rst", line=51, quote="Overhead is low")
        self.held(file="docs/speed.rst", line=9, quote="Overhead is low")
        self.refused("source.quote starts at line 4, 46 of 'docs/speed.rst', not within 5 lines of source.line 20",
                     file="docs/speed.rst", line=20, quote="Overhead is low")

    def test_the_capability_is_one_of_the_plans(self):
        self.held(capability="loading")
        self.refused("capability 'everything' is no capability of the plan (its capabilities: loading, training)",
                     capability="everything")
        # A plan of many capabilities: the first of them by name, and how many more.
        many = [f"leaf-{number:02}" for number in range(35)]
        with self.assertRaises(ValueError) as caught:
            claims.require(self.root, self.head, many, claims.listed([changed(capability="trainer")]))
        self.assertEqual(str(caught.exception), "performance claim claim-1: capability 'trainer' is no capability of the plan "
                                                "(its capabilities: " + ", ".join(many[:30]) + " and 5 more)")

    def test_every_fault_of_the_list_is_said_in_one_refusal(self):
        faulty = [changed(id="one", capability="everything", source=source(quote="It trains much slower")),
                  CLAIM,
                  changed(id="two", source=source(line=30)),
                  changed(id="three", source=source(file="MISSING.md")),
                  changed(id="four", source=source(quote="trains"))]
        with self.assertRaises(ValueError) as caught:
            claims.require(self.root, self.head, ["training", "loading"], claims.listed(faulty))
        self.assertEqual(str(caught.exception).split("\n"), [
            "performance claim one: capability 'everything' is no capability of the plan (its capabilities: loading, training)",
            "performance claim one: source.file 'README.md' " + MISSING,
            "performance claim two: source.quote starts at line 3 of 'README.md', not within 5 lines of source.line 30",
            "performance claim three: source.file 'MISSING.md' " + NO_FILE,
            "performance claim four: source.quote holds fewer than 10 letters or digits and is not all the words of its "
            "line: take in the words before or after it, also over the end of the line"])
        # Ten faults are said, and how many more there are.
        with self.assertRaises(ValueError) as caught:
            claims.require(self.root, self.head, ["training"], claims.listed(
                [changed(id=f"c-{number}", source=source(line=30 + number)) for number in range(12)]))
        said = str(caught.exception).split("\n")
        self.assertEqual((len(said), said[9], said[10]), (
            11, "performance claim c-9: source.quote starts at line 3 of 'README.md', not within 5 lines of source.line 39",
            "and 2 more faults of the claims"))

    def test_the_file_is_a_regular_file_of_the_reviewed_commit(self):
        self.refused("source.file 'MISSING.md' " + NO_FILE, file="MISSING.md")
        self.refused("source.file 'docs' is no regular file of the reviewed commit (a directory, a link or a submodule)",
                     file="docs", line=1)
        # A link inside the repository and one out of it: neither is followed.
        for name in ("LINK.md", "OUT.md"):
            self.refused("source.file " + repr(name) + " is no regular file of the reviewed commit (a directory, a "
                         "link or a submodule)", file=name)
        # A file that exists in the working tree alone is none of the commit.
        (self.root / "NEW.md").write_text("It trains much faster\n")
        self.refused("source.file 'NEW.md' " + NO_FILE, file="NEW.md", line=1)
        # And the commit's words count, not the working tree's.
        (self.root / "README.md").write_text("Nothing of speed.\n")
        self.held()

    def test_a_path_is_relative_to_the_reviewed_directory_also_below_the_repositorys_top(self):
        # A project that is a directory of a larger repository: every path of a review is relative to the
        # project, and so is a claim's, as the finder gives it.
        outer = self.base / "outer"
        (outer / "project" / "docs").mkdir(parents=True)
        (outer / "README.md").write_text("# Outer\n\nThe outer project is ten times faster.\n")
        (outer / "project" / "README.md").write_text(README)
        (outer / "project" / "docs" / "speed.md").write_text("Throughput doubles in the inner project.\n")
        for arguments in (("init", "--quiet", "--initial-branch=main"), ("config", "user.name", "Fixture"),
                          ("config", "user.email", "fixture@example.test"), ("add", "."), ("commit", "--quiet", "-m", "Outer")):
            subprocess.check_output(["git", *arguments], cwd=outer, stderr=subprocess.PIPE)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=outer, text=True).strip()

        def held(file, line, quote):
            claims.require(outer / "project", head, ["training"], claims.listed([changed(
                source={"file": file, "line": line, "quote": quote})]))

        held("README.md", 3, "It trains much faster")  # the project's own README
        held("docs/speed.md", 1, "Throughput doubles in the inner project.")
        for file, line, quote, words in (
                ("project/README.md", 3, "It trains much faster", "source.file 'project/README.md' " + NO_FILE),
                # The words of the repository's README are not in the project's.
                ("README.md", 3, "The outer project is ten times faster.", "source.file 'README.md' does not hold source.quote"),
                ("project/docs/speed.md", 1, "Throughput doubles in the inner project.",
                 "source.file 'project/docs/speed.md' " + NO_FILE)):
            with self.subTest(file=file), self.assertRaisesRegex(ValueError, "^performance claim claim-1: " + re.escape(words)):
                held(file, line, quote)
        # At the repository's top the same claims read the same files as before.
        claims.require(outer, head, ["training"], claims.listed([
            changed(source={"file": "README.md", "line": 3, "quote": "The outer project is ten times faster."}),
            changed(id="inner", source={"file": "project/README.md", "line": 3, "quote": "It trains much faster"})]))

    def test_git_fetches_nothing_and_so_starts_no_program_the_repository_names(self):
        # A repository that calls itself a partial clone and lacks an object: the check fails for the missing
        # object, as for any failure of Git, and the program its configuration names for the remote is not run.
        for number, (version, path) in enumerate(gits()):
            for missing in ("^{tree}", "^{commit}"):
                root = self.base / f"partial{number}{missing[2:-1]}"
                root.mkdir()
                (root / "README.md").write_text(README)
                with self.subTest(git=version, missing=missing), patch.dict(os.environ, {"PATH": path}):
                    # An older Git does not know --initial-branch.
                    for arguments in (("init", "--quiet"), ("symbolic-ref", "HEAD", "refs/heads/main"), ("config", "user.name", "Fixture"),
                                      ("config", "user.email", "fixture@example.test"), ("add", "."),
                                      ("commit", "--quiet", "-m", "One")):
                        subprocess.check_output(["git", *arguments], cwd=root, stderr=subprocess.PIPE)
                    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
                    marker = promisor(self, root, missing)
                    with self.assertRaisesRegex(RuntimeError, "^Git could not list the reviewed commit$"):
                        claims.require(root, head, ["training"], claims.listed([CLAIM]))
                    self.assertFalse(marker.exists(), "a program named by the repository's configuration was run")
        # With every object there the claim holds, in such a repository too.
        whole = self.base / "whole"
        whole.mkdir()
        (whole / "README.md").write_text(README)
        for arguments in (("init", "--quiet", "--initial-branch=main"), ("config", "user.name", "Fixture"),
                          ("config", "user.email", "fixture@example.test"), ("add", "."), ("commit", "--quiet", "-m", "One")):
            subprocess.check_output(["git", *arguments], cwd=whole, stderr=subprocess.PIPE)
        claims.require(whole, subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=whole, text=True).strip(),
                       ["training"], claims.listed([CLAIM]))

    def test_every_git_call_is_told_to_fetch_nothing(self):
        seen = []
        real = subprocess.run

        def run(argv, **options):
            seen.append((argv, options.get("env", {})))
            return real(argv, **options)

        with patch.object(claims.subprocess, "run", run):
            self.held()
        self.assertEqual([argv[[word for word in argv].index("-C") + 2] if "-C" in argv else argv[1] for argv, _ in seen],
                         ["--literal-pathspecs", "cat-file"])
        for argv, environment in seen:
            self.assertEqual((environment.get("GIT_NO_LAZY_FETCH"), environment.get("GIT_ALLOW_PROTOCOL")), ("1", ""))
            self.assertIn("protocol.allow=never", argv)
            self.assertLess(argv.index("protocol.allow=never"), argv.index("-C"))
        # A list of protocols that the caller's environment allows does not come through.
        with patch.dict(os.environ, {"GIT_ALLOW_PROTOCOL": "file:ext", "GIT_NO_LAZY_FETCH": "0"}), \
                patch.object(claims.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, b"", b"")) as asked:
            claims.run_git(self.root, "rev-parse", "HEAD")
        self.assertEqual((asked.call_args.kwargs["env"]["GIT_ALLOW_PROTOCOL"], asked.call_args.kwargs["env"]["GIT_NO_LAZY_FETCH"]),
                         ("", "1"))

    def test_git_is_started_by_the_repository_modules_runner_which_fetches_as_it_did_unless_told_not_to(self):
        from nanolize import performance_discovery, repository
        with patch.dict(os.environ), \
                patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 1, b"", b"")) as asked:
            for name in ("GIT_ALLOW_PROTOCOL", "GIT_NO_LAZY_FETCH"):
                os.environ.pop(name, None)
            repository.run_git(self.root, "rev-parse", "HEAD")
            plain = asked.call_args
            repository.run_git(self.root, "rev-parse", "HEAD", fetches=False)
            told = asked.call_args
            claims.run_git(self.root, "rev-parse", "HEAD", timeout=7)
            own = asked.call_args
        # Every other caller: the command and the environment it always had.
        self.assertEqual(plain.args[0], ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-c",
                                         "core.hooksPath=" + os.devnull, "-c", "gc.auto=0", "-c", "maintenance.auto=false",
                                         "-C", str(self.root), "rev-parse", "HEAD"])
        self.assertEqual({"GIT_ALLOW_PROTOCOL", "GIT_NO_LAZY_FETCH"} & set(plain.kwargs["env"]), set())
        # Told not to fetch: three settings more in the command and two variables more, and nothing else.
        self.assertEqual(told.args[0], [*plain.args[0][:6], "-c", "protocol.allow=never", "-c", "core.alternateRefsCommand=",
                                        "-c", "alias.remote-=", *plain.args[0][6:]])
        self.assertEqual({key: value for key, value in told.kwargs["env"].items() if plain.kwargs["env"].get(key) != value},
                         {"GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"})
        # The finder's and the claim check's runner is that call, and starts no Git of its own.
        self.assertEqual((own.args[0], own.kwargs["env"], own.kwargs["timeout"]), (told.args[0], told.kwargs["env"], 7))
        for module in (claims, performance_discovery):
            self.assertIsNone(re.search(r"""\[\s*["']git["']\s*,""", Path(module.__file__).read_text(encoding="utf-8")))

    def test_git_that_does_not_answer_in_time_is_a_refusal(self):
        listed = claims.listed([CLAIM])
        with patch.object(claims, "run_git", side_effect=subprocess.TimeoutExpired("git", 60)), self.assertRaisesRegex(
                RuntimeError, "^Git did not read the reviewed commit in time for a performance claim$"):
            claims.require(self.root, self.head, ["training"], listed)

    def test_a_name_is_taken_literally(self):
        # Git's pathspec magic and wildcards name no file here.
        for name in ("README.*", ":(glob)README.md", ":/README.md", "*"):
            self.refused("source.file " + repr(name) + " " + NO_FILE, file=name)

    def test_a_file_that_is_not_utf8_is_read_for_its_other_words(self):
        self.held(file="latin.txt", line=1, quote="it is 3x faster here.")
        self.refused("source.file 'latin.txt' " + MISSING, file="latin.txt", line=1, quote="Caf\xe9: it is 3x faster")

    def test_a_file_whose_lines_end_in_carriage_returns_alone_is_read_by_those_lines(self):
        # As the finder numbers them: read as one line, every claim on such a file would stand at line 1.
        (self.root / "cr.md").write_bytes(b"# x\r" + b"filler line\r" * 50 + b"The tail sentence is fast.\rmore\r")
        (self.root / "crlf.md").write_bytes(b"# y\r\n" + b"filler line\r\n" * 50 + b"The tail sentence is fast.\r\n")
        (self.root / "mixed.md").write_bytes(b"one\rstill one\ntwo: the tail sentence is fast.\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Line ends")
        head = self.git("rev-parse", "HEAD")
        for name in ("cr.md", "crlf.md"):
            with self.subTest(name=name):
                self.held(file=name, line=52, quote="The tail sentence is fast.", commit=head)
                self.refused("source.quote starts at line 52 of " + repr(name) + ", not within 5 lines of source.line 1",
                             file=name, line=1, quote="The tail sentence is fast.", commit=head)
        # A file that has line feeds ends its lines with those alone.
        self.assertEqual(claims.split_lines("one\rstill one\ntwo\r\n"), ["one\rstill one", "two\r", ""])
        self.assertEqual(claims.split_lines("one\rtwo\r"), ["one", "two", ""])
        self.assertEqual(claims.split_lines("no end"), ["no end"])

    def test_a_name_in_another_script_is_read_under_a_locale_that_knows_ascii_alone(self):
        (self.root / "docs" / "性能.md").write_text("吞吐量 throughput doubles here.\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A name in another script")
        head = self.git("rev-parse", "HEAD")
        self.held(file="docs/性能.md", line=1, quote="throughput doubles here.", commit=head)
        script = ("import sys\nfrom nanolize import performance_claims as claims\n"
                  "claim = {'id': 'c', 'source': {'file': 'docs/\\u6027\\u80fd.md', 'line': 1, 'quote': 'throughput doubles here.'},\n"
                  "         'kind': 'statement', 'measures': 'm', 'capability': 'training', 'device': 'cpu'}\n"
                  "claims.require(sys.argv[1], sys.argv[2], ['training'], claims.listed([claim]))\nprint('held')\n")
        import sys
        done = subprocess.run([sys.executable, "-X", "utf8=0", "-c", script, os.fsencode(self.root), head],
                              env={**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"},
                              capture_output=True)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, b"held"), done.stderr.decode("utf-8", "replace")[-600:])

    def test_a_file_beyond_the_size_that_is_read_is_refused_with_its_reason(self):
        with patch.object(claims, "MAX_SOURCE_BYTES", len(README.encode()) - 1):
            self.refused("source.file 'README.md' is larger than " + str(len(README.encode()) - 1)
                         + " bytes, which is more than is read for a quote")
        with patch.object(claims, "MAX_SOURCE_BYTES", len(README.encode())):
            self.held()

    def test_the_first_claim_that_does_not_hold_is_the_one_refused(self):
        listed = claims.listed([CLAIM, changed(id="second", capability="nothing"),
                                changed(id="third", source=source(file="MISSING.md"))])
        with self.assertRaisesRegex(ValueError, "^performance claim second: capability 'nothing' is no capability"):
            claims.require(self.root, self.head, ["training"], listed)

    def test_a_file_made_to_be_slow_to_search_is_not(self):
        # Openings of links and of targets that never close, on one line, and a quote that starts everywhere.
        text = "](" * 200_000 + " <" * 200_000 + " a" * 200_000
        (self.root / "slow.md").write_text(text + "\n")
        self.git("add", "slow.md")
        self.git("commit", "--quiet", "-m", "A long line")
        started = time.monotonic()
        self.held(file="slow.md", line=1, quote="a a a a a a a a a a", commit=self.git("rev-parse", "HEAD"))
        with self.assertRaises(ValueError):
            self.held(file="slow.md", line=1, quote="a b a b a b a b a b", commit=self.git("rev-parse", "HEAD"))
        self.assertLess(time.monotonic() - started, 30)


class NoteTests(unittest.TestCase):
    """What the selection page says of performance acceptance before a job is submitted."""
    def notes(self, value):
        return claims.review_notes(performance.normalize(value))

    def test_a_review_without_performance_acceptance_has_no_line(self):
        for value in (None, False, "off", {"enabled": False, "claims": [CLAIM]}):
            self.assertEqual(self.notes(value), [])

    def test_a_project_that_declares_nothing_is_said_to_be_measured_on_nothing(self):
        for value in (True, {"claims": []}, {"max_benchmarks": 5}):
            self.assertEqual(self.notes(value), [
                "Performance acceptance is on, and the project declares no performance (the list of its claims is "
                "empty): no benchmark is written and nothing is measured. The result will say that the project "
                "declares no performance, which is neither a pass nor a gap."])

    def test_each_claim_has_its_line_after_the_one_with_the_estimate(self):
        second = changed(id="loading", kind="benchmark", measures="Loading a batch", run=..., device="cpu",
                         claimed_gpus=..., source=source(file="tools/benchmark.py", line=69, quote="def benchmark_data"))
        self.assertEqual(self.notes({"claims": [CLAIM, second]}), [
            "Performance acceptance is on for what the project itself declares: the 2 claims listed below, at most 20 "
            "timed benchmarks, each allowed to be up to 20% slower than the original. Estimate: each timed benchmark "
            "file is run about 16 times while the contract is frozen and 9 to 15 times for each measured candidate. "
            "A claim is measured by the command claim it names, or by a benchmark a test designer writes for its "
            "capability where that is a selected leaf of the scope you submit with source of its own in a language a "
            "benchmark is designed for; a claim on any other capability is reported as not measured, with the reason. "
            "The list is shown here, not edited: for another list, tell the agent that started this review.",
            "Performance claim claim-1, a statement of the project (README.md, line 3): \"It trains much faster\". "
            "Measures: Training throughput of the reference model. The project runs it as: python tools/benchmark.py "
            "--task train. Device: GPU, measured with one GPU where the job's checks can get one (the project names 8 "
            "GPUs). Capability: training.",
            "Performance claim loading, a task of the project's own benchmark code (tools/benchmark.py, line 69): "
            "\"def benchmark_data\". Measures: Loading a batch. Device: CPU. Capability: training."])

    def test_a_claims_line_names_its_capability_by_its_label_where_the_plan_has_one(self):
        settings = performance.normalize({"claims": [CLAIM, changed(id="other", capability="loading"),
                                                     changed(id="third", capability="plain")]})
        plan = {"capabilities": [{"id": "training", "label": "Training loop"}, {"id": "loading", "label": "loading"},
                                 {"id": "plain"}]}
        self.assertEqual(claims.labels(plan), {"training": "Training loop", "loading": "loading", "plain": None})
        lines = claims.review_notes(settings, claims.labels(plan))
        self.assertEqual([line.rsplit(". ", 1)[1] for line in lines[1:]],
                         ["Capability: Training loop (training).", "Capability: loading.", "Capability: plain."])
        self.assertEqual(claims.review_notes(settings, None)[1:], claims.review_notes(settings)[1:])

    def test_the_estimate_follows_the_owners_numbers(self):
        (first, _) = self.notes({"claims": [changed(claimed_gpus=1)], "repetitions": 3, "tolerance_percent": 7.5,
                                 "max_benchmarks": 4})
        self.assertIn("the one claim listed below, at most 4 timed benchmarks, each allowed to be up to 7.5% slower than "
                      "the original. Estimate: each timed benchmark file is run about 10 times while the contract is "
                      "frozen and 9 times for each measured candidate.", first)
        (_, line) = self.notes({"claims": [changed(claimed_gpus=1, run=...)], "repetitions": 15})
        self.assertTrue(line.endswith("Device: GPU, measured with one GPU where the job's checks can get one (the "
                                      "project names 1 GPU). Capability: training."))
        self.assertIn("run about 46 times while the contract is frozen and 9 to 45 times",
                      self.notes({"claims": [CLAIM], "repetitions": 15})[0])

    def test_under_the_scope_of_the_leaves_the_line_says_so_and_names_no_claim(self):
        self.assertEqual(self.notes({"scope": "leaves", "claims": [CLAIM], "tolerance_percent": 30}), [
            'Performance acceptance is on for every selected leaf (scope "leaves"): the test designers write benchmarks '
            "for each selected leaf that has source of its own in a language a benchmark is designed for, and a "
            "candidate may be up to 30% slower than the "
            "original on each. What the project itself declares about its performance is not the scope here."])
        # A job that was submitted before a setting had a scope measured its leaves.
        self.assertTrue(claims.review_notes({"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2})[0]
                        .startswith('Performance acceptance is on for every selected leaf (scope "leaves")'))


    def test_the_manifests_benchmark_commands_have_a_line_each_without_their_command_or_sentence(self):
        # The project's own benchmark commands (performance_commands), which the manifest declares: listed after the
        # claims under either scope, and a review that has them never says that the project declares no performance.
        from nanolize import performance_commands
        declared = performance_commands.listed([
            {"id": "text-speed", "measures": "Tokens per second of the text benchmark.",
             "argv": ["python", "bench.py", "--weights", "/data/private/weights"], "scripts": ["bench.py"],
             "numbers": [{"name": "tokens_per_second", "regex": "([0-9.]+) tok/s", "direction": "higher", "tolerance_percent": 5}],
             "memory": {"regex": "peak ([0-9.]+)"}},
            {"id": "cpu-parse", "measures": "Rows parsed per second.", "argv": ["python", "parse.py"], "scripts": ["parse.py"],
             "gpus": 0, "repeats": 5, "timeout": 90,
             "numbers": [{"name": "rows_per_second", "json": "rows_per_second", "direction": "higher"}]}])
        lines = claims.review_notes(performance.normalize({"tolerance_percent": 30}), None, declared)
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[0], "Performance acceptance is on for the project's own benchmark commands listed below. The "
                                   "list of the claims of its documents is empty, so no benchmark is written by a test designer.")
        self.assertTrue(lines[1].startswith("Performance acceptance measures the project's own benchmark commands: the 2 "
                                            "command claims listed below."))
        self.assertEqual(lines[2:], [
            "Performance command text-speed: tokens_per_second (higher is better, up to 5% worse allowed), peak memory "
            "(lower is better, up to 30% worse allowed). Runs: 3 on each side, with 1 GPU on one node, at most 600 s each.",
            "Performance command cpu-parse: rows_per_second (higher is better, up to 30% worse allowed). Runs: 5 on each "
            "side, without a GPU, at most 90 s each."])
        self.assertFalse([word for word in ("/data/private", "bench.py", "Tokens per second", "tok/s") if word in " ".join(lines)])
        # After the claims of the documents where there are some, and after the one line of a job that measures its leaves.
        with_claims = claims.review_notes(performance.normalize({"claims": [CLAIM]}), None, declared)
        self.assertEqual((len(with_claims), with_claims[2:]), (5, lines[1:2] + [lines[2].replace("30%", "20%"),
                                                                              lines[3].replace("30%", "20%")]))
        leaves = claims.review_notes(performance.normalize({"scope": "leaves"}), None, declared)
        self.assertEqual((len(leaves), leaves[0][:53], leaves[1:]), (4, "Performance acceptance is on for every selected leaf ",
                                                                      [lines[1], lines[2].replace("30%", "20%"),
                                                                       lines[3].replace("30%", "20%")]))
        # A review without the setting says nothing of them, and one without command claims says what it said.
        self.assertEqual(claims.review_notes(None, None, declared), [])
        self.assertEqual(claims.review_notes(performance.normalize(True), None, []), self.notes(True))


class SkillTests(unittest.TestCase):
    """The run skill's step for the claims says what the tools hold a list to: a host that follows the
    step is not refused for a bound the step did not name."""
    ROOT = Path(__file__).resolve().parents[1]
    WORDS = {2: "two", 5: "five", 10: "ten"}

    def setUp(self):
        # The step is short: it names the page that holds the rules of a list of claims (the detail is needed only
        # with performance acceptance on, and the skill is read in every run). The step and that page are read here.
        skill = (self.ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text(encoding="utf-8")
        start = skill.index("10. **What the project declares about its performance**")
        step = skill[start:skill.index("Finish with `status=\"done\"`", start)]
        self.assertIn("[the project's performance claims](references/performance-claims.md)", step)
        page = self.ROOT / "skills" / "nanolize-run" / "references" / "performance-claims.md"
        self.step = " ".join((step + page.read_text(encoding="utf-8")).split())

    def test_the_step_names_the_bounds_the_tools_enforce(self):
        for said in (f"`a-z`, `0-9` and `-`, at most {claims.MAX_ID} characters, not starting with `-`",
                     f"{self.WORDS[claims.MIN_QUOTE]} letters or digits at least, {claims.MAX_QUOTE} characters at most",
                     f"A short line is quoted whole (\"2x faster.\", a row of a table, a `def` line: "
                     f"{self.WORDS[claims.MIN_LINE_QUOTE]} letters or digits are then enough)",
                     "take in the words before or after it, also over the end of the line",
                     f"within {self.WORDS[claims.LINE_TOLERANCE]} lines of its line",
                     f"`\"measures\"`: one sentence, at most {claims.MAX_MEASURES} characters",
                     f"`\"run\"`: how the project itself runs it, at most {claims.MAX_RUN} characters",
                     f"the review refuses a list with more claims than `max_claims` ({performance.MAX_CLAIMS})",
                     "Only what marks an emphasis (stars, backquotes, an underscore at the edge of a word) or a link (its "
                     "brackets and its target) may be left out, all of it or none",
                     "pass a higher `max_claims` only where the user asked for more claims than that"):
            with self.subTest(said=said):
                self.assertIn(said, self.step)
        # And the tools refuse exactly there.
        with self.assertRaisesRegex(ValueError, "^performance claim #1: id must be 1 to 40 of the characters"):
            claims.listed([changed(id="readme-negligible-overhead-skipped-displays")])  # 43 characters
        self.assertEqual(len(claims.listed([changed(id="x" * claims.MAX_ID)])), 1)

    def test_the_step_says_what_one_claim_is_and_what_is_none(self):
        for said in ("*The same operation is one claim, however many places time it*",
                     "in several files (a README sentence, a benchmark task, an example, a test)",
                     "with another amount of work or other data",
                     "a parameter of a benchmark function that sets a size, a count, a number of repetitions or the input "
                     "it runs on",
                     "on the processor and, where the code finds one, on a GPU",
                     "through another script or command that reaches the same code",
                     "A function that a benchmark task calls to do its timing is part of that task.",
                     "is never the place the claim cites, and is never a workload of its own",
                     "Two operations are different only where the project itself keeps them apart",
                     "*A statement goes into the claim of the benchmark task that measures it.*",
                     "where the documents give the statement no way of measuring of its own",
                     "So is a statement that no benchmark code measures",
                     "A sentence and the page of the repository it links to are one claim, sourced at the sentence",
                     "One sentence may back two claims when it states two operations",
                     "*Benchmark code with more than five tasks gives one claim for each capability it measures, not one "
                     "for each task.*",
                     "Up to five: one claim for each task.",
                     "group the tasks by the leaf of the map whose code does the timed work, and write one claim for each "
                     "such leaf",
                     "quote the line that defines the first task its `\"measures\"` names",
                     "names the two or three tasks that stand for the leaf, or all of them where it has no more: the ones "
                     "the documents single out in words or with figures, else the most general ones",
                     "a parameter is no task, nor is a task that runs no code of this project",
                     "nor is a performance test that asserts a bound: it passes or fails, so it stays a behavior check, "
                     "whatever its file is named and whichever target runs it",
                     "a task that times an operation does not measure what a sentence states of its memory",
                     "a warning that something is slow or not optimized, and advice to use one thing instead of another "
                     "for speed: they declare no performance to keep",
                     "Benchmark code is code that a benchmark runner or a command of the project runs in order to measure",
                     "It is benchmark code wherever it lies, also below the tests.",
                     "A timing helper inside an ordinary test is not",
                     "A sentence that only tells how a figure is measured, or how to time something, states nothing and "
                     "is no statement",
                     "it needs no number",
                     "a candidate that is not about the speed or the memory of this project's code at all",
                     "unless the project measures that with benchmark code of its own",
                     "`\"device\"`: the device the project's own measurement runs on, as the project runs it: what its "
                     "default configuration or arguments, its command or the documents name.",
                     "a script that runs on the configuration's device, a GPU by default; a task that asks for "
                     "`--num-gpus 1`; a statement whose figures are for GPUs",
                     "`\"cpu\"` when it runs on the processor (a data loader is `\"cpu\"` also where a multi-GPU script "
                     "starts it), and where nothing says.",
                     "Where the same work is timed on both, on the processor and, when the code finds one, on a GPU: the "
                     "one whose figure the documents report, else `\"cpu\"`.",
                     "a task that runs no code of this project",
                     "rules for contributors",
                     "the documentation of a parameter or of a method that says what it costs or saves (also its order "
                     "of growth, `O(log n)`)",
                     "and the sentences above or under it that explain its columns",
                     "Documentation that is written as docstrings is not looked at",
                     "a project rarely has more than a handful"):
            with self.subTest(said=said):
                self.assertIn(said, self.step)

    def test_the_three_rules_of_the_step_are_those_the_refusal_of_a_long_list_names(self):
        rules = ("*The same operation is one claim, however many places time it*",
                 "*A statement goes into the claim of the benchmark task that measures it.*",
                 "*Benchmark code with more than five tasks gives one claim for each capability it measures, not one for "
                 "each task.*")
        self.assertEqual([self.step.index(rule) for rule in rules], sorted(self.step.index(rule) for rule in rules))
        self.assertEqual([f"{number}. {rule}" in self.step for number, rule in enumerate(rules, 1)], [True] * 3)
        self.assertIn("Such a list has a claim for each place (rule 1), a statement beside the task that measures it (rule 2) "
                      "or a claim for each task of a large suite (rule 3), or it lists what is no claim", self.step)
        with self.assertRaises(ValueError) as caught:
            performance.normalize({"claims": [changed(id=f"c-{number}") for number in range(performance.MAX_CLAIMS + 1)]})
        refusal = str(caught.exception)
        named = ("put the places that time one operation into one claim",
                 "a statement into the claim of the benchmark task that measures it",
                 "where the project's benchmark code has more than five tasks, write one claim for each capability it measures")
        self.assertEqual([refusal.index(words) for words in named], sorted(refusal.index(words) for words in named))

    def test_the_step_says_what_to_do_with_a_list_that_is_cut(self):
        from nanolize import performance_discovery
        for said in ("`complete` false with a warning that names a file",
                     "read that file yourself, to its end, for what the list leaves out",
                     "Only where the warning adds that those left out stand in blocks of code or of example output was "
                     "nothing of the file's prose cut.",
                     f"\"At most {performance_discovery.MAX_OF_KIND['statement']} statement candidates are listed: the list "
                     "ends in docs/api.rst, with 17 of its 33, and holds nothing of the 2 files after it (...)\"",
                     "read that file and the files the warning names yourself",
                     "name a new file in a directory outside that repository instead",
                     "\"N links were not followed\" asks nothing of you"):
            with self.subTest(said=said):
                self.assertIn(said, self.step)
        # The finder's own words, which the step quotes.
        self.assertEqual(performance_discovery.EXAMPLE, " (in a block of code or of example output)")
        self.assertEqual((performance_discovery._sits("tests/test_x.py"), performance_discovery._sits("examples/x.py"),
                          performance_discovery._sits("tests/test_x.py", named="docs/development.rst")),
                         (" (in a test file)", " (in an example)", " (named in docs/development.rst)"))
        for said in ("\"(in a test file)\" and \"(in an example)\" for those helpers", "\"(named in <file>)\"",
                     "(\"named in docs/development.rst\")"):
            with self.subTest(said=said):
                self.assertIn(said, self.step)

    def test_the_steps_example_of_a_claim_is_one_the_tools_take(self):
        import json
        start = self.step.index('{"id": "trains-faster"')
        example = json.loads(self.step[start:self.step.index("}", self.step.index('"claimed_gpus"', start)) + 1])
        self.assertEqual(list(example), ["id", "kind", "source", "measures", "run", "capability", "device", "claimed_gpus"])
        (kept,) = claims.listed([example])
        self.assertEqual(set(kept), set(claims.FIELDS) - {"command"})  # the one field the example leaves to its own paragraph
        self.assertIn("- `\"command\"`: the id of a command claim of the manifest", self.step)
        self.assertEqual((kept["kind"], kept["source"]["line"], kept["claimed_gpus"]), ("statement", 21, 8))

    def test_the_step_says_which_capability_a_claim_names(self):
        for said in ("the id of the leaf of the map whose code does the timed work",
                     "Not the benchmark script or the tool that calls it, nor the capability that tool belongs to, not a "
                     "launcher on the way to it, not the package that only re-exports it, not a helper below it, and never "
                     "a branch that only groups leaves.",
                     "name the one the workload enters first",
                     "two claims may name the same leaf",
                     "It is the leaf of the code that is timed, never that of the code that does the timing: where the "
                     "helper a benchmark task calls to time something lives inside the package and is a leaf of its own (a "
                     "class of `benchmark_*` methods beside the data loader), the claim names the leaf of what it times, "
                     "the loader.",
                     "Write the id of the leaf of the timed operation all the same where that leaf can have no benchmark: "
                     "do not move the claim to another capability to have it measured.",
                     "the language of the source files that leaf alone owns decides which benchmark generator is asked, "
                     "whatever else the selection holds",
                     "Where no capability of the map owns the timed operation's code",
                     "For a benchmark task quote the line that defines it"):
            with self.subTest(said=said):
                self.assertIn(said, self.step)

    def test_a_workload_on_a_gpu_is_a_claim_for_the_designers_and_the_step_says_what_then_decides(self):
        # Step 10 and the page on what a host writes say which measurement of the project the manifest declares as
        # a command claim: one no designer can hold. They name the designers' own limits (the designers'
        # instructions), and a workload that runs on a GPU is within them: the job gives a claim whose device is gpu
        # to a designer and measures its file with one GPU. So neither text sends a script to a command because no
        # designer could hold it. The step says what such a claim then decides, and what a command beside it does.
        from nanolize import leaf_test_design, prompts
        owned = " ".join((self.ROOT / "skills" / "nanolize-run" / "references" / "owner-checks.md").read_text(
            encoding="utf-8").split())
        for said in ("The designers write a claim's benchmark as a small workload without downloaded weights or data, on "
                     "the processor or, for a claim whose `device` is `gpu`, on one GPU, and the job times its calls.",
                     "So a workload a designer can shrink to that stays a claim of the list, also where the project's own "
                     "script runs it on a GPU.",
                     # The complement of the sentence before it: before, "where the project's own measurement needs
                     # ... data" also held of a workload a designer can shrink, whose own script loads a data set.
                     "No designer can hold a claim of which no such workload can be written: what is measured itself "
                     "needs model weights or data the tree does not hold (a speed test of a trained model), cannot run "
                     "with one GPU, or is a figure that the time of a call does not give (peak memory). Declare it in "
                     "the manifest instead, under "
                     "`performance_commands`, before the plan of step 5"):
            with self.subTest(said=said):
                self.assertIn(said, self.step)
        # The page says when a command claim is needed by pointing to the step, which says it once, and keeps the
        # one thing a host that opens the page for the fields must not conclude from its example.
        for said in ("Needed, with `performance=on`, for a measurement of the project's own that step 10 of stage 01 "
                     "sends here: one of which no designer can write a small workload (a speed test of a trained model, "
                     "an evaluation of one that prints tokens or frames per second, peak memory)",
                     "A workload on a GPU that a designer can write small is a claim of the review's list, with `device` "
                     "`gpu` ([the project's performance claims](performance-claims.md)). A command claim is no check, "
                     "and it is declared before the plan that is reviewed."):
            with self.subTest(said=said):
                self.assertIn(said, owned)
        self.assertNotIn("The test designers cannot hold such a claim", owned)
        for text in (self.step, owned):
            self.assertNotIn("processor benchmarks", text)
            self.assertNotIn("that runs on a GPU or needs", text)
        # The limits are the ones the designers are given, and a gpu claim is none of them.
        designers = " ".join(prompts.text("test_designer.performance.declared").split())
        for said in ("no network, no downloaded weights or data (build small models and inputs in setup_<name>)",
                     "The functions of a claim whose device is gpu run their workload on the one GPU the harness gives the "
                     "file",
                     "it needs the network, data or weights the tree does not hold, or code that cannot run on fewer than "
                     "several GPUs",
                     "is no reason to decline a gpu claim"):
            with self.subTest(said=said):
                self.assertIn(said, designers)
        # What such a claim then decides is said too. A designed benchmark is a criterion only where the slowed
        # leaf slows it, and the slowdown spends the processor time of the leaf's functions, which the time a
        # device takes is no part of: such a benchmark is measured and decides nothing, and the project's own
        # script as a command claim decides. (Before, the step said that a workload on a GPU stays a claim and
        # nothing of what it decides; the designers are told, and the module of the command claims gives it as
        # the reason they exist.)
        self.assertIn("A claim whose `device` is `gpu` is measured by its designer's benchmark, which is a criterion "
                      "only where slowing the leaf's processor time slows the workload: where the time is the device's "
                      "it is measured and decides nothing, and the project's own script as a command claim, which can "
                      "stand beside the claim of the list, is what makes that figure a criterion.", self.step)
        # The page names that second kind of measurement beside the one no designer can hold.
        self.assertIn("peak memory), or one whose designed benchmark is measured and decides nothing. A workload on a GPU",
                      owned)
        # A slower candidate is delivered with a gap, never refused: "criterion" is the step's word for what decides.
        from nanolize import performance_evidence
        self.assertEqual(performance_evidence.GAP, "performance_not_preserved")
        from nanolize import leaf_test_validity, performance_commands
        self.assertIn('_nanolize_clock = getattr(_nanolize_time, "thread_time", None) or _nanolize_time.perf_counter',
                      leaf_test_validity._SLOW)
        # A benchmark that the slowed leaf left within the allowed difference is measured and no criterion; one it
        # slowed is. A command claim's number is a criterion by the steadiness of its repeats on the original,
        # slowed leaf or not.
        measured = {"status": "measured", "calls": 100,
                    "first": {"seconds": {"original": 0.003}, "noise_percent": 1.0, "allowed_percent": 10.0,
                              "widened": False, "slower_percent": 2.0, "clock": "wall"}}
        unmoved = performance._criterion(measured, None)
        self.assertEqual((unmoved["criterion"], unmoved["reason"]), (False, "slowdown_not_detected"))
        slowed = {**measured, "first": {**measured["first"], "slower_percent": 95.0}}
        self.assertIs(performance._criterion(slowed, None)["criterion"], True)
        runs = [{"status": "passed", "numbers": {"ms": value}, "seconds": 1.0} for value in (3.0, 3.05, 2.98)]
        steady = performance_commands.frozen({"id": "speed", "numbers": [{"name": "ms", "max_spread_percent": 5}]},
                                             {"runs": {"original": runs}})
        self.assertIs(steady["numbers"][0]["criterion"], True)
        # (The functions that are made slower are named since the sentence says which they are: "they".)
        self.assertIn("made to take at least twice as long, by the processor time they use; one that does not is still "
                      "measured and reported with its claim, and decides nothing", designers)
        self.assertIn("the slowdown re-spends a function's processor time, which is blind to the time a GPU",
                      " ".join(performance_commands.__doc__.split()))
        # And the job does so: a designer session for the claim's leaf, and one GPU for its benchmark file.
        plan = {"capabilities": [{"id": "app", "parent": None, "files": []},
                                 {"id": "training", "parent": "app", "files": ["train.py"]}],
                "selection": {"kept": ["app", "training"]}, "manifest": {}}
        targets, given, unmeasured = leaf_test_design.claim_targets(plan, {}, claims.listed([CLAIM]), True)
        self.assertEqual((targets, [(item["id"], item["device"]) for item in given["training"]], unmeasured),
                         (["training"], [("claim-1", "gpu")], {}))
        template = {"argv": ["python", "-m", "pytest", "{test}"], "timeout": 300, "env": {}}
        self.assertEqual(performance.benchmark_check(template, ["python"], "bench", "training", "designed/bench_train.py",
                                                     "gpu")["gpus"], 1)

    def test_the_qos_of_the_gpu_partition_is_left_out_where_it_is_the_jobs_own(self):
        # Step 9 of the same stage, for the batches of a claim whose device is gpu: such a batch takes the job's
        # QOS where none is named for the partition (check_executor), so a QOS that is the job's own is not passed.
        skill = " ".join((self.ROOT / "skills" / "nanolize-run" / "references" / "scheduler.md").read_text(
            encoding="utf-8").split())  # the page step 9 names for how the values are found
        self.assertIn("leave `gpu_qos` out where the site needs no QOS, and where the QOS for the GPU partition, found or "
                      "given by the user, is the job's own, the one settled above: the batches of that partition take the "
                      "job's QOS then.", skill)

    def test_one_sentence_may_back_two_claims(self):
        both = [changed(id="console", capability="training"), changed(id="gui", capability="loading")]
        self.assertEqual([claim["source"] for claim in performance.normalize({"claims": both})["claims"]],
                         [CLAIM["source"], CLAIM["source"]])


if __name__ == "__main__":
    unittest.main()
