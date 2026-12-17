# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command claims whose command is a program the project builds (performance_commands: ``build``,
``files``, ``{env:NAME}``, ``{cpus}``, ``capabilities``).

A small C project stands for the compiled project: a library, a benchmark program that prints a
figure the library decides, and the project's own build script. Without a build the built binary
is not in an export and the claim is not started (what main did, kept as the control); with one,
each side is built in its own tree before its runs, a candidate is built with the original's
benchmark source, a candidate that does not compile says where, and an original that does not
compile is not measured. The tests that compile skip themselves where there is no C compiler.
"""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_performance_job as jobs
from nanolize import capabilities, execution as ex, performance, performance_commands as commands, verification_bundle

SETTINGS = {"tolerance_percent": 20, "repetitions": 3, "max_repairs": 2}
HEADER = "long kernel_cost(void);\n"
KERNEL = '#include "kernel.h"\nlong kernel_cost(void) { return %d; }\n'
BROKEN = '#include "kernel.h"\nlong kernel_cost(void) {\n  return 2000 +;\n}\n'  # the compiler's error is at line 3
# The project's benchmark program: its figure is what the library costs, so that no machine's load decides a test.
BENCH = ('#include <stdio.h>\n#include "../lib/kernel.h"\n'
         "int main(int argc, char **argv) {\n"
         '  printf("speed: %.1f rows/s\\n", 1000000.0 / kernel_cost());\n'
         '  for (int i = 1; i < argc; i++) printf("arg %d: %s\\n", i, argv[i]);\n'
         "  return 0;\n}\n")
CHEAT = '#include <stdio.h>\nint main(void) { printf("speed: 99999999.0 rows/s\\n"); return 0; }\n'
EXTRA = "int extra(void) { return 1; }\n"
# The project's own build: it needs a file under tools/, which a reduced edition does not hold.
OWN_BUILD = "mkdir -p build && cc -O1 -o build/bench bench/bench.c lib/kernel.c tools/extra.c\n"
# The verifier's build shell: the benchmark program from the original's benchmark source and the tree's library.
SHELL = "mkdir -p build && cc -O1 -o build/bench bench/bench.c lib/kernel.c\n"
COMPILER = shutil.which("cc") and shutil.which("sh") and shutil.which("mkdir")
# Where the compiler and the shell are, and nothing before them: a login shell's own linker must not be the one found.
TOOLS = os.pathsep.join(dict.fromkeys(
    [*(str(Path(shutil.which(name)).parent) for name in ("cc", "sh", "mkdir") if shutil.which(name)), "/usr/bin", "/bin"]))
BUILD = [{"argv": ["mkdir", "-p", "build"], "timeout": 60},
         {"argv": ["cc", "-O1", "-o", "build/bench", "bench/bench.c", "lib/kernel.c"], "timeout": 120}]


def claim(**more):
    return {"id": "kernel-speed", "measures": "Rows per second of the kernel benchmark.", "argv": ["build/bench"],
            "scripts": ["bench/bench.c"], "gpus": 0, "timeout": 60, "env": {"PATH": TOOLS},
            "numbers": [{"name": "rows_per_second", "regex": r"speed: ([0-9.]+) rows/s", "direction": "higher"}], **more}


def git(root, *arguments):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.com", *arguments],
                          check=True, capture_output=True, text=True).stdout.strip()


def run(numbers, status="passed", seconds=1.0, **more):
    return {"status": status, "exit_code": 0 if status == "passed" else 1, "seconds": seconds, "numbers": numbers,
            "missing": [name for name, figure in numbers.items() if figure is None], "output_truncated": False, **more}


class Project(unittest.TestCase):
    """The small C project, committed, with candidates on branches of it."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name).resolve() / "tree"
        for name, text in {"lib/kernel.h": HEADER, "lib/kernel.c": KERNEL % 2000, "bench/bench.c": BENCH,
                           "tools/extra.c": EXTRA, "build.sh": OWN_BUILD, ".gitignore": "build/\n"}.items():
            (cls.root / name).parent.mkdir(parents=True, exist_ok=True)
            (cls.root / name).write_text(text)
        git(cls.root, "init", "-q", ".")
        git(cls.root, "add", "-A")
        git(cls.root, "commit", "-q", "-m", "original")
        cls.head = git(cls.root, "rev-parse", "HEAD")

    @classmethod
    def commit(cls, branch, files, removed=(), base=None):
        """A commit on ``branch`` that changes ``files`` and is without the paths ``removed``; the checkout
        is left at the original."""
        git(cls.root, "checkout", "-q", "-b", branch, base or cls.head)
        try:
            for name in removed:
                git(cls.root, "rm", "-q", "-r", name)
            for name, text in files.items():
                (cls.root / name).parent.mkdir(parents=True, exist_ok=True)
                (cls.root / name).write_text(text)
            git(cls.root, "add", "-A")
            git(cls.root, "commit", "-q", "-m", branch)
            return git(cls.root, "rev-parse", "HEAD")
        finally:
            git(cls.root, "checkout", "-q", "-f", cls.head)

    def frozen(self, *claims, head=None, recipes=None):
        """The claims frozen on the original (or on ``head``): the manifest, the freeze's answer and the contract."""
        manifest = {"performance_commands": commands.listed(list(claims), self.root)}
        pending = commands.pending(manifest["performance_commands"], manifest, 20, self.root, recipes=recipes)
        found = commands.freeze(self.root, head or self.head, pending, SETTINGS, time.time() + 600)
        contract = performance.build_contract(self.root, SETTINGS, head or self.head, None, [], {}, 0.0, scope="declared",
                                              claims=[], commands=found["rows"], commands_place=found["place"])
        return manifest, found, contract

    def compare(self, manifest, contract, commit):
        config = {"performance": {**SETTINGS, "scope": "declared", "claims": []}, "manifest": manifest}
        return performance.compare(config, {}, contract, original={"root": self.root, "commit": self.head},
                                   candidate={"root": self.root, "commit": commit}, deadline=time.time() + 600)


class DeclarationTests(unittest.TestCase):
    """What a claim may say of its build, its own files, its placeholders and its capabilities."""

    def test_a_claim_keeps_its_build_its_files_and_its_capabilities_and_one_without_them_has_none_of_the_keys(self):
        plain, = commands.listed([claim()])
        self.assertEqual(sorted(plain), ["argv", "env", "gpus", "id", "measures", "numbers", "repeats", "scripts", "timeout"])
        kept, = commands.listed([claim(
            build=[{"argv": ["cmake", "-S", "shell", "-B", "build"]},
                   {"argv": ["cmake", "--build", "build", "-j", "{cpus}"], "timeout": 900, "env": {"CC": "gcc"},
                    "network": False}],
            files=[{"path": "shell/b.txt", "content": "b"}, {"path": "shell/CMakeLists.txt", "content": "project(x)\n"}],
            capabilities=["inference", "tokenizer"])])
        self.assertEqual(kept["build"], [
            {"argv": ["cmake", "-S", "shell", "-B", "build"], "timeout": commands.BUILD_TIMEOUT},  # a step's own default
            {"argv": ["cmake", "--build", "build", "-j", "{cpus}"], "timeout": 900, "env": {"CC": "gcc"}, "network": False}])
        self.assertEqual(kept["files"], [{"path": "shell/CMakeLists.txt", "content": "project(x)\n"},
                                         {"path": "shell/b.txt", "content": "b"}])  # by path
        self.assertEqual(kept["capabilities"], ["inference", "tokenizer"])
        self.assertEqual(kept["timeout"], 60)  # what one run may take, as before: no build's time is in it
        self.assertEqual(commands.listed([claim(build="prepare")])[0]["build"], "prepare")

    def test_what_is_no_build_no_file_and_no_capability_is_refused_with_the_claims_id_and_what_is_wrong(self):
        step, file = {"argv": ["make"]}, {"path": "shell/Makefile", "content": "all:\n"}
        for more, message in (
                ({"build": []}, "build must be .prepare. .* or a list of 1 to 4 steps"),
                ({"build": [step] * 5}, "a list of 1 to 4 steps"), ({"build": "make"}, "a list of 1 to 4 steps"),
                ({"build": ["make"]}, "build step #1 is an object {argv, timeout, env, network}"),
                ({"build": [{**step, "shell": True}]}, "build step #1 is an object"),
                ({"build": [step, {"argv": []}]}, "build step #2: argv must be a nonempty list"),
                ({"build": [{**step, "timeout": 0}]}, "build step #1: timeout must be a finite number"),
                ({"build": [{**step, "timeout": 10 ** 6}]}, "build step #1: timeout must be"),
                ({"build": [{**step, "env": {"A B": "1"}}]}, "build step #1: env must map"),
                ({"build": [{**step, "network": "yes"}]}, "build step #1: network must be true or false"),
                ({"build": [{"argv": ["make", "MODEL={env:MODEL}"]}]}, r"build step #1: argv names \{env:MODEL\}, and env has no MODEL"),
                ({"argv": ["build/bench", "-m", "{env:MODEL}"]}, r"argv names \{env:MODEL\}, and env has no MODEL"),
                ({"files": []}, "files must be a list of 1 to 8 files"), ({"files": [file] * 2}, "files must be a list"),
                ({"files": [{"path": "a", "content": "x"}] + [{"path": "f%d" % n, "content": ""} for n in range(8)]},
                 "files must be a list of 1 to 8"),
                ({"files": [{"path": "../x", "content": ""}]}, "files must be a list"),
                ({"files": [{"path": "/abs/x", "content": ""}]}, "files must be a list"),
                ({"files": [{"path": ".git/hooks/pre-commit", "content": ""}]}, "files must be a list"),
                ({"files": [{"path": "a", "content": b"x"}]}, "files must be a list"),
                ({"files": [{"path": "a", "content": "x", "mode": "755"}]}, "files must be a list"),
                ({"files": [{"path": "a", "content": "x" * (commands.MAX_FILE_BYTES + 1)}]}, "at most 65536 bytes"),
                ({"files": [{"path": "bench/bench.c", "content": "x"}]}, "files names bench/bench.c, which is one of the scripts"),
                ({"files": [{"path": "bench", "content": "x"}]}, "files names bench, which lies on the path of bench/bench.c"),
                ({"files": [{"path": "a", "content": "x"}, {"path": "a/b", "content": "x"}]}, "files names a, which lies on the path of a/b"),
                ({"capabilities": []}, "capabilities must list 1 to 64 distinct ids"),
                ({"capabilities": ["core", "core"]}, "capabilities must list"), ({"capabilities": "core"}, "capabilities must list"),
                ({"capabilities": ["not an id"]}, "capabilities must list")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, "Manifest performance_commands kernel-speed: .*" + message):
                commands.listed([claim(**more)])
        # A step's {env:NAME} may name the step's own environment, and the claim's.
        commands.listed([claim(env={"MODEL": "/data/m"}, argv=["build/bench", "{env:MODEL}"],
                               build=[{"argv": ["make", "CC={env:CC}", "M={env:MODEL}"], "env": {"CC": "gcc"}}])])

    def test_the_claims_of_one_manifest_are_measured_in_the_same_trees_so_a_path_holds_one_file_for_all(self):
        one = claim(files=[{"path": "shell/build.sh", "content": "one\n"}])
        commands.listed([one, {**one, "id": "second"}])  # the same file twice is one file
        with self.assertRaisesRegex(ValueError, "second: files names shell/build.sh, which another claim .* gives another content"):
            commands.listed([one, {**one, "id": "second", "files": [{"path": "shell/build.sh", "content": "two\n"}]}])
        with self.assertRaisesRegex(ValueError, r"kernel-speed: files names shell/build.sh, which another claim .* scripts \(shell/build.sh\)"):
            commands.listed([one, {**claim(), "id": "second", "scripts": ["shell/build.sh"]}])

    def test_a_file_of_the_verifiers_own_lies_at_no_path_the_original_holds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bench").mkdir()
            (root / "bench" / "bench.c").write_text(BENCH)
            (root / "build.sh").write_text(OWN_BUILD)
            (root / "docs").mkdir()
            (root / "linked").symlink_to(root / "docs")
            kept, = commands.listed([claim(files=[{"path": "nanolize-bench/build.sh", "content": SHELL}])], root)
            self.assertEqual(kept["files"][0]["path"], "nanolize-bench/build.sh")
            for name in ("build.sh", "docs", "build.sh/inner", "linked/build.sh", "linked"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "files names a path the original holds: " + name):
                    commands.listed([claim(files=[{"path": name, "content": SHELL}])], root)
            # A manifest that is read without its repository (a frozen one) names no directory to look in.
            self.assertEqual(len(commands.listed([claim(files=[{"path": "build.sh", "content": SHELL}])])), 1)

    def test_the_capabilities_a_claim_names_are_leaves_of_its_manifest(self):
        nodes = [{"id": "core"}, {"id": "inference", "parent": "core"}, {"id": "tokenizer", "parent": "core"}]
        commands.attributed(commands.listed([claim(capabilities=["inference", "tokenizer"]), {**claim(), "id": "plain"}]), nodes)
        for name in ("core", "sampling"):  # a capability above a leaf, and one the manifest has not
            with self.subTest(name=name), self.assertRaisesRegex(
                    ValueError, f"Manifest performance_commands kernel-speed: capabilities names {name}, which is no leaf"):
                commands.attributed(commands.listed([claim(capabilities=["inference", name])]), nodes)
        # The manifest's own check asks: a plan is not made of a claim that names what the manifest has not.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "pkg").mkdir()
            (root / "pkg" / "a.py").write_text("A = 1\n")
            (root / "bench.py").write_text("print('speed: 1 rows/s')\n")
            git(root, "init", "-q", ".")
            git(root, "add", "-A")
            git(root, "commit", "-q", "-m", "original")
            manifest = {"schema_version": 1, "name": "n", "goal": "g",
                        "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["pkg/a.py"]}],
                        "checks": [{"name": "c", "argv": ["true"], "capabilities": ["core"]}]}
            stated = {**claim(scripts=["bench.py"]), "capabilities": ["core"]}
            plan = capabilities.plan_capabilities(root, {**manifest, "performance_commands": [stated]})
            self.assertEqual(plan["manifest"]["performance_commands"][0]["capabilities"], ["core"])
            with self.assertRaisesRegex(ValueError, "capabilities names missing, which is no leaf capability"):
                capabilities.plan_capabilities(root, {**manifest, "performance_commands": [{**stated, "capabilities": ["missing"]}]})

    def test_the_reviews_page_says_that_a_claim_is_built_first_and_a_claim_without_a_build_reads_as_it_did(self):
        plain = ("Performance command kernel-speed: rows_per_second (higher is better, up to 20% worse allowed). Runs: 3 on each "
                 "side, without a GPU, at most 60 s each.")
        self.assertEqual(commands.review_notes(commands.listed([claim()]), 20)[1], plain)
        self.assertEqual(commands.review_notes(commands.listed([claim(build=BUILD)]), 20)[1], plain + " Each side is built "
                         "first, in its own tree, where it is measured: 2 steps, at most 180 s together.")
        self.assertEqual(commands.review_notes(commands.listed([claim(build="prepare")]), 20)[1], plain + " Each side is "
                         "built first, in its own tree, where it is measured: by the job's preparation recipes.")


class PageTests(unittest.TestCase):
    """What a host is told: the page on what a host writes shows a claim with a build that the code takes."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_pages_example_of_a_built_benchmark_is_one_the_code_takes_and_the_skill_names_the_fields(self):
        import re
        page = (self.ROOT / "skills" / "nanolize-run" / "references" / "owner-checks.md").read_text(encoding="utf-8")
        section = page[page.index("## A benchmark program that is built"):]
        section = section[:section.index("\n## ", 1)]
        block, = re.findall(r"\n\n((?:    .+\n)+)", section)
        declared = json.loads("{" + "\n".join(line[4:] for line in block.splitlines()) + "}")
        kept, = commands.listed(declared[commands.FIELD])
        self.assertEqual((kept["id"], [step["timeout"] for step in kept["build"]], kept["files"][0]["path"], kept["capabilities"],
                          kept["repeats"], kept["gpus"], kept["cpus"], kept["timeout"]),
                         ("llama-bench-cpu", [300, 900], "nanolize-bench/CMakeLists.txt", ["llama-inference"], 5, 0, 8, 120))
        self.assertIn("{env:MODEL}", kept["argv"])
        self.assertIn("{cpus}", kept["argv"])
        self.assertTrue(kept["env"]["MODEL"].startswith(declared["asset_directories"][0] + "/"))  # the model is an asset
        self.assertFalse([word for word in kept["argv"] if word.startswith("/")])  # no path of this machine in the command
        # The build shell the example carries is on the page, and builds from the original's two sources.
        shell = section[section.index("```cmake\n") + 9:section.index("\n```", section.index("```cmake\n"))]
        self.assertEqual(len(shell.splitlines()), 12)
        for script in kept["scripts"]:
            self.assertIn("../" + script, shell)
        said = " ".join(section.split())
        for words in ("`build` is one to four steps `{argv, timeout, env, network}`", "at most 8, 64 KiB each",
                      "600 seconds unless named, 3600 at most", "`build_failed_on_original`", "`build_failed`",
                      '`"build": "prepare"` takes the review\'s `prepare_checks` as the steps'):
            self.assertIn(words, said)
        self.assertEqual((commands.MAX_BUILD_STEPS, commands.MAX_FILES, commands.MAX_FILE_BYTES, commands.BUILD_TIMEOUT,
                          commands.core.MAX_CHECK_TIMEOUT), (4, 8, 64 * 1024, 600, 3600))
        skill = " ".join((self.ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text(encoding="utf-8").split())
        for words in ("A command that is a program the project builds also says how it is built, or the program is in no "
                      "export and the claim ends `not_started`: `build`", "`{env:NAME}` for a path the program takes as an "
                      "argument and `{cpus}` for its threads", "leaves the claim `build_failed_on_original`"):
            self.assertIn(words, skill)


class PlaceholderTests(unittest.TestCase):
    """``{env:NAME}`` and ``{cpus}`` are replaced when a process is started, and nowhere else."""

    def test_a_placeholder_is_replaced_by_the_environments_value_and_the_processors_of_the_run(self):
        env = {"MODEL": "/data/models/small.gguf", "N": "3"}
        self.assertEqual(commands.stated(["bench", "-m", "{env:MODEL}", "--model={env:MODEL}", "-t", "{cpus}", "-j{cpus}",
                                          "{env:N}{env:N}", "{env:OTHER}", "{cpu}", "{env:}", "plain"], env, 8),
                         ["bench", "-m", "/data/models/small.gguf", "--model=/data/models/small.gguf", "-t", "8", "-j8",
                          "33", "{env:OTHER}", "{cpu}", "{env:}", "plain"])
        # A value is put in as it is: what it holds is not read for a placeholder again.
        self.assertEqual(commands.stated(["{env:A}"], {"A": "{cpus}{env:A}"}, 4), ["{cpus}{env:A}"])

    def test_the_contracts_check_keeps_the_placeholder_and_the_run_is_started_with_the_value(self):
        kept, = commands.listed([claim(argv=["build/bench", "-m", "{env:MODEL}", "-t", "{cpus}"],
                                       env={"MODEL": "/data/models/small.gguf"})])
        row, = commands.pending([kept], {}, 20)
        self.assertEqual(row["check"]["argv"], ["build/bench", "-m", "{env:MODEL}", "-t", "{cpus}"])
        started = []

        def process(tree, check, **more):
            started.append(check["argv"])
            return {"name": check["name"], "status": "passed", "exit_code": 0, "stdout": "speed: 5.0 rows/s\n", "stderr": "",
                    "duration_seconds": 0.1}
        with patch.object(commands.core, "_run_process", process), patch.object(commands, "cores", return_value=6):
            found = commands._run(Path("."), kept, row["check"])
        self.assertEqual(started, [["build/bench", "-m", "/data/models/small.gguf", "-t", "6"]])
        self.assertEqual(found["numbers"], {"rows_per_second": 5.0})
        self.assertEqual(row["check"]["argv"][2], "{env:MODEL}")  # the contract's check is as it was

    def test_a_step_of_a_build_is_started_with_the_values_of_its_placeholders_and_a_recipe_with_its_tree(self):
        started = []

        def process(tree, check, **more):
            started.append((check["argv"], {key: check["env"][key] for key in ("CC", "OUT") if key in check.get("env", {})}))
            return {"name": check["name"], "status": "passed", "exit_code": 0, "stdout": "", "stderr": "", "duration_seconds": 0.1}
        kept, = commands.listed([claim(env={"MODEL": "/data/small.gguf"}, build=[
            {"argv": ["make", "-j", "{cpus}", "M={env:MODEL}", "CC={env:CC}", "{worktree}"], "env": {"CC": "gcc"}}])])
        item = commands.asked(commands.pending([kept], {}, 20)[0], True)
        with patch.object(commands.core, "_run_process", process), patch.object(commands, "cores", return_value=6):
            built = commands._built(Path("/tree"), item, "original", None, time.monotonic() + 60, {})
            # A step of the claim's own: its placeholders, and nothing of a recipe's.
            self.assertEqual((built["status"], started), ("built", [(["make", "-j", "6", "M=/data/small.gguf", "CC=gcc", "{worktree}"],
                                                                      {"CC": "gcc"})]))
            # A recipe is started as the job's preparation starts it, with the side's tree for {worktree}.
            started.clear()
            recipes = [{"name": "r", "argv": ["make", "-C", "{worktree}", "-j", "{cpus}"], "compare": "exit", "timeout": 30,
                        "env": {"OUT": "{worktree}/out"}}]
            prepared = commands.asked(commands.pending(commands.listed([claim(build="prepare")]), {}, 20, recipes=recipes)[0], True)
            commands._built(Path("/tree"), prepared, "original", None, time.monotonic() + 60, {})
            self.assertEqual(started, [(["make", "-C", "/tree", "-j", "{cpus}"], {"OUT": "/tree/out"})])

    def test_a_bundle_states_the_steps_of_a_build_without_this_host(self):
        manifest = {"checks": [{"name": "c", "argv": ["true"]}], "performance_commands": commands.listed([claim(
            argv=["build/bench", "-m", "{env:MODEL}"], env={"MODEL": "/data/models/small.gguf"},
            build=[{"argv": ["cmake", "-S", "shell", "-B", "build"], "env": {"CC": "/opt/gcc/bin/gcc"}},
                   {"argv": ["cmake", "--build", "build", "-j", "{cpus}"]}])])}
        withheld = []
        stated, _ = verification_bundle._stated_manifest({"manifest": manifest}, Path("/repo"), None, withheld)
        told, = stated["performance_commands"]
        self.assertEqual(told["argv"], ["build/bench", "-m", "{env:MODEL}"])  # the placeholder, never the path
        self.assertEqual(told["env"], {"MODEL": verification_bundle.WITHHELD})
        self.assertEqual(told["build"], [
            {"argv": ["cmake", "-S", "shell", "-B", "build"], "timeout": 600, "env": {"CC": verification_bundle.WITHHELD}},
            {"argv": ["cmake", "--build", "build", "-j", "{cpus}"], "timeout": 600}])
        self.assertEqual(withheld, ["plan.manifest.performance_commands[0].env.MODEL",
                                    "plan.manifest.performance_commands[0].build[0].env.CC"])
        self.assertNotIn("/data/models", str(stated))
        self.assertNotIn("/opt/gcc", str(stated))
        # A step that names a program of this host by its path is refused, as a check's command is.
        manifest["performance_commands"] = commands.listed([claim(build=[{"argv": ["/opt/cmake/bin/cmake", "--build", "build"]}])])
        with self.assertRaisesRegex(ValueError, "Portable checks need a PATH executable"):
            verification_bundle._stated_manifest({"manifest": manifest}, Path("/repo"), None, [])


class RowTests(unittest.TestCase):
    """What a contract's row, a batch's request and a record say of a build (pure functions on given builds)."""

    BUILT = {"status": "built", "seconds": 12.5, "steps": [{"status": "passed", "exit_code": 0, "seconds": 0.5},
                                                           {"status": "passed", "exit_code": 0, "seconds": 12.0}]}
    FAILED = {"status": "failed", "seconds": 3.0, "steps": [{"status": "passed", "exit_code": 0, "seconds": 0.5},
                                                            {"status": "failed", "exit_code": 1, "seconds": 2.5}],
              "step": 2, "exit_code": 1, "output_tail": {"stdout": "", "stderr": "lib/kernel.c:3:16: error: expected\n"},
              "places": [{"file": "lib/kernel.c", "line": 3, "word": "error", "sha256": "a" * 64},
                         {"file": "bench/bench.c", "line": 4, "word": "error", "benchmark": True}]}

    def row(self, **more):
        row, = commands.pending(commands.listed([claim(build=BUILD, **more)]), {}, 20)
        return row

    def test_the_steps_of_a_build_are_checks_with_the_claims_environment_and_the_network_of_a_recipe(self):
        kept, = commands.listed([claim(env={"MODEL": "/m", "PATH": TOOLS}, env_allowlist=["HOME", "PATH"], sandbox="none", build=[
            {"argv": ["cmake", "-B", "build"], "env": {"CC": "gcc", "MODEL": "/other"}},
            {"argv": ["cmake", "--build", "build"], "timeout": 900, "network": False}])])
        manifest = {"asset_directories": ["/data/weights"], "cache_directories": ["/data/ccache"]}
        first, second = commands.steps(kept, manifest)
        self.assertEqual(first, {"name": "performance-build-kernel-speed-1", "argv": ["cmake", "-B", "build"], "compare": "exit",
                                 "timeout": 600, "env_allowlist": ["HOME", "PATH"],
                                 "env": {"MODEL": "/other", "PATH": TOOLS, "CC": "gcc", **performance.HIDDEN_DEVICES},
                                 "network": True, "sandbox": "none", "assets": ["/data/weights"], "caches": ["/data/ccache"]})
        self.assertEqual((second["name"], second["timeout"], second["network"], second["env"]["MODEL"]),
                         ("performance-build-kernel-speed-2", 900, False, "/m"))
        self.assertEqual(commands.steps(commands.listed([claim()])[0]), [])  # a claim without a build has no step
        on_gpu, = commands.steps(commands.listed([claim(gpus=2, build=[{"argv": ["make"]}])])[0])
        self.assertEqual((on_gpu["gpus"], "CUDA_VISIBLE_DEVICES" in on_gpu["env"]), (2, False))
        # The job's preparation recipes as the steps: each as the preparation runs it, under the build's name.
        recipes = [{"name": "prepare-ext", "argv": ["{python}", "setup.py", "build_ext", "--build-lib", "{worktree}"],
                    "compare": "exit", "timeout": 300, "inputs": ["setup.py"], "env": {"OUT": "{worktree}/out"}},
                   {"name": "offline", "argv": ["make"], "compare": "exit", "timeout": 30, "network": False}]
        prepared, = commands.listed([claim(build="prepare")])
        self.assertIsNone(commands.steps(prepared, manifest))  # a job without recipes has nothing to build with
        made = commands.steps(prepared, manifest, recipes)
        self.assertEqual([(step["name"], step["argv"][0], step["timeout"], step["network"], step.get("inputs"), step["assets"])
                          for step in made],
                         [("performance-build-kernel-speed-1", "{python}", 300, True, None, ["/data/weights"]),
                          ("performance-build-kernel-speed-2", "make", 30, False, None, ["/data/weights"])])

    def test_a_row_keeps_the_steps_the_files_with_their_digests_and_the_capabilities_and_a_plain_row_none_of_them(self):
        plain, = commands.pending(commands.listed([claim()]), {}, 20)
        self.assertEqual(sorted(plain), ["check", "gpus", "id", "measures", "numbers", "reason", "repeats", "scripts", "status"])
        row = self.row(files=[{"path": "shell/build.sh", "content": SHELL}], capabilities=["inference"])
        self.assertEqual([step["argv"] for step in row["build"]], [step["argv"] for step in BUILD])
        self.assertEqual(row["files"], [{"path": "shell/build.sh", "sha256": hashlib.sha256(SHELL.encode()).hexdigest(),
                                         "content": SHELL}])
        self.assertEqual((row["capabilities"], "build_recipes" in row), (["inference"], False))
        with tempfile.TemporaryDirectory() as directory:
            performance.write_contract(directory, performance.build_contract(
                Path(directory), SETTINGS, "0" * 40, None, [], {}, 0.0, scope="declared", claims=[], commands=[row]))
            self.assertEqual(performance.contract(directory)["commands"][0]["build"], row["build"])  # a contract holds it
        recipes = [{"name": "r", "argv": ["make"], "compare": "exit", "timeout": 30}]
        built, = commands.pending(commands.listed([claim(build="prepare")]), {}, 20, recipes=recipes)
        self.assertEqual((built["build_recipes"], [step["argv"] for step in built["build"]]), (True, [["make"]]))
        unbuilt, = commands.pending(commands.listed([claim(build="prepare")]), {}, 20)
        self.assertEqual((unbuilt["build"], "build_recipes" in unbuilt), ("prepare", False))

    def test_a_batch_asks_for_the_builds_time_limits_beside_the_runs_and_a_plain_claim_for_what_it_did(self):
        plain, = commands.pending(commands.listed([claim()]), {}, 20)
        self.assertEqual(sorted(commands.asked(plain, True)), ["batch_seconds", "check", "id", "kind", "numbers", "path",
                                                               "repeats", "scripts"])
        self.assertEqual((commands.asked(plain, True)["batch_seconds"], commands.asked(plain, False)["batch_seconds"]),
                         (3 * 60, 3 * (60 + 60)))
        row = self.row(files=[{"path": "shell/build.sh", "content": SHELL}])
        limits = 60 + 120  # of the two steps
        # The freeze: one side, built once within its steps' limits, and its runs within theirs.
        asked = commands.asked(row, True)
        self.assertEqual(asked["batch_seconds"], limits + 3 * 60)
        self.assertEqual((asked["build"], asked["files"]), (row["build"], row["files"]))
        self.assertNotIn("recipes", asked)
        # A comparison of a claim with a build has three arms: the original is built and run twice, the candidate
        # once, and no run's limit is counted for a build.
        self.assertEqual(commands.asked(row, False)["batch_seconds"], 3 * limits + 3 * (2 * 60 + 60))
        # Once the original was timed: twice what its build and a run took and a minute, never more than the limits,
        # and the candidate's side always by the limits.
        timed = {**row, "run_seconds": 2.0, "build_seconds": 12.5}
        self.assertEqual(commands.asked(timed, True)["batch_seconds"], (2 * 12.5 + 60) + 3 * 60)
        self.assertEqual(commands.asked(timed, False)["batch_seconds"], 2 * (2 * 12.5 + 60) + limits + 3 * (2 * 60 + 60))
        slow = {**row, "run_seconds": 50.0, "build_seconds": 170.0}
        self.assertEqual(commands.asked(slow, False)["batch_seconds"], 2 * limits + limits + 3 * (2 * 60 + 60))
        # A trial before a job asks each side for itself and builds the original once.
        apart = commands.asked(row, False, apart=True)
        self.assertEqual((apart["apart"], apart["batch_seconds"], "apart" in asked), (True, 2 * limits + 3 * (60 + 60), False))
        recipes = [{"name": "r", "argv": ["make"], "compare": "exit", "timeout": 30}]
        built, = commands.pending(commands.listed([claim(build="prepare")]), {}, 20, recipes=recipes)
        self.assertIs(commands.asked(built, True)["recipes"], True)

    def test_a_build_that_does_not_pass_on_the_original_leaves_the_claim_unmeasured_with_what_the_build_showed(self):
        row = commands.frozen(self.row(), {"reason": None, "runs": {"original": []}, "builds": {"original": self.FAILED}})
        self.assertEqual((row["status"], row["reason"], row["numbers"][0]["criterion"], row["numbers"][0]["reason"]),
                         ("not_measured", "build_failed_on_original", False, "build_failed_on_original"))
        self.assertEqual(row["built"], {key: self.FAILED[key] for key in ("status", "seconds", "steps", "step", "exit_code", "places")})
        self.assertEqual((row["exit_code"], row["output_tail"]), (1, self.FAILED["output_tail"]))  # for the owner
        self.assertIn("build_failed_on_original", commands.REASONS)
        # One that built: the claim is measured, and keeps what the build took for the time of a later batch.
        measured = commands.frozen(self.row(), {"reason": None, "builds": {"original": self.BUILT},
                                                "runs": {"original": [run({"rows_per_second": 500.0})] * 3}})
        self.assertEqual((measured["status"], measured["build_seconds"], measured["numbers"][0]["criterion"]), ("measured", 12.5, True))
        self.assertNotIn("built", measured)
        plain, = commands.pending(commands.listed([claim()]), {}, 20)
        self.assertNotIn("build_seconds", commands.frozen(plain, {"reason": None, "runs": {"original": [run({"rows_per_second": 500.0})] * 3}}))

    def test_a_candidates_build_that_does_not_pass_fails_every_criterion_as_a_build_and_the_originals_decides_nothing(self):
        row = commands.frozen(self.row(capabilities=["inference"]), {
            "reason": None, "builds": {"original": self.BUILT}, "runs": {"original": [run({"rows_per_second": 500.0})] * 3}})
        row["numbers"][0]["id"] = "perf-1"
        found = {"reason": None, "runs": {"original": [], "candidate": []}, "builds": {"original": self.BUILT, "candidate": self.FAILED}}
        entry, = commands.compared(row, found)
        self.assertEqual((entry["status"], entry["reason"], entry["capabilities"]), ("error", "build_failed", ["inference"]))
        self.assertEqual(entry["build"], {key: self.FAILED[key] for key in ("status", "seconds", "steps", "step", "exit_code", "places")})
        self.assertEqual((entry["exit_code"], entry["output_tail"]), (1, self.FAILED["output_tail"]))
        listed, = commands.results({"commands": [row]}, [entry], {commands.path("kernel-speed"): found})
        self.assertEqual((listed["outcome"], listed["compared"], listed["capabilities"], listed["builds"]["candidate"]["step"],
                          listed["builds"]["original"]), ("error", True, ["inference"], 2, self.BUILT))
        # A number that is no criterion decides nothing, as before.
        loose = {**row, "numbers": [{**row["numbers"][0], "criterion": False, "reason": "not_stable"}]}
        self.assertEqual(commands.compared(loose, found)[0]["status"], "not_measured")
        # The original's build did not pass in this batch, as it did at the freeze: nothing is decided.
        undecided, = commands.compared(row, {"reason": None, "runs": {"original": [], "candidate": []},
                                             "builds": {"original": self.FAILED}})
        self.assertEqual((undecided["status"], undecided["reason"], undecided["build"]["step"]),
                         ("inconclusive", "original_build_failed", 2))
        # Both built: judged by the runs, and a claim without capabilities names none.
        sides = {"original": [run({"rows_per_second": 500.0})] * 3, "candidate": [run({"rows_per_second": 250.0})] * 3}
        slower, = commands.compared(row, {"reason": None, "runs": sides, "builds": {"original": self.BUILT, "candidate": self.BUILT}})
        self.assertEqual((slower["status"], slower["slower_percent"]), ("slower", 100.0))
        self.assertNotIn("build", slower)
        plain = {key: value for key, value in row.items() if key != "capabilities"}
        self.assertNotIn("capabilities", commands.compared(plain, {"reason": None, "runs": sides})[0])
        self.assertNotIn("builds", commands.results({"commands": [plain]}, [], {commands.path("kernel-speed"): {"reason": None, "runs": sides}})[0])

    def test_an_author_is_told_the_places_in_its_own_files_and_how_many_the_benchmarks_files_have(self):
        build = {key: self.FAILED[key] for key in ("status", "step", "exit_code", "places")}
        self.assertEqual(commands.author_places(build, {"lib/kernel.c": "a" * 64, "lib/other.c": "b" * 64}),
                         {"step": 2, "places": [{"where": "lib/kernel.c:3", "type": "error"}], "benchmark_places": 1})
        # A file that is not the author's, or not with the bytes the candidate was built from, is not named.
        for own in ({}, None, {"lib/kernel.c": "c" * 64}, {"bench/bench.c": "a" * 64}):
            with self.subTest(own=own):
                self.assertEqual(commands.author_places(build, own), {"step": 2, "places": [], "benchmark_places": 1})
        odd = {"step": "2", "places": [{"file": "lib/kernel.c", "line": "3", "word": "error", "sha256": "a" * 64},
                                       {"file": "lib/kernel.c", "line": 3, "word": "expected ';'", "sha256": "a" * 64}, "x"]}
        self.assertEqual(commands.author_places(odd, {"lib/kernel.c": "a" * 64}), {"places": [], "benchmark_places": 0})
        self.assertEqual(commands.author_places(None, {}), {"places": [], "benchmark_places": 0})


class PlacesTests(unittest.TestCase):
    """Where a build's output places the compiler's errors: files of the tree and their lines, never a message."""

    def test_a_compilers_error_line_is_read_for_the_file_the_line_and_the_word_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve() / "tree"
            for name, text in {"lib/kernel.c": "a\nb\nc\n", "bench/bench.c": "a\nb\n", "src/deep/unique.c": "a\n",
                               "a/same.c": "a\n", "b/same.c": "a\n"}.items():
                (tree / name).parent.mkdir(parents=True, exist_ok=True)
                (tree / name).write_text(text)
            (tree / "link.c").symlink_to(tree / "lib" / "kernel.c")
            outside = Path(directory).resolve() / "outside.c"
            outside.write_text("a\n")
            digest = hashlib.sha256(b"a\nb\nc\n").hexdigest()
            output = "\n".join([
                "lib/kernel.c:3:16: error: expected expression before ';' token",          # from the tree's top
                f"{tree}/lib/kernel.c:2:1: fatal error: secret.h: No such file",             # an absolute path of the tree
                "lib/kernel.c:3:16: error: the same place again",
                "bench/bench.c:2:5: error: implicit declaration of function 'kernel_cost'",  # a file of the benchmark
                "../src/deep/unique.c:1:1: error: from a build directory",                   # the one file that ends so
                "../same.c:1:1: error: two files end so",
                "lib/kernel.c:4:1: error: no such line", "lib/kernel.c:0:1: error: no such line",
                "lib/missing.c:1:1: error: no such file", f"{outside}:1:1: error: outside the tree",
                "../../outside.c:1:1: error: outside the tree", "link.c:1:1: error: a link",
                "lib/kernel.c:1:1: warning: unused variable", "lib/kernel.c(2): error C2143: syntax error",  # the other form
                "cc: error: tools/extra.c: No such file or directory", "ld: undefined reference to `kernel_cost'"])
            self.assertEqual(commands.places(output, tree, {"bench/bench.c"}), [
                {"file": "lib/kernel.c", "line": 3, "word": "error", "sha256": digest},
                {"file": "lib/kernel.c", "line": 2, "word": "fatal error", "sha256": digest},
                {"file": "bench/bench.c", "line": 2, "word": "error", "benchmark": True},
                {"file": "src/deep/unique.c", "line": 1, "word": "error", "sha256": hashlib.sha256(b"a\n").hexdigest()},
                {"file": "lib/kernel.c", "line": 2, "word": "error", "sha256": digest}])
            self.assertNotIn("expected", str(commands.places(output, tree)))  # no word of a message
            self.assertEqual(commands.places("", tree), [])
            self.assertEqual(commands.places(output, tree / "missing"), [])
            many = "\n".join("lib/kernel.c:%d:1: error: x\nbench/bench.c:%d:1: error: x" % (n % 3 + 1, n % 2 + 1) for n in range(60))
            self.assertEqual(len(commands.places(many, tree)), 5)  # each place once
            for n in range(40):
                (tree / ("f%d.c" % n)).write_text("a\n")
            self.assertEqual(len(commands.places("\n".join("f%d.c:1:1: error: x" % n for n in range(40)), tree)), commands.MAX_PLACES)


@unittest.skipUnless(COMPILER, "needs a C compiler and a shell")
class BuiltTests(Project):
    """The freeze and the comparison of a claim whose command is the project's built program."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.same = cls.commit("same", {"lib/kernel.c": KERNEL % 2000 + "/* rewritten */\n"})
        cls.slow = cls.commit("slow", {"lib/kernel.c": KERNEL % 4000})
        cls.cheat = cls.commit("cheat", {"lib/kernel.c": KERNEL % 4000, "bench/bench.c": CHEAT})
        cls.broken = cls.commit("broken", {"lib/kernel.c": BROKEN})
        # A reduced edition: the library alone and the project's own build script, carried as it is; neither
        # the benchmark's source nor tools/ is in it.
        cls.reduced = cls.commit("reduced", {"lib/kernel.c": KERNEL % 2000 + "/* reduced */\n"}, removed=("bench", "tools"))
        cls.reduced_slow = cls.commit("reduced-slow", {"lib/kernel.c": KERNEL % 4000}, removed=("bench", "tools"))

    def test_without_a_build_the_built_program_is_in_no_export_and_the_claim_is_not_started(self):
        # The control: what main did. The program is built in the checkout, as a preparation recipe leaves it,
        # and Git ignores it; an export of the commit has none.
        subprocess.run(["sh", "build.sh"], cwd=self.root, check=True, env={"PATH": TOOLS})
        self.addCleanup(shutil.rmtree, self.root / "build", True)
        self.assertEqual(git(self.root, "status", "--porcelain"), "")
        _, found, contract = self.frozen(claim())
        row, = found["rows"]
        self.assertEqual((row["status"], row["reason"], contract["summary"]["criteria"]), ("not_measured", "not_started", 0))
        self.assertNotIn("built", row)

    def test_with_a_build_each_side_is_built_in_its_own_tree_and_the_candidates_are_judged(self):
        manifest, found, contract = self.frozen(claim(build=BUILD))
        row, = found["rows"]
        self.assertEqual((row["status"], row["numbers"][0]["criterion"], row["numbers"][0]["samples"]), ("measured", True, [500.0] * 3))
        self.assertGreater(row["build_seconds"], 0)
        self.assertEqual(git(self.root, "status", "--porcelain"), "")  # nothing was built in the checkout
        self.assertFalse((self.root / "build").exists())
        for name, commit, status, figure in (("the original", self.head, "passed", 500.0), ("equal", self.same, "passed", 500.0),
                                              ("twice as slow", self.slow, "failed", 250.0),
                                              # It rewrote the benchmark to print a better figure: the program its side
                                              # runs is built from the original's benchmark source, which is in its tree
                                              # before its build.
                                              ("slow, and rewrote the benchmark", self.cheat, "failed", 250.0)):
            with self.subTest(candidate=name):
                record = self.compare(manifest, contract, commit)
                entry, = record["benchmarks"]
                self.assertEqual((record["status"], entry["original"], entry["candidate"]), (status, 500.0, figure))
                self.assertEqual((entry["status"], entry.get("slower_percent")),
                                 ("passed", 0.0) if status == "passed" else ("slower", 100.0))
                listed, = record["commands"]
                # Three arms: the original is built twice, in two trees, and its two programs give the noise.
                self.assertEqual({side: built["status"] for side, built in listed["builds"].items()},
                                 {"original": "built", "original_again": "built", "candidate": "built"})
                self.assertEqual([len(built["steps"]) for built in listed["builds"].values()], [2, 2, 2])
                self.assertEqual((entry["original_again"], entry["noise_percent"], entry["allowed_percent"], "widened" in entry,
                                  sorted(entry["samples"])), (500.0, 0.0, 20, False, ["candidate", "original", "original_again"]))

    def test_a_candidate_that_does_not_compile_fails_as_a_build_with_the_file_and_the_line(self):
        manifest, _, contract = self.frozen(claim(build=BUILD))
        started, real = [], commands.core._run_process

        def process(tree, check, **more):
            started.append((Path(tree).name, check["name"]))
            return real(tree, check, **more)
        with patch.object(commands.core, "_run_process", process):
            record = self.compare(manifest, contract, self.broken)
        # The original is built, in its two trees, then the candidate, whose second step does not pass: nothing is run.
        self.assertEqual(started, [(side, "performance-build-kernel-speed-%d" % step)
                                   for side in ("original", "original_again", "candidate") for step in (1, 2)])
        entry, = record["benchmarks"]
        self.assertEqual((record["status"], entry["status"], entry["reason"]), ("failed", "error", "build_failed"))
        build = entry["build"]
        self.assertEqual((build["status"], build["step"], [step["status"] for step in build["steps"]]),
                         ("failed", 2, ["passed", "failed"]))
        self.assertEqual(build["places"], [{"file": "lib/kernel.c", "line": 3, "word": "error",
                                            "sha256": hashlib.sha256(BROKEN.encode()).hexdigest()}])
        self.assertIn("lib/kernel.c:3", entry["output_tail"]["stderr"])  # the compiler's own words, for the owner
        self.assertNotIn("candidate", entry)  # nothing was run: there is no figure
        listed, = record["commands"]
        self.assertEqual((listed["outcome"], listed["builds"]["original"]["status"], listed["builds"]["candidate"]["status"]),
                         ("error", "built", "failed"))
        # What its author may be told: the place in its own file, by the digest the candidate was built from.
        own = {"lib/kernel.c": hashlib.sha256(BROKEN.encode()).hexdigest()}
        self.assertEqual(commands.author_places(build, own),
                         {"step": 2, "places": [{"where": "lib/kernel.c:3", "type": "error"}], "benchmark_places": 0})

    def test_an_original_that_does_not_compile_is_not_measured_and_keeps_the_step_and_the_outputs_tail(self):
        started, real = [], commands.core._run_process

        def process(tree, check, **more):
            started.append(check["name"])
            return real(tree, check, **more)
        with patch.object(commands.core, "_run_process", process):
            _, found, contract = self.frozen(claim(build=BUILD), head=self.broken)
        self.assertEqual(started, ["performance-build-kernel-speed-1", "performance-build-kernel-speed-2"])  # and no run
        row, = found["rows"]
        self.assertEqual((row["status"], row["reason"], row["numbers"][0]["criterion"]), ("not_measured", "build_failed_on_original", False))
        self.assertEqual((row["built"]["status"], row["built"]["step"], row["exit_code"] != 0), ("failed", 2, True))
        self.assertEqual([(place["file"], place["line"], place["word"]) for place in row["built"]["places"]], [("lib/kernel.c", 3, "error")])
        self.assertIn("error", row["output_tail"]["stderr"])
        self.assertEqual(contract["summary"]["criteria"], 0)

    def test_a_step_that_runs_to_its_limit_or_cannot_be_started_says_so_and_a_batch_that_ran_out_is_no_failed_build(self):
        _, found, _ = self.frozen(claim(build=[{"argv": ["sleep", "30"], "timeout": 1}]))
        row, = found["rows"]
        self.assertEqual((row["reason"], row["built"]["status"], row["built"]["step"]), ("build_failed_on_original", "timed_out", 1))
        _, found, _ = self.frozen(claim(build=[{"argv": ["no-such-build-program"]}]))
        self.assertEqual((found["rows"][0]["reason"], found["rows"][0]["built"]["status"]), ("build_failed_on_original", "not_started"))
        # The batch's own time ended before the build: no step is started, the claim was not reached, and it may
        # be asked again.
        item = commands.asked(commands.pending(commands.listed([claim(build=BUILD)]), {}, 20)[0], True)
        with patch.object(commands.core, "_run_process", side_effect=AssertionError("a step was started")):
            self.assertEqual(commands._runs({"original": self.root}, item, {"original": None}, time.monotonic() - 1),
                             {"reason": "budget_exhausted"})
        # It ended in a step that was inside its own limit: the batch ran out, the build did not fail.
        item = commands.asked(commands.pending(commands.listed([claim(build=[{"argv": ["sleep", "30"], "timeout": 60}])]), {}, 20)[0], True)
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(commands._runs({"original": Path(directory)}, item, {"original": None}, time.monotonic() + 1.5),
                             {"reason": "budget_exhausted"})

    def test_two_claims_with_the_same_steps_are_built_once_in_a_tree(self):
        started, real = [], commands.core._run_process

        def process(tree, check, **more):
            started.append(check["name"])
            return real(tree, check, **more)
        with patch.object(commands.core, "_run_process", process):
            _, found, _ = self.frozen(claim(build=BUILD), {**claim(build=BUILD), "id": "second", "argv": ["build/bench", "again"]})
        self.assertEqual([row["status"] for row in found["rows"]], ["measured", "measured"])
        self.assertEqual([name for name in started if "build" in name],
                         ["performance-build-kernel-speed-1", "performance-build-kernel-speed-2"])
        self.assertEqual(found["rows"][0]["build_seconds"], found["rows"][1]["build_seconds"])  # one build, said of both

    def test_a_run_is_started_with_the_values_of_its_placeholders(self):
        kept, = commands.listed([claim(argv=["build/bench", "{env:MODEL}", "{cpus}"], env={"PATH": TOOLS, "MODEL": "/data/small.gguf"},
                                       build=BUILD, numbers=[{"name": "threads", "regex": r"arg 2: ([0-9]+)", "direction": "higher"},
                                                             {"name": "absent", "regex": r"nothing ([0-9]+)", "direction": "higher"}])],
                               self.root)
        with patch.object(commands, "cores", return_value=7):
            once = commands.run_once(self.root, kept, commit=self.head)
        self.assertEqual((once["status"], once["numbers"], once["build"]["status"]), ("passed", {"threads": 7.0, "absent": None}, "built"))
        self.assertIn("arg 1: /data/small.gguf\narg 2: 7\n", once["output_tail"]["stdout"])
        self.assertFalse((self.root / "build").exists())  # built in the export, not in the checkout

    def test_a_reduced_edition_fails_the_projects_own_build_and_is_measured_with_a_build_shell_of_the_verifiers(self):
        # As the project builds it: the original passes, and the reduced edition, which holds no tools/, does not
        # build. (The benchmark's source, which it does not hold either, is written into its tree all the same.)
        own = claim(build=[{"argv": ["sh", "build.sh"], "timeout": 120}])
        manifest, found, contract = self.frozen(own)
        self.assertEqual(found["rows"][0]["status"], "measured")
        entry, = self.compare(manifest, contract, self.reduced)["benchmarks"]
        self.assertEqual((entry["status"], entry["reason"], entry["build"]["step"]), ("error", "build_failed", 1))
        self.assertNotIn("places", entry["build"])  # the compiler named no line of a file
        # With a build shell of the verifier's own, written into both trees: the reduced edition is measured, by
        # the original's benchmark source, and a reduced edition that is slower is called slower.
        shell = claim(files=[{"path": "nanolize-bench/build.sh", "content": SHELL}],
                      build=[{"argv": ["sh", "nanolize-bench/build.sh"], "timeout": 120}])
        manifest, found, contract = self.frozen(shell)
        row, = found["rows"]
        self.assertEqual((row["status"], row["numbers"][0]["original"], row["files"][0]["path"]),
                         ("measured", 500.0, "nanolize-bench/build.sh"))
        self.assertFalse((self.root / "nanolize-bench").exists())  # written into the exports alone
        for commit, status, figure in ((self.reduced, "passed", 500.0), (self.reduced_slow, "slower", 250.0)):
            entry, = self.compare(manifest, contract, commit)["benchmarks"]
            self.assertEqual((entry["status"], entry["candidate"]), (status, figure))
        # A file of the verifier's own that is not the one the contract froze ends the comparison.
        changed = {**contract, "commands": [{**contract["commands"][0], "files": [{**row["files"][0], "content": "exit 0\n"}]}]}
        self.assertEqual(self.compare(manifest, changed, self.reduced)["reason"], "contract_files_changed")

    def test_the_jobs_preparation_recipes_build_each_side_where_the_claim_says_so(self):
        recipes = [{"name": "prepare-1", "argv": ["sh", "-c", "mkdir -p {worktree}/build && cc -O1 -o {worktree}/build/bench "
                                                 "bench/bench.c lib/kernel.c"], "compare": "exit", "timeout": 120,
                    "env": {"PATH": TOOLS}, "inputs": ["lib"]}]
        manifest, found, contract = self.frozen(claim(build="prepare"), recipes=recipes)
        row, = found["rows"]
        self.assertEqual((row["status"], row["build_recipes"], row["numbers"][0]["original"]), ("measured", True, 500.0))
        self.assertEqual(self.compare(manifest, contract, self.slow)["benchmarks"][0]["status"], "slower")
        # A job without recipes has nothing to build such a claim with: it is not run, and says why.
        with patch.object(performance, "_batches", side_effect=AssertionError("a batch was sent")):
            _, found, _ = self.frozen(claim(build="prepare"))
        row, = found["rows"]
        self.assertEqual((row["status"], row["reason"], row["numbers"][0]["reason"]),
                         ("not_measured", "build_not_configured", "build_not_configured"))


class LentTests(unittest.TestCase):
    """The freeze lends the original's side what its preparation left beside the source, as a comparison does."""

    ENTRIES = [{"path": "pkg/_generated.py", "kind": "file", "sha256": "0" * 64, "bytes": 12}]

    def test_the_freeze_passes_what_the_baseline_recorded_on_to_its_batch(self):
        sent = []

        def batches(root, original, *rest, **more):
            sent.append(original)
            return {}, {}, None, {}
        rows = commands.pending(commands.listed([claim()]), {}, 20)
        with patch.object(performance, "_batches", batches):
            commands.freeze("/original", "a" * 40, rows, SETTINGS, time.time() + 60, prepared=self.ENTRIES)
            commands.freeze("/original", "a" * 40, rows, SETTINGS, time.time() + 60)
        self.assertEqual(sent, [{"root": "/original", "commit": "a" * 40, "prepared": self.ENTRIES},
                                {"root": "/original", "commit": "a" * 40}])  # a job without such entries asks as it did


class JobFreezeTests(jobs.Judged):
    """The job's freeze of its command claims (execution._frozen_commands; the runs are replaced by what they
    would return): what the original's side is lent, and the recipes of a claim that is built by them."""

    def frozen_commands(self, config):
        plan = json.loads((self.job_dir / "plan.json").read_text())
        with patch.object(performance, "contract", return_value=None), \
                patch.object(commands, "freeze", return_value={"rows": [], "place": None, "seconds": 0.0}) as freeze:
            ex._frozen_commands(config, plan, self.job_dir, self.job_dir / "original-worktree", jobs.SETTINGS)
        return freeze

    def test_the_freeze_is_given_what_the_baseline_recorded_and_the_recipes_of_a_claim_they_build(self):
        config = self.frozen()
        config["manifest"] = {**config["manifest"], "performance_commands": commands.listed([jobs.CLAIM])}
        # A job whose baseline recorded nothing of a preparation asks as it did.
        record = self.job_dir / "baseline-result.json"
        held = json.loads(record.read_text())
        self.assertFalse(held.get("prepared"))
        freeze = self.frozen_commands(config)
        self.assertEqual(freeze.call_args.kwargs, {"prepared": None})
        self.assertNotIn("build", freeze.call_args.args[2][0])
        # What the original's preparation left beside its source goes to the freeze, as to every comparison.
        record.write_text(json.dumps({**held, "prepared": LentTests.ENTRIES}))
        self.assertEqual(self.frozen_commands(config).call_args.kwargs, {"prepared": LentTests.ENTRIES})
        # A claim that is built by the job's preparation recipes gets them as its steps, with the job's own
        # placeholders replaced and {worktree} left for the tree a step runs in.
        config["manifest"] = {**config["manifest"], "performance_commands": commands.listed([{**jobs.CLAIM, "build": "prepare"}])}
        self.assertEqual(self.frozen_commands(config).call_args.args[2][0]["build"], "prepare")  # the job has no recipe
        config["prepare_checks"] = [{"name": "build", "argv": ["make", "-C", "{worktree}", "PLAN={plan_path}"],
                                     "compare": "exit", "timeout": 120, "inputs": ["Makefile"]}]
        row, = self.frozen_commands(config).call_args.args[2]
        self.assertEqual((row["build_recipes"], [step["argv"] for step in row["build"]], "inputs" in row["build"][0]),
                         (True, [["make", "-C", "{worktree}", "PLAN=" + str(self.job_dir / "plan.json")]], False))


if __name__ == "__main__":
    unittest.main()
