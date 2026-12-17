# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A check that runs a program the owner's preparation recipe builds from the project's source.

A compiled project's own tests are programs: a recipe builds them and a check starts one. The
fixture's job has such a check beside its Python one: a kernel of one C function, a test program
in C, and a recipe that compiles the two into ``build/`` the way CMake does, with the source's
absolute path (the program holds it, in the message of its assertion), so that the program of one
tree is never the bytes of another's. The repository ignores ``build/``.

Before: the recipes ran in the candidate's worktree once, at the freeze, when it still held the
original's source. ``build`` is a directory integration leaves alone, so no save took anything
out, nothing was ever missing, and no preparation was due again (job_tools.freeze.preparation_due):
every check of a candidate that started the program through a shell ran the original's kernel
and passed, whatever the author had written.
After: a preparation is due for a tree the recipes have not run in. The candidate is built from
its own source before anything observes it, a broken kernel fails the check, and a repair is
built again.

A check may also start the program itself, by its path in the tree (DirectTests). A job says of
its own trees that its preparation builds them, and only then is a tree held to everything a
command names but the bytes of a program that preparation built; a capture by hand, a comparison
by hand and a verification bundle hold those bytes as they always did (FrozenInputsTests,
OutsideAJobTests).

A candidate that does not build is a wrong candidate, not an unmeasured one: where its preparation
failed, no check runs, every check has regressed (candidate_not_built) and a repair is told where
the build failed, whatever an earlier build left and wherever, and whichever way a check starts
its program. A preparation that was ended from outside is a gap (NotBuiltTests, RepairedBuildTests,
NotBuiltStateTests).

A build may leave the program as a link to its product: such a link is no input of the check that
starts it, and one that is not the build's own is refused as every linked input (LinkedProgramTests,
FrozenInputsTests). It may leave it as one of two names of one file, as cargo does: a product of the
preparation is no rewrite file (HardLinkedProgramTests).
"""
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_next_loop as loop

import test_job_tools as tools

from nanolize import execution, job_runner, records, repository, rewrite, verification
from nanolize.job_tools import begin_session, freeze, ledger, outcome_event, read_journal, read_state, verify
from nanolize.strategies import advice

COMPILER = shutil.which("cc") and shutil.which("sh") and shutil.which("mkdir")
# Where the compiler and the shell are, and nothing before them: a login shell's own linker must not be the one found.
TOOLS = os.pathsep.join(dict.fromkeys(
    [*(str(Path(shutil.which(name)).parent) for name in ("cc", "sh", "mkdir") if shutil.which(name)), "/usr/bin", "/bin"]))
HEADER = "int kernel_sum(int a, int b);\n"
KERNEL = '#include "sum.h"\nint kernel_sum(int a, int b) {\n    int total = a;\n    total += b;\n    return total;\n}\n'
EQUAL = '#include "sum.h"\nint kernel_sum(int a, int b) { return a + b; }\n'
BROKEN = '#include "sum.h"\nint kernel_sum(int a, int b) { return a - b; }\n'
TEST = ('#include <stdio.h>\n#include "../kernel/sum.h"\n'
        "int main(void) {\n"
        '    if (kernel_sum(2, 3) != 5) { fprintf(stderr, "%s: kernel_sum(2, 3) is not 5\\n", __FILE__); return 1; }\n'
        "    return 0;\n}\n")
PROGRAM = "build/test-sum"
# The owner's recipe, as a CMake build compiles: the source by its absolute path, which the program then holds.
BUILD = {"name": "build", "timeout": 120, "env": {"PATH": TOOLS},
         "argv": ["sh", "-c", 'mkdir -p build && cc -O1 -o %s "$PWD/tests/test_sum.c" kernel/sum.c' % PROGRAM]}
DECLARED = {**BUILD, "inputs": ["kernel", "tests/test_sum.c"]}  # the same recipe, which says what it builds from
DIRECT = {"name": "kernel-sum", "argv": [PROGRAM], "inputs": ["tests/test_sum.c"], "capabilities": ["kernel"],
          "compare": "exit", "timeout": 60}
WRAPPED = {**DIRECT, "argv": ["sh", "-c", "exec " + PROGRAM], "env": {"PATH": TOOLS}}  # the program through a shell
# An author that writes the fixture's module and the kernel: KERNELS[n - 1] at its n-th call, the last one after that,
# and the files of EXTRA ({name: text}, or None for a second name of core.py: a hard link). Each call keeps the
# feedback it was given.
AUTHOR = """from pathlib import Path
import os, sys
root, control = map(Path, sys.argv[1:3]); sys.stdin.read()
counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n))
told = control / 'feedback.json'
(control / ('told-' + str(n) + '.json')).write_text(told.read_text() if told.exists() else '{}')
(root / 'core.py').write_text(CORE)
(root / 'kernel').mkdir(exist_ok=True)
(root / 'kernel/sum.h').write_text(HEADER)
(root / 'kernel/sum.c').write_text(KERNELS[min(n, len(KERNELS)) - 1])
for name, text in EXTRA.items():
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    if text is None:
        os.path.lexists(root / name) or os.link(root / 'core.py', root / name)
    else:
        (root / name).write_text(text)
        os.chmod(root / name, 0o755 if text.startswith('#!') else 0o644)
"""


class Built(loop.Loop):
    ROUNDS_FROM_START = False  # under the rule of the first comparison: the mainline takes the job to it

    def setUp(self):
        super().setUp()
        for name, text in (("kernel/sum.h", HEADER), ("kernel/sum.c", KERNEL), ("tests/test_sum.c", TEST),
                           ("tests/cases.txt", "2 3 5\n"), (".gitignore", "build/\nout/\nvenv/\nkernel/test-sum\n")):
            (self.root / name).parent.mkdir(exist_ok=True)
            (self.root / name).write_text(text)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A kernel in C, its test program, and the build's output ignored")
        self.original_head = self.git("rev-parse", "HEAD")
        self.manifest["capabilities"].append({"id": "kernel", "label": "Kernel", "parent": "app", "required": True,
                                              "paths": ["kernel/sum.c", "kernel/sum.h"]})
        self.manifest["checks"].append(dict(WRAPPED))
        self.author(EQUAL)

    def author(self, *kernels, extra=None):
        self.runner.write_text(AUTHOR.replace("CORE", repr(loop.GOOD)).replace("HEADER", repr(HEADER))
                               .replace("KERNELS", repr(list(kernels))).replace("EXTRA", repr(extra or {})))

    def begin(self, **options):
        self.submit(**options)
        begin_session(self.job_dir, "test")
        patcher = patch("nanolize.effort_runner.run_agent", side_effect=self.agent(loop.follow))
        patcher.start()
        self.addCleanup(patcher.stop)

    def taken(self, until=None, limit=60):
        """Take the job's steps, an agent that follows the advice choosing after the first comparison, until
        ``until(step)`` says so (that step) or the job has ended (None)."""
        for _ in range(limit):
            for step in job_runner.step(self.config, 1):
                if "tool" not in step:
                    return None
                if until is not None and until(step):
                    return step
        self.fail("The job went on: " + repr(self.steps()))

    def report(self, attempt=None):
        """The record of the job's newest full comparison, or of the candidate of ``attempt``."""
        found = sorted((self.job_dir / "attempts").glob("*/verification.json"), key=lambda path: int(path.parent.name))
        return json.loads((found[-1] if attempt is None else self.job_dir / "attempts" / str(attempt) / "verification.json")
                          .read_text())

    def told(self, call):
        """The feedback the author's ``call``-th call was given."""
        return json.loads((self.job_dir / "authoring/.nanolize-rewrite" / ("told-%d.json" % call)).read_text())

    def compared(self, comparisons=1, **options):
        """Submit the job and take its steps, an agent that follows the advice choosing after the first
        comparison, up to its ``comparisons``-th full comparison (a repair is screened first): that step's result."""
        self.begin(**options)
        seen = []

        def full(step):
            seen.extend([1] if step["tool"] == "compare_behavior" and step["result"].get("scope") == "full" else [])
            return len(seen) == comparisons
        step = self.taken(full)
        if step is None:
            self.fail("The job never compared: " + repr(self.steps()))
        return step["result"]

    def steps(self):
        """(tool, the target of a preparation, outcome) of every operation of the job after its seal."""
        ops = [(entry["tool"], (entry.get("params") or {}).get("target"), entry.get("outcome"))
               for entry in read_journal(self.job_dir) if entry["kind"] == "op"]
        return ops[[op[0] for op in ops].index("seal_contract") + 1:]

    def verdicts(self):
        """{check: its status} in the newest comparison of the job."""
        newest = max((path for path in (self.job_dir / "attempts").glob("*/verification.json")),
                     key=lambda path: int(path.parent.name))
        return {check["name"]: check["status"] for check in json.loads(newest.read_text())["checks"]}


@unittest.skipUnless(COMPILER, "needs a C compiler and a shell")
class PreparedAgainTests(Built, unittest.TestCase):
    def broken(self, recipe):
        self.author(BROKEN)
        result = self.compared(prepare_checks=[recipe])
        self.assertEqual((result["outcome"], self.verdicts()), (
            "regressed", {"core-contract": "passed", "kernel-sum": "regressed"}), self.steps())
        # The mainline's own step, between the save and the comparison.
        self.assertEqual(self.steps(), [("run_agent", None, "completed"), ("save_candidate", None, "done"),
                                        ("prepare_environment", "candidate", "passed"),
                                        ("compare_behavior", None, "regressed")])

    def test_a_broken_kernel_fails_the_check_that_runs_the_built_program(self):
        # Before: checks_passed. The program in the candidate's build/ was the one the freeze had built there
        # from the original's kernel, and nothing built it again.
        self.broken(BUILD)

    def test_a_broken_kernel_fails_it_where_the_recipe_declares_what_it_builds_from(self):
        self.broken(DECLARED)  # before: checks_passed too; the declaration said when, never whether

    def test_an_equal_kernel_passes_on_a_program_built_from_it(self):
        result = self.compared(prepare_checks=[BUILD])
        self.assertEqual((result["outcome"], self.verdicts()), (
            "checks_passed", {"core-contract": "passed", "kernel-sum": "passed"}), self.steps())
        self.assertIn(("prepare_environment", "candidate", "passed"), self.steps())

    def test_a_repair_is_built_again_before_it_is_compared(self):
        self.author(BROKEN, EQUAL)  # the first implementation is broken, the repair is right
        result = self.compared(2, prepare_checks=[BUILD])
        self.assertEqual((result["outcome"], self.verdicts()["kernel-sum"]), ("checks_passed", "passed"), self.steps())
        steps = [(tool, target) for tool, target, _ in self.steps()]
        # Each save is followed by the candidate's preparation, and each comparison comes after one.
        self.assertEqual(steps.count(("prepare_environment", "candidate")), steps.count(("save_candidate", None)))
        for at, step in enumerate(steps):
            if step == ("save_candidate", None):
                self.assertEqual(steps[at + 1], ("prepare_environment", "candidate"), steps)


# The same in a project that compiles nothing: a recipe that generates a Python module from the kernel's source
# into build/, and a check that imports the module from there (a package built without --inplace is found so).
GENERATE = {"name": "generate", "timeout": 60, "argv": [sys.executable, "-B", "-c", (
    "from pathlib import Path\ntext = Path('kernel/sum.c').read_text()\nPath('build').mkdir(exist_ok=True)\n"
    "Path('build/kernel_built.py').write_text('ADDS = ' + repr('a + b' in text or 'total += b' in text) + '\\n')")]}
IMPORTS = {"name": "kernel-sum", "capabilities": ["kernel"], "compare": "output", "timeout": 60, "argv": [
    sys.executable, "-B", "-c", "import sys; sys.path.insert(0, 'build'); import kernel_built; print(kernel_built.ADDS)"]}


class GeneratedModuleTests(Built, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.manifest["checks"][-1] = dict(IMPORTS)

    def test_a_module_a_recipe_generates_into_build_is_generated_from_the_candidates_source(self):
        # Before: checks_passed, on the module the freeze had generated from the original's kernel.
        self.author(BROKEN)
        result = self.compared(prepare_checks=[GENERATE])
        self.assertEqual((result["outcome"], self.verdicts()), (
            "regressed", {"core-contract": "passed", "kernel-sum": "regressed"}), self.steps())

    def test_and_passes_for_a_kernel_that_adds(self):
        result = self.compared(prepare_checks=[GENERATE])
        self.assertEqual((result["outcome"], self.verdicts()["kernel-sum"]), ("checks_passed", "passed"), self.steps())
        self.assertEqual([step[:2] for step in self.steps()].count(("prepare_environment", "candidate")), 1)


@unittest.skipUnless(COMPILER, "needs a C compiler and a shell")
class DirectTests(Built, unittest.TestCase):
    """The check starts the built program itself, by its path in the tree, as a compiled project's checks do.

    Before: the baseline held the digest of the original's build among the check's frozen inputs and the
    place, size and time of its file as the check's environment. The candidate's worktree holds a build of
    its own, so the check was never run on a candidate (verification_inputs_changed, environment_changed), a
    job stopped at its first comparison, and one that wrote in parallel or as a pair stopped before it, at
    the first step that validated its checkpoint ("Checkpoint verification inputs changed").
    After: a job, whose own preparation builds each of its trees, records such a program as the tree's own,
    and holds no candidate to its bytes."""

    def setUp(self):
        super().setUp()
        self.manifest["checks"][-1] = dict(DIRECT)

    def test_a_broken_kernel_fails_the_check_that_starts_the_program_itself(self):
        self.author(BROKEN)
        result = self.compared(prepare_checks=[BUILD])
        self.assertEqual((result["outcome"], self.verdicts()), (
            "regressed", {"core-contract": "passed", "kernel-sum": "regressed"}), self.steps())

    def test_an_equal_kernel_passes_and_the_candidate_is_held_to_no_digest_of_the_program(self):
        result = self.compared(prepare_checks=[DECLARED])
        self.assertEqual((result["outcome"], self.verdicts()), (
            "checks_passed", {"core-contract": "passed", "kernel-sum": "passed"}), self.steps())
        self.assertNotIn("not_built", result)
        report = json.loads((self.job_dir / "attempts/1/verification.json").read_text())
        self.assertEqual(report["issues"], [])
        baseline = json.loads((self.job_dir / "baseline-result.json").read_text())
        original = verification._load_baseline(Path(baseline["original_baseline_path"]))
        recorded = original["verification_inputs"]["kernel-sum"]
        # The baseline holds the digest of the original's build beside the word that it is one (a bundle of this
        # baseline states those bytes); the comparison of the job's own candidate reads neither.
        self.assertEqual((sorted(recorded), recorded[PROGRAM]["built"], sorted(recorded[PROGRAM])),
                         ([PROGRAM, "tests/test_sum.c"], True, ["built", "files", "kind", "sha256"]))
        self.assertEqual(sorted(report["verification_inputs"]["kernel-sum"]), ["tests/test_sum.c"])
        self.assertIn("sha256", recorded["tests/test_sum.c"])  # the program's source is frozen as it was
        self.assertEqual(original["environment"]["executables"][PROGRAM], {"path": PROGRAM, "built": True})
        # Each tree holds a build of its own, and the checkpoint holds all the same.
        built = [(self.job_dir / tree / PROGRAM).read_bytes() for tree in ("original-worktree", "worktree")]
        self.assertNotEqual(*built)
        execution._validate_checkpoint(self.config)
        # The program's path is the verifier's still: no author's file is taken there.
        self.assertIn(PROGRAM, json.loads((self.job_dir / "rewrite-state.json").read_text())["protected_files"])
        # The job's binding names the program by its place: another build of it, and a build that left none,
        # change no binding (before the rule: the place, size and time of the file, so every build was another
        # environment, and evidence of the same code went stale with it).
        bound, program = ledger.environment(read_state(self.config)), self.job_dir / "worktree" / PROGRAM
        program.write_bytes(program.read_bytes() + b"\0")
        self.assertEqual(ledger.environment(read_state(self.config)), bound)
        program.unlink()
        self.assertEqual(ledger.environment(read_state(self.config)), bound)


NOT_COMPILING = '#include "sum.h"\nint kernel_sum(int a, int b) { return a + ; }\n'
# Compiles, and gives the function another name: the test program does not link, and the linker removes what it made.
NOT_LINKING = '#include "sum.h"\nint kernel_total(int a, int b) { return a + b; }\n'
PLANT = "#!/bin/sh\nexit 0\n"  # what an author puts where a check's program is
# The same recipe and check with the build where a save removes it (a directory integration deletes in).
ELSEWHERE = {**BUILD, "argv": ["sh", "-c", 'mkdir -p out && cc -O1 -o out/test-sum "$PWD/tests/test_sum.c" kernel/sum.c']}
REMOVED = {**WRAPPED, "argv": ["sh", "-c", "exec out/test-sum"]}
# And where integration neither copies nor deletes (an environment's directory, by its name).
RUNTIME = {**BUILD, "argv": ["sh", "-c", 'mkdir -p venv/bin && cc -O1 -o venv/bin/test-sum "$PWD/tests/test_sum.c" kernel/sum.c']}
# A recipe that builds anew, as a build that begins by removing its directory.
ANEW = {**BUILD, "argv": ["sh", "-c", "rm -rf build && " + BUILD["argv"][2]]}
# A recipe that is ended from outside beside a candidate whose kernel says so: the system ends its shell with a signal.
ENDED = {**BUILD, "argv": ["sh", "-c", "if grep -q ENDED kernel/sum.c; then kill -9 $$; fi; " + BUILD["argv"][2]]}
# A recipe that passes beside every tree and builds the program only from a kernel that keeps a total, as the
# original's does: the build files of a candidate that dropped the test's target build nothing for it.
DROPS = {**BUILD, "argv": ["sh", "-c", "mkdir -p build && if grep -q total kernel/sum.c; then cc -O1 -o %s "
                           '"$PWD/tests/test_sum.c" kernel/sum.c; else rm -f %s; fi' % (PROGRAM, PROGRAM)]}
# A build in place that also leaves an object under build/, as setup.py build_ext --inplace does: the program
# beside the source, where a save removes it, and the object where integration leaves files alone.
IN_PLACE = {**BUILD, "argv": ["sh", "-c", "mkdir -p build && cc -O1 -c -o build/sum.o kernel/sum.c && "
                              'cc -O1 -o kernel/test-sum "$PWD/tests/test_sum.c" build/sum.o']}
BESIDE = {**WRAPPED, "argv": ["sh", "-c", "exec kernel/test-sum"]}
NOT_BUILT = "candidate_not_built"
LIMIT = "candidate_preparation_limit_reached"


@unittest.skipUnless(COMPILER, "needs a C compiler and a shell")
class NotBuiltTests(Built, unittest.TestCase):
    """An author whose kernel does not compile: the candidate's preparation fails, twice, and the job goes on.

    A candidate that does not build is a wrong candidate, not an unmeasured one. Before: the worktree still
    held the program the freeze had built from the original's kernel, the check ran it, the comparison read
    checks_passed, the candidate's behavior counted as accepted, and only the delivery carried a gap. A first
    form of the rule called the comparison unverified (an issue, with the checks' own rows still passed) and
    only where files that Git ignores lay in two kinds of directory: a build into out/ whose program a check
    names, a build into an environment's directory and an author's file at the program's path passed all the
    same, and the job delivered at once, with author calls left. Now no check runs, every check has
    regressed for the reason candidate_not_built, and a repair follows."""

    def unbuilt(self, check, recipe, *kernels, extra=None, **options):
        self.manifest["checks"][-1] = dict(check)
        self.author(*(kernels or (NOT_COMPILING,)), extra=extra)
        result = self.compared(prepare_checks=[recipe], **options)
        steps = self.steps()
        self.assertEqual(steps[2:5], [*[("prepare_environment", "candidate", "failed")] * 2,  # once more, then on
                                      ("compare_behavior", None, "regressed")], steps)
        report = self.report()
        self.assertEqual((result["outcome"], result["not_built"], report["status"], report["issues"]),
                         ("regressed", NOT_BUILT, "regressed", []), steps)
        # No row reads passed: each check has failed without a program of its own, and says why.
        self.assertEqual({(row["name"], row["status"], row["reason"], row["current"]["status"]) for row in report["checks"]},
                         {(name, "regressed", NOT_BUILT, "failed") for name in ("core-contract", "kernel-sum")})
        self.assertNotIn("passed", [item["status"] for item in report["capability_results"]])
        self.assertEqual(result["failed_checks_total"], 2)
        advised = advice.advise(read_state(self.config))["next"]
        self.assertEqual((advised["action"], advised["reason"], advised["behavior_accepted"]),
                         ("behavior_repair", "retrying_failed_checks", False))
        # Said in the job's events: by the second failure, and by the comparison.
        events = {tuple(event.get("codes") or ()): event["message"]
                  for event in json.loads((self.job_dir / "public.json").read_text())["events"]}
        self.assertIn("the candidate counts as not built: every check of its comparison has regressed",
                      next(message for codes, message in events.items() if "candidate_preparation_given_up" in codes))
        self.assertEqual(events[("comparison_regressed", NOT_BUILT)],
                         "The full comparison of candidate-1 ran no check: the candidate's preparation did not pass, so "
                         "the candidate was not built and every retained check counts as failed (regressed).")
        return steps

    def test_a_kernel_that_does_not_compile_has_regressed_whatever_the_build_before_it_left(self):
        self.unbuilt(WRAPPED, BUILD)
        # The program the freeze built from the original's kernel is still there, and was not run.
        self.assertTrue((self.job_dir / "worktree" / PROGRAM).is_file())

    def test_and_so_where_the_check_starts_the_program_itself(self):
        self.unbuilt(DIRECT, BUILD)
        execution._validate_checkpoint(self.config)

    def test_and_where_the_program_is_the_verifiers_in_a_directory_a_save_deletes_in(self):
        # The path of a program a check names is the verifier's, so no save removes it: out/ still holds the
        # freeze's build. Before, a first form of this rule looked for an earlier build in build/ alone, found
        # none, and the check passed on that program.
        self.unbuilt({**DIRECT, "argv": ["out/test-sum"]}, ELSEWHERE)
        self.assertTrue((self.job_dir / "worktree/out/test-sum").is_file())

    def test_and_where_the_recipe_builds_into_a_directory_integration_never_touches(self):
        self.unbuilt({**WRAPPED, "argv": ["sh", "-c", "exec venv/bin/test-sum"]}, RUNTIME)
        self.assertTrue((self.job_dir / "worktree/venv/bin/test-sum").is_file())

    def test_and_where_an_author_put_a_file_at_the_path_of_a_shell_checks_program(self):
        # The author's file is taken into the candidate (a shell command names no file, so the path is nobody's),
        # the recipe then writes into a file of the candidate's, twice, and is undone. Before: checks_passed on
        # the planted file, with a kernel that subtracts.
        self.unbuilt(REMOVED, ELSEWHERE, BROKEN, extra={"out/test-sum": PLANT})
        self.assertEqual((self.job_dir / "worktree/out/test-sum").read_text(), PLANT)

    def test_and_after_the_author_call_for_the_build_left_the_files_as_they_were(self):
        # The recipe declares what it builds from, so one author call is made for the failure before anything is
        # compared. This author writes the same kernel again: the files are the ones the failed preparation ran
        # on, nothing built them, and nothing is prepared a third time.
        self.manifest["checks"][-1] = dict(WRAPPED)
        self.author(NOT_COMPILING)
        result = self.compared(prepare_checks=[DECLARED])
        steps = self.steps()
        self.assertEqual([step[0] for step in steps], ["run_agent", "save_candidate", "prepare_environment",
                                                      "prepare_environment", "run_agent", "save_candidate",
                                                      "compare_behavior"], steps)
        self.assertEqual((result["outcome"], result["not_built"]), ("regressed", NOT_BUILT), steps)

    def test_a_candidate_that_never_builds_is_repaired_to_the_owners_limit_and_each_repair_is_told_where(self):
        # Before, with a recipe that declares nothing: one comparison, then the delivery at once, "no executed
        # failure", after one of three author calls, and no author was ever told that the build had failed.
        self.manifest["checks"][-1] = dict(WRAPPED)
        self.author(NOT_COMPILING)
        self.begin(prepare_checks=[BUILD], max_attempts=3)
        self.assertIsNone(self.taken())
        steps = self.steps()
        self.assertEqual([step[0] for step in steps].count("run_agent"), 3, steps)  # the first, and two repairs
        compared = [step for step in steps if step[0] == "compare_behavior"]
        self.assertEqual({step[2] for step in compared}, {"regressed"}, steps)
        self.assertEqual(steps[-1][0], "deliver", steps)
        delivered = next(entry for entry in read_journal(self.job_dir) if entry["kind"] == "op" and entry["tool"] == "deliver")
        self.assertEqual((delivered["result"]["failed"], "candidate_preparation_not_passed" in delivered["result"]["gaps"]),
                         (True, True), delivered["result"])
        # The second call is a repair of a candidate that was not built: it is told the recipe and the line of
        # its own file at which the compiler placed its error, and no word of what the compiler wrote.
        told = self.told(2)
        self.assertEqual({item["failure_kind"] for item in told["failed_obligations"]}, {NOT_BUILT})
        failure = told["preparation_failure"]
        self.assertEqual(failure["recipes"], [{"id": "prepare-1", "status": "failed",
                                               "places": [{"where": "kernel/sum.c:2", "type": "error"}]}])
        self.assertIn("did not pass on the candidate these drafts are", failure["note"])
        self.assertIn(rewrite.NOT_BUILT, told["limitations"])
        self.assertNotIn("expected expression", json.dumps(told))
        self.assertNotIn("preparation_failure", self.told(1))
        # Each such repair is said in an event of its own; the build's own call for a scope was never made here.
        events = json.loads((self.job_dir / "public.json").read_text())["events"]
        said = [event["message"] for event in events if "candidate_not_built_repair" in (event.get("codes") or ())]
        self.assertEqual((len(said), said[0], [event for event in events
                                               if "candidate_preparation_author_call" in (event.get("codes") or ())]),
                         (2, "The configured agent repairs a candidate that was not built: it is told which preparation "
                             "recipes failed on it and at which lines of its own files their output places the errors.", []))

    def test_a_preparation_that_was_ended_from_outside_is_a_gap_and_no_regression(self):
        self.manifest["checks"][-1] = dict(WRAPPED)
        self.author(EQUAL + "/* ENDED */\n")
        result = self.compared(prepare_checks=[ENDED])
        steps = self.steps()
        self.assertEqual(steps[2:4], [("prepare_environment", "candidate", "failed")] * 2, steps)
        report = self.report()
        self.assertEqual((result["outcome"], result["not_built"], report["status"]), ("unverified", LIMIT, "unverified"), steps)
        self.assertEqual([issue["code"] for issue in report["issues"]], [LIMIT])
        self.assertEqual({(row["status"], row["current"]["status"], row["current"]["reason"]) for row in report["checks"]},
                         {("unverified", "not_run", LIMIT)})
        self.assertEqual(result["failed_checks_total"], 0)
        advised = advice.advise(read_state(self.config))["next"]
        self.assertEqual((advised["action"], advised["behavior_accepted"]), ("deliver", False))  # nothing to repair
        events = [event for event in json.loads((self.job_dir / "public.json").read_text())["events"]
                  if LIMIT in (event.get("codes") or ())]
        self.assertEqual([event["codes"][0] for event in events], ["candidate_preparation_failed", "comparison_unverified"])

    def test_a_build_in_place_that_leaves_objects_under_build_regresses_as_it_did_before_the_rule(self):
        # A job with none of the new things: the save removes the program beside the source, the build fails, and
        # the check that needs the program cannot pass. Main said regressed; the first form of the rule said
        # unverified, for the object the freeze's build had left under build/.
        self.manifest["checks"][-1] = dict(BESIDE)
        self.author(NOT_COMPILING)
        result = self.compared(prepare_checks=[IN_PLACE])
        self.assertTrue((self.job_dir / "worktree/build/sum.o").is_file())
        self.assertFalse((self.job_dir / "worktree/kernel/test-sum").exists())
        self.assertEqual((result["outcome"], self.report()["status"]), ("regressed", "regressed"), self.steps())

    def dropped(self, check):
        self.manifest["checks"][-1] = dict(check)
        self.author(EQUAL)
        result = self.compared(prepare_checks=[DROPS])
        steps = self.steps()
        self.assertEqual(steps[2:], [("prepare_environment", "candidate", "passed"),
                                     ("compare_behavior", None, "regressed")], steps)
        self.assertEqual((result["outcome"], self.verdicts(), "not_built" in result), (
            "regressed", {"core-contract": "passed", "kernel-sum": "regressed"}, False), steps)
        self.assertFalse((self.job_dir / "worktree" / PROGRAM).exists())
        execution._validate_checkpoint(self.config)
        self.assertEqual(advice.advise(read_state(self.config))["next"]["action"], "behavior_repair")
        return next(row for row in self.report()["checks"] if row["name"] == "kernel-sum")

    def test_a_preparation_that_passes_and_leaves_no_program_fails_the_check_that_starts_it(self):
        # The candidate's build passes and builds no test program (its build files dropped the target). Before,
        # with the program as the check's first word: "frozen inputs changed", and the job stopped.
        row = self.dropped(DIRECT)
        self.assertEqual((row["reason"], row["current"]["status"]), (NOT_BUILT, "failed"))

    def test_as_the_same_command_behind_a_shell_fails_for_a_program_that_is_not_there(self):
        row = self.dropped(WRAPPED)  # the shell's own status for it: the two forms end alike
        self.assertEqual((row.get("reason"), row["current"]["exit_code"]), (None, verification.NO_PROGRAM))

    def test_the_repair_of_a_build_that_passed_and_left_no_program_is_told_that_and_not_that_the_build_failed(self):
        # The repair that follows reads one failed obligation, and it says candidate_not_built: every obligation
        # this author reads says so, as after a build that failed. The limitation concluded from that that "the
        # build itself did not pass" and told the author to make it pass. What this feedback lacks is
        # preparation_failure (the job tells it of a build that did not pass), and the limitation goes by that.
        self.dropped(DIRECT)
        self.assertIsNotNone(self.taken(lambda step: step["tool"] == "run_agent"))
        told = self.told(2)
        self.assertEqual({item["failure_kind"] for item in told["failed_obligations"]}, {NOT_BUILT})
        self.assertEqual((told["controller_request"]["role"], "preparation_failure" in told), ("repair", False))
        limitation, = [text for text in told["limitations"] if text == rewrite.NOT_BUILT]
        self.assertIn("Where it has none and this call is a repair (controller_request.role) that is not one of a "
                      "group or of several at the same time, the build passed and left no program where such a check "
                      "starts one: your build files no longer build that program, or build it elsewhere.", limitation)
        self.assertNotIn("every obligation says so", limitation)


@unittest.skipUnless(COMPILER, "needs a C compiler and a shell")
class RepairedBuildTests(Built, unittest.TestCase):
    """A build that fails and leaves NO program: the linker removes its output when a name is missing, and a
    recipe that builds anew removed the directory first.

    Before, with the program as the check's first word: the comparison was unverified for a frozen input that
    had changed, the mainline stopped ("The comparison of candidate-1 saw frozen inputs change"), every later
    validation of the checkpoint raised "Checkpoint verification inputs changed", and no author was called.
    The same candidate behind a shell regressed, was repaired and delivered. The two forms end alike now."""
    # Every check had failed, so the repair's screen is of every check: one comparison, and a full one.
    STEPS = ["run_agent", "save_candidate", "prepare_environment", "prepare_environment", "compare_behavior",
             "run_agent", "save_candidate", "prepare_environment", "compare_behavior"]

    def repaired(self, check, recipe, kernel):
        self.manifest["checks"][-1] = dict(check)
        self.author(kernel, EQUAL)  # the first implementation does not build, the repair does
        result = self.compared(2, prepare_checks=[recipe], max_attempts=3)
        steps = self.steps()
        self.assertEqual(([step[0] for step in steps], [step[2] for step in steps][2:5], result["outcome"]),
                         (self.STEPS, ["failed", "failed", "regressed"], "checks_passed"), steps)
        first = self.report(1)
        self.assertEqual((first["status"], first["issues"], {row.get("reason") for row in first["checks"]}),
                         ("regressed", [], {NOT_BUILT}))
        execution._validate_checkpoint(self.config)
        return steps

    def test_a_kernel_that_does_not_link_regresses_and_is_repaired_with_the_program_as_the_first_word(self):
        self.repaired(DIRECT, BUILD, NOT_LINKING)
        # A linker names no line of a file: the repair is told the recipe that failed, and no place.
        self.assertEqual(self.told(2)["preparation_failure"]["recipes"], [{"id": "prepare-1", "status": "failed", "places": []}])

    def test_and_behind_a_shell(self):
        self.repaired(WRAPPED, BUILD, NOT_LINKING)

    def test_a_build_that_begins_anew_and_fails_regresses_and_is_repaired_with_the_program_as_the_first_word(self):
        self.repaired(DIRECT, ANEW, NOT_COMPILING)

    def test_and_behind_a_shell_too(self):
        self.repaired(WRAPPED, ANEW, NOT_COMPILING)


# A build that leaves the program as one of two names of one file, as cargo does (target/debug/<name> is a hard
# link of target/debug/deps/<name>-<hash>).
HARD = {**BUILD, "argv": ["sh", "-c", 'mkdir -p build/deps && cc -O1 -o build/deps/test-sum-1f2e '
                          '"$PWD/tests/test_sum.c" kernel/sum.c && ln -f build/deps/test-sum-1f2e ' + PROGRAM]}


@unittest.skipUnless(COMPILER and shutil.which("ln"), "needs a C compiler, a shell and ln")
class HardLinkedProgramTests(Built, unittest.TestCase):
    """The check starts a program that the build left as a hard link of its product.

    Before: the job ended at its seal, "Rewrite files must be ordinary non-linked files: test-sum": the path of
    a program a check names is the verifier's, and every file of the verifier's was held to being ordinary."""

    def setUp(self):
        super().setUp()
        self.manifest["checks"][-1] = dict(DIRECT)

    def test_the_job_seals_and_compares_a_candidate_on_its_own_build(self):
        self.author(BROKEN)
        result = self.compared(prepare_checks=[HARD])
        self.assertEqual((result["outcome"], self.verdicts()), (
            "regressed", {"core-contract": "passed", "kernel-sum": "regressed"}), self.steps())
        self.assertEqual((self.job_dir / "worktree" / PROGRAM).stat().st_nlink, 2)
        # The program's path is the verifier's still.
        self.assertIn(PROGRAM, json.loads((self.job_dir / "rewrite-state.json").read_text())["protected_files"])

    def test_an_authors_file_that_is_a_hard_link_is_refused_as_it_was(self):
        self.author(EQUAL, extra={"twin.py": None})  # a second name of the author's core.py
        self.begin(prepare_checks=[HARD])
        saved = self.taken(lambda step: step["tool"] == "save_candidate")
        self.assertEqual((saved["result"]["outcome"], "linked_file" in saved["result"]["codes"]), ("rejected", True),
                         saved["result"])


# The recipe as a build that keeps its products in a directory of its own and leaves a link to the program
# where the project's users start it (lz4's Makefile: tests/unittest -> .cache/multiconf/.../unittest).
LINKING = {**BUILD, "argv": ["sh", "-c", 'mkdir -p out/.objects && cc -O1 -o out/.objects/test-sum '
                             '"$PWD/tests/test_sum.c" kernel/sum.c && ln -sf .objects/test-sum out/test-sum']}
LINKED = {**DIRECT, "argv": ["out/test-sum"]}
# The same program behind a wrapper, as a later word of the command.
BEHIND = {**DIRECT, "argv": ["sh", "-c", 'exec "$@"', "sh", "out/test-sum"], "env": {"PATH": TOOLS}}


@unittest.skipUnless(COMPILER, "needs a C compiler and a shell")
class LinkedProgramTests(Built, unittest.TestCase):
    """The check starts a program that the build left as a link to its product.

    Before: the capture of the baseline ended the job, "Verification inputs cannot follow symlinks: out/test-sum"."""

    def setUp(self):
        super().setUp()
        self.manifest["checks"][-1] = dict(LINKED)

    def test_the_job_freezes_and_an_equal_kernel_passes(self):
        result = self.compared(prepare_checks=[LINKING])
        self.assertEqual((result["outcome"], self.verdicts()), (
            "checks_passed", {"core-contract": "passed", "kernel-sum": "passed"}), self.steps())
        self.assertTrue((self.job_dir / "worktree/out/test-sum").is_symlink())
        baseline = json.loads((self.job_dir / "baseline-result.json").read_text())
        original = verification._load_baseline(Path(baseline["original_baseline_path"]))
        self.assertEqual(sorted(original["verification_inputs"]["kernel-sum"]), ["tests/test_sum.c"])  # the link is no input
        self.assertEqual(original["environment"]["executables"]["out/test-sum"], {"path": "out/test-sum", "built": True})

    def test_a_broken_kernel_fails_the_check(self):
        self.author(BROKEN)
        result = self.compared(prepare_checks=[LINKING])
        self.assertEqual((result["outcome"], self.verdicts()["kernel-sum"]), ("regressed", "regressed"), self.steps())

    def test_the_link_may_stand_behind_a_wrapper_as_a_later_word_of_the_command(self):
        # The form of a project whose test program prints a format of its own: a converter in front, the program
        # as its argument. Before: "Verification inputs cannot follow symlinks: out/test-sum", one second into the
        # capture, for every link that was not the command's first word.
        self.manifest["checks"][-1] = dict(BEHIND)
        self.author(BROKEN)
        result = self.compared(prepare_checks=[LINKING])
        self.assertEqual((result["outcome"], self.verdicts()), (
            "regressed", {"core-contract": "passed", "kernel-sum": "regressed"}), self.steps())
        baseline = json.loads((self.job_dir / "baseline-result.json").read_text())
        original = verification._load_baseline(Path(baseline["original_baseline_path"]))
        self.assertEqual((sorted(original["verification_inputs"]["kernel-sum"]), original["environment"]["built_files"]),
                         (["tests/test_sum.c"], {"out/test-sum": "out/test-sum"}))
        self.assertEqual(self.report()["issues"], [])

    def test_an_authors_file_where_such_a_link_stood_is_never_passed(self):
        # The link is no input, so its path is nobody's: the author's file is taken into the candidate. This recipe
        # leaves what it finds there alone (as make does with a target that is there), so the preparation passes
        # and the check would start the author's file, which exits 0 whatever the kernel does. The environment's
        # record of the built files holds the place: Git no longer ignores what stands there.
        self.manifest["checks"][-1] = dict(BEHIND)
        self.author(BROKEN, extra={"out/test-sum": PLANT})
        leaves = {**LINKING, "argv": ["sh", "-c", LINKING["argv"][2].replace(
            "ln -sf .objects/test-sum out/test-sum", "{ [ -e out/test-sum ] || ln -s .objects/test-sum out/test-sum; }")]}
        result = self.compared(prepare_checks=[leaves])
        steps, report = self.steps(), self.report()
        self.assertEqual(steps[2:], [("prepare_environment", "candidate", "passed"), ("compare_behavior", None, "unverified")], steps)
        self.assertEqual((self.job_dir / "worktree/out/test-sum").read_text(), PLANT)
        self.assertIn("environment_changed", [issue["code"] for issue in report["issues"]])
        self.assertNotIn("passed", [item["status"] for item in report["capability_results"]])
        self.assertIs(advice.advise(read_state(self.config))["next"]["behavior_accepted"], False)

    def test_the_jobs_readiness_audit_reads_the_link_as_its_capture_did_once_the_preparation_has_run(self):
        # The page's form (a converter in front, the built link as a later word) in a job that audits its plan again
        # after its preparation ran in the original's worktree: every later plan of a freeze does (after a design,
        # after it settles what it leaves out), and so does a contract its owner authorizes. Before: the capture
        # read the link as the build's own and the trial said that nothing would be refused; the audit, asked
        # without the job's word, said "Verification inputs cannot follow symlinks: out/test-sum" for the check
        # (check_inputs_unavailable), the readiness was blocked, and the baseline was no behavior contract.
        from nanolize import check_trial, execution_readiness
        from nanolize.job_tools import acceptance, contract
        self.manifest["checks"][-1] = dict(BEHIND)
        self.compared(prepare_checks=[LINKING])
        original = freeze.original_root(self.job_dir, execution._progress(self.config))
        self.assertTrue((original / "out/test-sum").is_symlink())  # the preparation ran there
        plan = json.loads((self.job_dir / "plan.json").read_text())
        before = json.loads((self.job_dir / "execution-readiness.json").read_text())  # audited before any preparation
        self.assertEqual((before["status"], "kernel-sum" in before["coverage"]["usable_checks"]), ("ready", True), before["issues"])
        unread = lambda audit: [(issue["code"], issue["check"]) for issue in audit["issues"] if "inputs_unavailable" in issue["code"]]
        # The three ways a job audits a plan, each on the prepared original: the freeze's, the one of a contract
        # the owner authorizes (which saves it), and the coverage a controller observes.
        again = freeze._readiness(self.config, original, plan)
        self.assertEqual((again["status"], unread(again), again["coverage"]), ("ready", [], before["coverage"]))
        saved = contract.audit_readiness(self.config, original, plan)
        self.assertEqual((saved, json.loads((self.job_dir / "execution-readiness.json").read_text())), (again, again))
        self.assertEqual(acceptance.audit_coverage(self.config, plan, original)["outcome"], "ready")
        # The baseline is the job's behavior contract with the audit that was made after the preparation.
        self.assertEqual(freeze.baseline_problems(self.config, json.loads((self.job_dir / "baseline-result.json").read_text())), [])
        # The trial's question of the same tree is the same question: nothing refused, on either side.
        self.assertEqual(check_trial.prepared_inputs(original, plan)["refused"], [])
        # Without the job's word the audit is as strict as every reader outside a job: the link is refused.
        outside = execution_readiness.audit_execution_readiness(original, plan)
        self.assertEqual((outside["status"], unread(outside)), ("blocked", [("check_inputs_unavailable", "kernel-sum")]))
        self.assertIn("Verification inputs cannot follow symlinks: out/test-sum",
                      [issue["detail"] for issue in outside["issues"] if issue.get("check") == "kernel-sum"])
        # And a job that builds no tree of its own says no such word: a job without recipes, a fixed job.
        for config in ({**self.config, "prepare_checks": []}, {**self.config, "strategy": {"name": "fixed"}}):
            try:
                codes = {code for code, _ in unread(freeze._readiness(config, original, plan))}
            except execution_readiness.ReadinessBlocked as refusal:  # a fixed job's audit refuses what is not ready
                codes = set(refusal.issues)
            self.assertIn("check_inputs_unavailable", codes, config.get("strategy"))


def tree(root, ignore="build/\n.venv/\n/program\n"):
    """A repository whose build/program a "recipe" built: tests, a data file, a tool installed in the tree, and
    files that Git ignores: the program, a data file beside it, and a file of the program's name at the top."""
    for name, text in (("tests/check.sh", "#!/bin/sh\nexit 0\n"), ("tests/cases.txt", "2 3 5\n"),
                       ("core.py", "def value():\n    return 5\n"), (".gitignore", ignore),
                       ("build/program", "#!/bin/sh\nexit 0\n"), ("build/data.txt", "made by a recipe\n"),
                       (".venv/bin/tool", "#!/bin/sh\nexit 0\n"), ("program", "#!/bin/sh\nexit 0\n")):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
        (root / name).chmod(0o755 if text.startswith("#!") else 0o644)
    for arguments in (["init", "--quiet"], ["add", "."], ["-c", "user.name=Fixture", "-c",
                      "user.email=fixture@example.test", "commit", "--quiet", "-m", "A tree"]):
        subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)
    return root


class FrozenInputsTests(unittest.TestCase):
    """What a baseline records of the files a check's command names, and what it holds a tree to: in a job, which
    says of its own trees that its preparation builds them, and for every other reader."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = tree(Path(temporary.name).resolve() / "tree")

    def programs(self, *names, root=None, **options):
        """What a job is told of the first words ``names`` in its tree (verification.built_programs)."""
        return verification.built_programs(root or self.root, names, **options)

    def inputs(self, argv, root=None, job=True, **fields):
        """The inputs a baseline records of one check: a job's (which asks which first words its preparation
        built), or with ``job`` false any other capture's."""
        checks = verification._checks([{"name": "check", "argv": argv, "compare": "exit", **fields}])
        built = self.programs(*verification.built_words(checks), root=root) if job else None
        return verification._verification_inputs(root or self.root, checks, built=built)

    def held(self, recorded, name, text):
        """Whether the tree still holds ``recorded`` once ``name`` has other bytes (which are then put back)."""
        path, kept = self.root / name, (self.root / name).read_bytes()
        path.write_text(text)
        try:
            return verification._refresh_inputs(self.root, recorded) == recorded
        finally:
            path.write_bytes(kept)

    def test_a_job_records_the_program_its_preparation_built_as_built_and_holds_no_tree_of_its_own_to_it(self):
        recorded = self.inputs(["build/program", "tests/cases.txt", "build/data.txt"], inputs=["tests/check.sh"])
        entry = recorded["check"]["build/program"]
        self.assertEqual((entry["built"], sorted(entry)), (True, ["built", "files", "kind", "sha256"]))
        # What a job holds its own trees to: everything else the command names or the check declares, which is
        # frozen as it was (a test's source, a data file of the commit). A file the build left that the command
        # names after its first word is the tree's own as the program is: each tree's preparation makes it.
        held = verification.held_inputs(recorded)
        self.assertEqual((sorted(held["check"]), recorded["check"]["build/data.txt"]["built"]),
                         (["tests/cases.txt", "tests/check.sh"], True))
        for name in ("build/program", "build/data.txt"):
            self.assertTrue(self.held(held, name, "#!/bin/sh\nexit 0 # built again\n"), name)
        for name in ("tests/check.sh", "tests/cases.txt"):
            self.assertEqual((sorted(recorded["check"][name]), self.held(held, name, "changed\n")),
                             (["files", "kind", "sha256"], False), name)
        # A built file the owner declares among the check's inputs is frozen by its bytes, in a job too: the way
        # to hold a table the build generates where a check takes it for the expected value.
        declared = self.inputs(["build/program", "build/data.txt"], inputs=["build/data.txt"])
        self.assertEqual((sorted(declared["check"]["build/data.txt"]), sorted(verification.held_inputs(declared)["check"])),
                         (["files", "kind", "sha256"], ["build/data.txt"]))
        self.assertFalse(self.held(verification.held_inputs(declared), "build/data.txt", "made by another build\n"))
        # A candidate whose build left no program holds no changed input: that is its check's to say.
        (self.root / "build/program").unlink()
        self.assertEqual(verification._refresh_inputs(self.root, held), held)

    def test_every_other_reader_holds_a_tree_to_the_bytes_of_the_built_program(self):
        # Nothing outside a job builds a tree again: a stub where the program was is another input.
        recorded = self.inputs(["build/program"])
        self.assertEqual(verification._refresh_inputs(self.root, recorded), recorded)
        self.assertFalse(self.held(recorded, "build/program", "#!/bin/sh\nexit 0 # a stub\n"))
        program = self.root / "build/program"
        program.rename(self.root / "build/kept")
        self.assertNotEqual(verification._refresh_inputs(self.root, recorded), recorded)  # a tree without it
        os.symlink("kept", program)  # and a tree that holds a link there, to the same bytes
        self.assertNotEqual(verification._refresh_inputs(self.root, recorded), recorded)

    def test_without_the_jobs_word_nothing_is_built_and_git_is_never_asked(self):
        # A capture by hand: the record every file a command names always had, with no process started for it.
        checks = verification._checks([{"name": "check", "argv": ["build/program"], "compare": "exit"}])
        with patch.object(repository, "run_git", side_effect=AssertionError("Git was asked")):
            recorded = self.inputs(["build/program", "tests/cases.txt"], job=False)
            executable = verification._executable(self.root, "build/program")
            environment = verification._environment(self.root, checks)["executables"]
        self.assertEqual(sorted(recorded["check"]["build/program"]), ["files", "kind", "sha256"])
        self.assertEqual((sorted(executable), os.path.isabs(executable["path"]), environment),
                         (["mtime_ns", "path", "size"], True, {"build/program": executable}))
        self.assertEqual(verification.held_inputs(recorded), recorded)  # nothing a job would pass over

    def test_git_is_asked_once_for_all_the_first_words_and_not_at_all_for_one_that_cannot_be_such_a_program(self):
        # Before: one process for each check, every time an environment was read (57 checks: 24 seconds).
        names = ["build/program-%d" % index for index in range(20)]
        for name in names:
            shutil.copy(self.root / "build/program", self.root / name)
        with patch.object(repository, "run_git", wraps=repository.run_git) as asked:
            found = self.programs(*names, "tests/check.sh", "sh", "/bin/sh", ".venv/bin/tool")
            self.assertEqual((found, asked.call_count), ({name: name for name in names}, 1))
            checks = verification._checks([{"name": name, "argv": [name], "compare": "exit"} for name in names])
            environment = verification._environment(self.root, checks, found)["executables"]
            self.assertEqual((environment, asked.call_count), ({name: {"path": name, "built": True} for name in names}, 1))
            # A program of the machine, by a bare name or by a path outside the tree, and a tool in an environment
            # of the tree: no question. Nor for a script of the commit, where the caller knows the tree's files.
            self.assertEqual((self.programs("sh", "program", "/bin/sh", ".venv/bin/tool"), asked.call_count), ({}, 1))
            self.assertEqual((self.programs("tests/check.sh", known={"tests/check.sh": {}}), asked.call_count), ({}, 1))
            self.assertEqual((self.programs("tests/check.sh"), asked.call_count), ({}, 2))  # asked, and tracked

    def test_a_program_that_is_no_build_of_the_tree_is_frozen_as_before(self):
        for argv, fields in ((["tests/check.sh"], {}),            # a script of the commit
                             (["sh", "tests/cases.txt"], {}),     # a data file of the commit, after the first word
                             ([".venv/bin/tool"], {}),            # a tool installed in the tree, which Git ignores too
                             (["sh", ".venv/bin/tool"], {}),      # the same after the first word
                             (["build/program"], {"inputs": ["build/program"]}),  # one its owner declares as an input
                             (["sh", "-c", "build/program"], {}),  # code after -c is no path
                             (["sh", "program"], {})):            # a bare word, though the tree's top holds such a file
            with self.subTest(argv=argv, **fields):
                name = argv[-1]
                recorded = self.inputs(argv, **fields)
                self.assertEqual(verification.held_inputs(recorded), recorded)
                if argv[1:2] == ["-c"]:
                    self.assertEqual(recorded["check"], {})  # and names no file at all
                    continue
                self.assertEqual(sorted(recorded["check"][name]), ["files", "kind", "sha256"])
                self.assertFalse(self.held(recorded, name, "#!/bin/sh\nexit 1\n"))
        # And in a tree that is no repository, where nothing says what the commit holds.
        plain = self.root.parent / "plain"
        shutil.copytree(self.root, plain, ignore=shutil.ignore_patterns(".git"))
        self.assertNotIn("built", self.inputs(["build/program"], root=plain)["check"]["build/program"])

    def test_a_built_file_is_the_trees_own_at_any_place_of_the_command_and_the_environment_holds_its_place(self):
        # A converter in front with the program as its argument: the form of a project whose test program prints
        # a format of its own. Before, a built program that was not the first word was frozen by its bytes, which
        # no candidate has, and a link there ended the capture (two runs of one project lost their first job so).
        self.link("build/run", "objects/program")
        (self.root / "build/objects").mkdir()
        shutil.copy(self.root / "build/program", self.root / "build/objects/program")
        wrapper = ["sh", "-c", 'exec "$@"', "sh"]
        checks = verification._checks([{"name": "plain", "argv": [*wrapper, "build/program", "tests/cases.txt"], "compare": "exit"},
                                       {"name": "linked", "argv": [*wrapper, "build/run"], "compare": "exit"},
                                       {"name": "printed", "argv": [*wrapper, "build/run"], "compare": "output"}])
        self.assertEqual(verification.built_words(checks), ["sh", "build/program", "tests/cases.txt", "build/run"])
        with patch.object(repository, "run_git", wraps=repository.run_git) as asked:
            found = self.programs(*verification.built_words(checks), known={"tests/cases.txt": {}})
            recorded = verification._verification_inputs(self.root, checks, built=found)
            environment = verification._environment(self.root, checks, found)
            self.assertEqual(asked.call_count, 1)  # one question for every word of every check
        self.assertEqual(found, {"build/program": "build/program", "build/run": "build/run"})
        # The regular file is listed (its path stays the verifier's) and held to no bytes in a job; the link is
        # no input; a check that compares output lists nothing, as ever.
        self.assertEqual(({name: sorted(inputs) for name, inputs in recorded.items()}, recorded["plain"]["build/program"]["built"],
                          {name: sorted(inputs) for name, inputs in verification.held_inputs(recorded).items()}),
                         ({"plain": ["build/program", "tests/cases.txt"], "linked": [], "printed": []}, True,
                          {"plain": ["tests/cases.txt"], "linked": [], "printed": []}))
        # What holds the place of each: the environment names it, and a tree in which Git no longer ignores what
        # stands there (an author's file the candidate's commit holds) has another environment.
        self.assertEqual(environment["built_files"], {"build/program": "build/program", "build/run": "build/run"})
        self.assertNotIn("built_files", verification._environment(self.root, checks))  # no job's word: main's record
        (self.root / "build/run").unlink()
        (self.root / "build/run").write_text("#!/bin/sh\nexit 0\n")
        subprocess.run(["git", "add", "--force", "build/run"], cwd=self.root, check=True, capture_output=True)
        planted = self.programs("build/program", "build/run", there=False)
        self.assertEqual(verification._environment(self.root, checks, planted, there=False)["built_files"],
                         {"build/program": "build/program"})

    def test_a_bare_first_word_is_the_machines_program_also_where_the_tree_holds_an_ignored_file_of_that_name(self):
        # The tree's top holds an ignored, executable file named program: a command that says program starts
        # what the PATH holds, and one that says ./program starts the tree's.
        self.assertEqual(self.programs("program", "./program"), {"./program": "program"})
        self.assertNotIn("built", verification._executable(self.root, "program", {"PATH": "/nowhere"}, self.programs("program")))

    def test_the_environment_names_a_built_program_by_its_place_in_the_tree(self):
        found = self.programs("build/program")
        self.assertEqual(verification._executable(self.root, "build/program", None, found), {"path": "build/program", "built": True})
        # Two trees, two builds, one record: before, the path, the size and the time of each tree's own file.
        other = self.root.parent / "other"
        shutil.copytree(self.root, other)
        (other / "build/program").write_text("#!/bin/sh\nexit 0 # another build\n")
        checks = verification._checks([{"name": "check", "argv": ["build/program"], "compare": "output"}])
        first, second = (verification._environment(root, checks, self.programs("build/program", root=root))["executables"]
                         for root in (self.root, other))
        self.assertEqual((first, second), ({"build/program": {"path": "build/program", "built": True}},) * 2)
        # A script of the commit and a tool installed in the tree are the machine's files, as they were.
        for name in ("tests/check.sh", ".venv/bin/tool"):
            record = verification._executable(self.root, name, None, self.programs(name))
            self.assertEqual((sorted(record), os.path.isabs(record["path"])), (["mtime_ns", "path", "size"], True))

    def test_a_file_that_cannot_be_executed_is_no_program_of_the_originals_record_and_a_candidates_names_its_place(self):
        (self.root / "build/program").chmod(0o644)
        found = self.programs("build/program")
        self.assertEqual(verification._executable(self.root, "build/program", None, found), {"path": None})
        # A candidate's tree is read by the place alone (``there`` false): whatever its build left there, also
        # nothing, is no change of the environment. What a tree without the program shows is its check's to say.
        (self.root / "build/program").unlink()
        self.assertEqual(self.programs("build/program"), {})
        gone = self.programs("build/program", there=False)
        self.assertEqual((gone, verification._executable(self.root, "build/program", None, gone, there=False)),
                         ({"build/program": "build/program"}, {"path": "build/program", "built": True}))
        (self.root / "build/program").mkdir()  # something else there is no program's place
        self.assertEqual(self.programs("build/program", there=False), {})

    def link(self, name, text):
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        if (self.root / name).is_symlink():
            (self.root / name).unlink()
        os.symlink(text, self.root / name)

    def test_a_link_the_build_left_to_its_own_product_is_no_input_and_names_the_program_by_its_place(self):
        self.link("build/run", "objects/program")  # as a build links the program to where it keeps its products
        (self.root / "build/objects").mkdir()
        (self.root / "build/program").rename(self.root / "build/objects/program")
        self.assertEqual(self.inputs(["build/run", "tests/cases.txt"])["check"].keys(), {"tests/cases.txt"})
        self.assertEqual(verification._executable(self.root, "build/run", None, self.programs("build/run")),
                         {"path": "build/run", "built": True})
        # Without the job's word it is a link among a command's files, which no input may be.
        with self.assertRaisesRegex(verification.LinkedInputs, "cannot follow symlinks: build/run"):
            self.inputs(["build/run", "tests/cases.txt"], job=False)

    def test_a_link_that_is_not_the_builds_own_is_refused_as_it_was(self):
        outside = self.root.parent / "outside"
        outside.write_text("#!/bin/sh\nexit 0\n")
        outside.chmod(0o755)
        self.link("build/again", "program")
        self.link("build/linked", "../tests")
        for text, said in ((str(outside), "a file outside the tree"),
                           ("../../outside", "the same by a path that climbs out"),
                           ("../tests/check.sh", "a file of the commit: a test of the verifier's"),
                           ("again", "another link"),
                           ("../.venv/bin/tool", "a tool installed in the tree"),
                           ("linked/check.sh", "a file behind a linked directory")):
            with self.subTest(said=said):
                self.link("build/run", text)
                with self.assertRaisesRegex(verification.LinkedInputs, "cannot follow symlinks: build/run"):
                    self.inputs(["build/run"])
                record = verification._executable(self.root, "build/run", None, self.programs("build/run"))
                self.assertNotIn("built", record)  # the machine's record of what the link leads to, as before
        # A link Git does not ignore (one the commit could hold), at the first word or after it.
        self.link("tests/run", "../build/program")
        for argv in (["tests/run"], ["sh", "tests/run"]):
            with self.subTest(argv=argv), self.assertRaises(verification.LinkedInputs):
                self.inputs(argv)
        # The build's own link after the first word is taken as the first word is; refused without the job's word.
        self.link("build/run", "program")
        self.assertEqual(self.inputs(["sh", "build/run"])["check"], {})
        with self.assertRaises(verification.LinkedInputs):
            self.inputs(["sh", "build/run"], job=False)

    def test_the_program_a_check_names_is_listed_as_the_verifiers_also_where_the_build_left_it_as_a_hard_link(self):
        # Cargo leaves target/debug/<name> as a second name of target/debug/deps/<name>-<hash>. The seal lists the
        # verifier's files and holds each to being an ordinary one: a product of the preparation is none of them.
        os.link(self.root / "build/program", self.root / "build/program-1f2e")
        original = {"snapshot": {"files": {}}, "checks": [], "verification_inputs": self.inputs(["build/program", "tests/cases.txt"])}
        self.assertEqual(set(rewrite.protected_files(self.root, None, {}, original=original)) & {"build/program", "tests/cases.txt"},
                         {"build/program", "tests/cases.txt"})
        (self.root / "build/program").unlink()  # nor one that a candidate's build did not leave
        self.assertIn("build/program", rewrite.protected_files(self.root, None, {}, original=original))
        self.link("build/program", "program-1f2e")  # a link there is refused, as any link among the verifier's files
        with self.assertRaisesRegex(ValueError, "ordinary non-linked files: program"):
            rewrite.protected_files(self.root, None, {}, original=original)
        (self.root / "build/program").unlink()
        # Every other file of the verifier's that has a second name is refused as it was, and so is the same
        # program where no job said that its preparation built it.
        os.link(self.root / "tests/cases.txt", self.root / "tests/cases-twin.txt")
        with self.assertRaisesRegex(ValueError, "ordinary non-linked files: cases.txt"):
            rewrite.protected_files(self.root, None, {}, original=original)
        (self.root / "tests/cases-twin.txt").unlink()
        os.link(self.root / "build/program-1f2e", self.root / "build/program")
        by_hand = {**original, "verification_inputs": self.inputs(["build/program"], job=False)}
        with self.assertRaisesRegex(ValueError, "ordinary non-linked files: program"):
            rewrite.protected_files(self.root, None, {}, original=by_hand)


STUB = "#!/bin/sh\nexit 0  # a stub\n"


class OutsideAJobTests(unittest.TestCase):
    """Outside a job nothing builds a tree again, so nothing there passes over the bytes of a program.

    A first form of the rule recorded every ignored file at a check's first word as built, whoever captured the
    baseline: a comparison by hand of a tree edited in place, and a verification bundle, then passed on a stub
    that exits 0 where the program had been (main: unverified, for a changed input and a changed environment)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = tree(self.base / "tree")

    def summary(self, report):
        return (report["status"], sorted(issue["code"] for issue in report["issues"]),
                {check["name"]: check["status"] for check in report["checks"]})

    def test_a_comparison_by_hand_holds_a_tree_edited_in_place_to_the_bytes_of_the_program(self):
        checks = [{"name": "built", "argv": ["build/program"], "compare": "exit"}]
        baseline = self.base / "baseline.json"
        verification.capture_baseline(self.root, checks, output=baseline, allow_execution=True)
        recorded = json.loads(baseline.read_text())
        self.assertEqual(sorted(recorded["verification_inputs"]["built"]["build/program"]), ["files", "kind", "sha256"])
        self.assertEqual(sorted(recorded["environment"]["executables"]["build/program"]), ["mtime_ns", "path", "size"])
        self.assertEqual(self.summary(verification.verify_repository(self.root, baseline, allow_execution=True)),
                         ("checks_passed", [], {"built": "passed"}))
        (self.root / "core.py").write_text("def value():\n    return 6\n")
        (self.root / "build/program").write_text(STUB)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "--quiet",
                        "-am", "The candidate"], cwd=self.root, check=True, capture_output=True)
        self.assertEqual(self.summary(verification.verify_repository(self.root, baseline, allow_execution=True)),
                         ("unverified", ["environment_changed", "verification_inputs_changed"], {"built": "unverified"}))

    def test_a_bundle_of_a_jobs_baseline_states_the_bytes_of_the_built_program_and_holds_a_copy_to_them(self):
        from nanolize.capabilities import plan_capabilities
        from nanolize.capability_verification import capture_capability_baseline
        from nanolize.verification_bundle import export_verification_bundle, verify_verification_bundle
        manifest = {"schema_version": 1, "name": "Built example", "goal": "Keep the value",
                    "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}],
                    "checks": [{"name": "output", "argv": [sys.executable, "-B", "-c", "import core; print(core.value())"],
                                "compare": "output", "capabilities": ["core"], "runtime": {"python": True, "modules": ["core"]}},
                               {"name": "built", "argv": ["build/program"], "compare": "exit", "capabilities": ["core"]}]}
        # As a job captures the baseline of a tree its own recipes built (the job's word: _built).
        captured = capture_capability_baseline(self.root, plan_capabilities(self.root, manifest, 50), allow_execution=True,
                                               _built=True)
        original = verification._load_baseline(Path(captured["original_baseline_path"]))
        self.assertEqual((original["verification_inputs"]["built"]["build/program"]["built"],
                          original["environment"]["executables"]["build/program"]), (True, {"path": "build/program", "built": True}))
        # Before: the export raised for a record without a path of this machine, a job's seal wrote the bundle off
        # as unavailable, and nothing read that receipt. The bundle states what main's stated: the bytes.
        exported = export_verification_bundle(self.root, captured["baseline_path"], self.base / "bundle.json")
        stated = json.loads(Path(exported["bundle_path"]).read_text())["baseline"]
        self.assertEqual((sorted(stated["verification_inputs"]["built"]["build/program"]),
                          sorted(stated["environment"]["executables"]["build/program"])),
                         (["files", "kind", "sha256"], ["sha256", "size"]))

        def elsewhere(name, change=None, repository=True):
            other = self.base / name
            shutil.copytree(self.root, other, ignore=shutil.ignore_patterns(".nanolize", *(() if repository else (".git",))))
            if change:
                change(other)
            return self.summary(verify_verification_bundle(other, exported["bundle_path"], exported["bundle_sha256"],
                                                           allow_execution=True))
        passed = ("checks_passed", [], {"output": "passed", "built": "passed"})
        changed = ("unverified", ["environment_changed", "verification_inputs_changed"], {"output": "passed", "built": "unverified"})
        self.assertEqual(elsewhere("the-same-bytes"), passed)
        # A tree that is no repository (an unpacked archive) is held to the same bytes: nothing asks Git there.
        self.assertEqual(elsewhere("no-repository", repository=False), passed)
        self.assertEqual(elsewhere("a-stub", lambda other: (other / "build/program").write_text(STUB)), changed)
        self.assertEqual(elsewhere("without", lambda other: (other / "build/program").unlink()), changed)
        # The tree the baseline was captured in must still hold that build when the bundle is made.
        (self.root / "build/program").write_text(STUB)
        with self.assertRaisesRegex(ValueError, "Frozen check executable changed before portable export"):
            export_verification_bundle(self.root, captured["baseline_path"], self.base / "late.json")


class NotBuiltStateTests(unittest.TestCase):
    """job_tools.freeze.preparation_due and not_built, read from made-up journals whose checkpoint holds the
    candidate's files (the digest of a tree is read from there, and from each preparation's record)."""
    FILES = {"candidate": {"core.py": {"kind": "file", "sha256": "c" * 64, "mode": 0o644}},
             "original": {"core.py": {"kind": "file", "sha256": "0" * 64, "mode": 0o644}}}
    FAILED = {"status": "failed", "exit_code": 2}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job = Path(temporary.name).resolve()
        (self.job / "worktree").mkdir()
        self.records = {}

    def preparation(self, status="passed", tree="candidate", attempt=1, target="candidate", rows=None, started=None, **said):
        """A preparation on the journal: of the candidate's worktree, which held the files ``tree`` (None: a
        record without the digest, as a job that began before the rule wrote it), or of the original's."""
        rows = [{"status": "passed", "exit_code": 0}] if rows is None and status == "passed" else rows or [self.FAILED]
        record = {"prepared_files": [], "status": status, "recipes": ["prepare-1"], "results": rows,
                  **({"attempt": attempt} if attempt is not None else {}),
                  **({"tree_sha256": records.digest(self.FILES[tree])} if tree else {}), **said}
        identity = "preparation-%d" % (len(self.records) + 1)
        self.records[identity] = record
        return {**tools.op("prepare_environment", status, params={"target": target}),
                "artifacts": [{"id": identity, "kind": "preparation", "sha256": "0" * 64}],
                **({"started_at": started} if started else {})}

    def asked(self, *history, attempt=1, holds="candidate", config=None):
        """(preparation_due, not_built) of a job with that journal whose sealed candidate holds ``holds``."""
        config = {"job_dir": str(self.job), "job_id": "a" * 32, "strategy": {"name": "controller"},
                  "prepare_checks": [{"name": "build", "argv": ["true"]}], **(config or {})}
        state = tools.state("edited", attempt, config=config, ops=history)
        state = dataclasses.replace(state, checkpoint={**state.checkpoint, "candidate_tree": {
            "head": "0" * 40, "files": self.FILES[holds]}})
        with patch.object(freeze.ledger, "_content", side_effect=lambda _, reference: self.records[reference["id"]]):
            return freeze.preparation_due(state), freeze.not_built(state)

    def frozen(self, **said):
        """The freeze of a job: the original's preparation and the candidate's, on the original's files, and the
        save of the first candidate."""
        return (self.preparation(target="original", attempt=None, tree=None),
                self.preparation(attempt=None, tree="original", **said), tools.op("save_candidate"))

    def test_a_candidate_is_due_for_the_files_no_preparation_ran_on_and_not_under_the_rule_a_job_began_with(self):
        changed = {"missing": [], "failed": False, "changed": True}
        self.assertEqual(self.asked(*self.frozen()), (changed, None))
        self.assertEqual(self.asked(*self.frozen(), holds="original"), (None, None))  # the files the freeze prepared
        self.assertEqual(self.asked(self.preparation()), (None, None))  # prepared as it stands
        # A job that began before the rule: its records hold no digest, and nothing is due for one (before this
        # test such a record could be read as other files, and nothing said so).
        old = (self.preparation(target="original", attempt=None, tree=None), self.preparation(attempt=None, tree=None),
               tools.op("save_candidate"))
        self.assertEqual(self.asked(*old), (None, None))

    def test_in_a_fork_a_preparation_of_before_the_fork_is_none_of_its_worktree_whatever_files_it_ran_on(self):
        # A fork's worktrees are made anew and hold nothing a recipe built. Before: its source job had prepared
        # these very files, the digests were equal, nothing was due, and the fork's candidate was compared with
        # nothing built.
        fork = {"fork_of": {"job_id": "b" * 32, "time": "2026-01-02T00:00:00+00:00"}}
        before = self.preparation(started="2026-01-01T12:00:00+00:00")
        self.assertEqual(self.asked(before, config=fork)[0], {"missing": [], "failed": False, "changed": True})
        self.assertEqual(self.asked(before)[0], None)  # the same journal in a job that is no fork
        after = self.preparation(started="2026-01-03T12:00:00+00:00")
        self.assertEqual(self.asked(before, after, config=fork)[0], None)  # prepared in the fork itself
        old = self.preparation(started="2026-01-01T12:00:00+00:00", tree=None)
        self.assertEqual(self.asked(old, config=fork)[0], None)  # a record without the digest keeps its rule

    def test_a_candidate_whose_preparation_failed_twice_was_not_built(self):
        twice = (self.preparation("failed"), self.preparation("failed"))
        self.assertEqual(self.asked(*self.frozen(), *twice), (None, {"ended": "failed"}))
        # After the first failure one more is due, and nothing is said of the candidate yet.
        self.assertEqual(self.asked(*self.frozen(), twice[0]), ({"missing": [], "failed": True}, None))
        # No preparation ever passed in this worktree (the freeze's failed there too): not built either.
        self.assertEqual(self.asked(*self.frozen(status="failed"), *twice)[1], {"ended": "failed"})
        # A recipe that changed the candidate's source, with no recipe that failed by itself.
        strayed = self.preparation("failed", rows=[{"status": "passed", "exit_code": 0}], changed_source=True)
        self.assertEqual(self.asked(*self.frozen(), strayed, strayed)[1], {"ended": "failed"})

    def test_a_preparation_that_was_ended_from_outside_says_nothing_of_the_candidate(self):
        for row in ({"status": "timed_out", "exit_code": None}, {"status": "limit_exceeded", "exit_code": -9},
                    {"status": "output_limit_exceeded", "exit_code": 0}, {"status": "execution_failed", "exit_code": None},
                    {"status": "failed", "exit_code": -9}, {"status": "failed", "exit_code": 137}):
            with self.subTest(**row):
                ended = self.preparation("failed", rows=[row])
                self.assertEqual(self.asked(*self.frozen(), ended, ended), (None, {"ended": "limit"}))
        # One recipe that failed by itself beside one that was ended: still nothing known.
        mixed = self.preparation("failed", rows=[self.FAILED, {"status": "timed_out", "exit_code": None}])
        self.assertEqual(self.asked(*self.frozen(), mixed, mixed)[1], {"ended": "limit"})
        # One the owner excluded where it cannot run did not run, and decides nothing.
        excluded = self.preparation("failed", rows=[self.FAILED, {"status": "not_run", "reason": "excluded_cannot_run_here"}])
        self.assertEqual(self.asked(*self.frozen(), excluded, excluded)[1], {"ended": "failed"})

    def test_where_nothing_says_that_the_candidate_is_wrong_a_failed_preparation_is_what_it_was(self):
        twice = (self.preparation("failed"), self.preparation("failed"))
        # A failed call by hand after a preparation of these very files that passed: they were built.
        self.assertEqual(self.asked(*self.frozen(), self.preparation(), self.preparation("failed")), (None, None))
        # A job that began before the rule: neither the record that failed nor the one that passed holds a digest.
        old = self.preparation("failed", tree=None)
        self.assertEqual(self.asked(self.preparation(target="original", attempt=None, tree=None),
                                    self.preparation(attempt=None, tree=None), tools.op("save_candidate"), old, old), (None, None))
        self.assertEqual(self.asked(self.preparation(target="original", attempt=None, tree=None),
                                    self.preparation(attempt=None, tree=None), tools.op("save_candidate"), *twice)[1], None)
        self.assertEqual(self.asked(*self.frozen(), old, old)[1], None)
        # The recipes did not pass on the original either: they fail for the machine or for themselves.
        failing = (self.preparation("failed", target="original", attempt=None, tree=None), *self.frozen()[1:])
        self.assertEqual(self.asked(*failing, *twice), (None, None))
        # No recipes, and a fixed job's one worktree.
        self.assertEqual(self.asked(*self.frozen(), *twice, config={"prepare_checks": []}), (None, None))
        self.assertEqual(self.asked(*self.frozen(), *twice, config={"strategy": {"name": "fixed"}}), (None, None))

    def test_the_tools_that_observe_a_candidate_refuse_while_it_holds_other_files_than_were_prepared(self):
        config = {"job_dir": str(self.job), "job_id": "a" * 32, "strategy": {"name": "controller"},
                  "prepare_checks": [{"name": "build", "argv": ["true"]}]}
        state = tools.state("edited", 1, config=config, ops=self.frozen())
        state = dataclasses.replace(state, checkpoint={**state.checkpoint, "candidate_tree": {
            "head": "0" * 40, "files": self.FILES["candidate"]}})
        with patch.object(freeze.ledger, "_content", side_effect=lambda _, reference: self.records[reference["id"]]):
            said = verify._unprepared(state)
        self.assertIn("The candidate holds other files than its last preparation ran on (a save since), so what the "
                      "owner's recipes built there is of other code", said)
        self.assertIn("Run prepare_environment with target candidate first", said)
        self.assertNotIn("lacks", said)

    def test_the_comparisons_event_says_that_a_candidate_was_not_built(self):
        result = {"outcome": "regressed", "scope": "full", "failures": 3, "failed_checks_total": 3, "not_built": NOT_BUILT}
        self.assertEqual(outcome_event("compare_behavior", result, "candidate-2"), (
            "The full comparison of candidate-2 ran no check: the candidate's preparation did not pass, so the "
            "candidate was not built and every retained check counts as failed (regressed).",
            ["comparison_regressed", NOT_BUILT]))
        self.assertEqual(outcome_event("compare_behavior", {**result, "outcome": "unverified", "not_built": LIMIT}, "candidate-2"), (
            "The full comparison of candidate-2 ran no check: the candidate's preparation was ended for a limit or "
            "could not be started, so nothing is known of the candidate (unverified).", ["comparison_unverified", LIMIT]))
        # Any other word there is none of the job's, and a comparison without it is said as it was.
        said = outcome_event("compare_behavior", {**result, "not_built": "anything"}, "candidate-2")
        self.assertEqual(said, outcome_event("compare_behavior", {key: value for key, value in result.items()
                                                                  if key != "not_built"}, "candidate-2"))
        self.assertEqual(said[1], ["comparison_regressed"])


# The recipe of a project whose build leaves links: a program, a link to it where its users start it (the build's
# own, which Git ignores as it ignores the program), and a link to a file of the commit.
LINKS = ("import os\nos.makedirs('build', exist_ok=True)\n"
         "open('build/program.py', 'w').write('print(5)\\n')\n"
         "open('build/libvalue.so', 'w').write('built once')\n"
         "for name, text in (('build/run.py', 'program.py'), ('build/cases', '../tests/cases.txt')):\n"
         "    os.path.lexists(name) or os.symlink(text, name)\n")
STARTS = "import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-B', *sys.argv[1:]]))"


class TrialWarningTests(unittest.TestCase):
    """What a review's receipt warns of from the latest trial of its commit, in words that hold for every review."""

    def test_the_warnings_point_to_the_scope_check_only_where_a_review_has_one(self):
        # Both warnings ended "and scope_check.readiness.main lists them" (or "the checks"). They are given
        # whatever the review; the receipt has a scope check only where the review was started with one, which
        # the tool always does and the command line does not: a host of such a review looked for a field its
        # receipt does not have.
        import inspect

        from nanolize import execution_server
        tried = {"prepared_inputs": {"status": "refused", "refused": [
                     {"check": "cases", "detail": "Verification inputs cannot follow symlinks: build/cases"}]},
                 "tree_changes": {"status": "changed", "files": [{"path": "left.txt"}], "checks": ["tidy"]}}
        inputs, tree = execution_server._trial_warnings(tried)
        self.assertTrue(inputs.endswith("the trial's record names each (trial.prepared_inputs), and "
                                        "scope_check.readiness.main lists them where the review was started with a "
                                        "scope check."), inputs)
        self.assertTrue(tree.endswith("the trial's record names each file with its checks (trial.tree_changes), and "
                                      "scope_check.readiness.main lists the checks where the review was started with a "
                                      "scope check."), tree)
        # A review is started without a scope check unless its caller asks for one.
        self.assertIsNone(inspect.signature(execution_server.start_execution_review).parameters["scope_check"].default)


class TrialInputsTests(unittest.TestCase):
    """The trial before a job asks, of the tree its recipes prepared, what the capture of a job's baseline would
    refuse of the checks' inputs there.

    Before: two runs of one project each lost their first job one second into its capture ("Verification inputs
    cannot follow symlinks"), after a trial in which every check had passed: the readiness audit of a review
    reads the checkout, where no recipe has run and the link is not there."""

    def setUp(self):
        from nanolize import check_executor
        from nanolize.capabilities import plan_capabilities
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root, self.state = self.base / "repo", self.base / "state"
        # A trial samples one check of a capability: each check here has a capability of its own.
        for name, text in (("core.py", "def value():\n    return 5\n"), ("tests/cases.txt", "5\n"), ("settings.txt", "plain\n"),
                           *((name + ".py", "NAME = %r\n" % name) for name in ("behind", "cases", "tidy", "rebuilds")),
                           ("tests/read.py", "import sys; sys.exit(0 if open(sys.argv[1]).read() == '5\\n' else 1)\n"),
                           (".gitignore", "build/\n")):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for arguments in (["init", "--quiet"], ["add", "."], ["-c", "user.name=Fixture", "-c",
                          "user.email=fixture@example.test", "commit", "--quiet", "-m", "A tree"]):
            subprocess.run(["git", *arguments], cwd=self.root, check=True, capture_output=True)
        check = lambda name, *argv, **more: {"name": name, "argv": [sys.executable, "-B", *argv], "capabilities": [name],
                                             "timeout": 60, **more}
        self.checks = {
            # What the capability prints, the build's own link behind a starter, a link the build left to a file
            # of the commit, and two checks that change the tree they run in: one rewrites a file of the commit
            # and leaves a file Git does not ignore, one writes a native binary of the build anew.
            "printed": check("printed", "-c", "import core; print(core.value())", compare="output"),
            "behind": check("behind", "-c", STARTS, "build/run.py"),
            "cases": check("cases", "tests/read.py", "build/cases"),
            "tidy": check("tidy", "-c", "open('settings.txt', 'w').write('tidied\\n'); open('left.txt', 'w').write('x')"),
            "rebuilds": check("rebuilds", "-c", "open('build/libvalue.so', 'w').write('built again')")}
        self.planned = lambda *names: plan_capabilities(self.root, {
            "schema_version": 1, "name": "Built example", "goal": "Keep the value",
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             *({"id": name, "label": name.title(), "parent": "app",
                                "paths": ["core.py" if name == "printed" else name + ".py"]} for name in names)],
            "checks": [self.checks[name] for name in names]}, excluded=[])
        self.plan = self.planned("printed", "behind", "cases")
        self.recipe = {"name": "build", "argv": [sys.executable, "-B", "-c", LINKS], "timeout": 60}
        patcher = patch.dict(os.environ, {check_executor.ENVIRONMENT: "local"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def trial(self, plan=None, **settings):
        from nanolize import check_trial
        return check_trial.run(self.root, plan or self.plan, allow_execution=True,
                               settings={"state_root": str(self.state), "run_seconds": 300, **settings})

    def latest(self, record, plan=None):
        from nanolize import check_trial
        return check_trial.latest(Path(record["record_path"]).parents[2], self.root, record["git_head"],
                                  (plan or self.plan).get("manifest_sha256"))

    def test_a_check_whose_inputs_a_jobs_capture_would_refuse_is_a_finding_of_the_trial_and_of_the_reviews_receipt(self):
        from nanolize import check_trial, execution_server, scope_check
        record = self.trial(prepare_checks=[self.recipe])
        # Every item passed, the check behind the link too: the trial of the checks alone had nothing to say.
        self.assertEqual((record["status"], record["summary"]["failed"], record["summary"]["not_tried"]), ("completed", 0, 0),
                         record["items"])
        refused = [{"check": "cases", "paths": ["build/cases"], "detail": "Verification inputs cannot follow symlinks: build/cases"}]
        self.assertEqual(record["prepared_inputs"], {"status": "refused", "checks": 3, "refused": refused, "refused_count": 1})
        self.assertEqual((record["summary"]["checks_inputs_refused"], record["summary"]["checks_inputs_refused_count"]),
                         (["cases"], 1))
        # These checks leave the tree as they find it, and the trial says that too. What a run leaves in a cache
        # (an interpreter's, of the import probe here) is nothing a job binds, and is said of no item.
        self.assertEqual((record["tree_changes"], record["summary"]["checks_changing_tree"]),
                         ({"status": "unchanged", "files": [], "files_count": 0, "checks": []}, []))
        self.assertEqual([item["name"] for item in record["items"] if "tree_changes" in item], [])
        # What the review's receipt carries of it: the trial in brief, the readiness of the main job, a warning.
        tried = self.latest(record)
        self.assertEqual(tried["prepared_inputs"], {"status": "refused", "refused": refused, "refused_count": 1})
        audit = scope_check.readiness(self.root, self.plan, draft=False)["main"]
        told = scope_check.readiness(self.root, self.plan, draft=False, trial=tried)["main"]
        named = [{"code": "check_inputs_unavailable_after_preparation", "check": "cases"}]
        self.assertEqual((told["status"], told["issues"], told["refuses_submission"]),
                         ("blocked", [*audit["issues"], *named], audit["refuses_submission"]))
        # An audit that is ready by itself is not ready while the trial's finding stands.
        with patch("nanolize.execution_readiness.audit_execution_readiness",
                   return_value={"status": "ready", "issues": [], "notes": []}):
            self.assertEqual([scope_check.readiness(self.root, self.plan, draft=False, trial=found)["main"]["status"]
                              for found in (None, {"prepared_inputs": {"refused": []}}, tried)], ["ready", "ready", "blocked"])
        said, = execution_server._trial_warnings(tried)
        self.assertIn("found 1 check whose inputs the capture of a job's baseline refuses in the tree the preparation "
                      "recipes leave (cases: Verification inputs cannot follow symlinks: build/cases)", said)
        self.assertEqual(execution_server._trial_warnings({"prepared_inputs": {"status": "read", "refused": []},
                                                           "tree_changes": {"status": "unchanged", "files": [], "checks": []}}), [])
        self.assertEqual(execution_server._trial_warnings(None), [])

    def test_a_check_that_changes_the_tree_it_runs_in_is_a_finding_of_the_trial_and_of_the_reviews_receipt(self):
        # Before: a job lost its capture two minutes in ("The original's inputs or environment changed during its
        # baseline capture (tree)"): an option in the checks' environment let the first check rewrite a tracked
        # file. The trial had run the same checks in its own tree, every one passed, and it said nothing.
        from nanolize import check_trial, execution_server, scope_check
        plan = self.planned("printed", "behind", "tidy", "rebuilds")
        record = self.trial(plan, prepare_checks=[self.recipe])
        self.assertEqual((record["status"], record["summary"]["failed"]), ("completed", 0), record["items"])
        changes = record["tree_changes"]
        self.assertEqual(changes, {"status": "changed", "files_count": 3, "checks": ["tidy"], "detail": check_trial.ENDS_CAPTURE,
                                   "files": [{"path": "left.txt", "kind": "tree", "checks": ["tidy"]},
                                             {"path": "settings.txt", "kind": "tree", "checks": ["tidy"]},
                                             # No one check can be named for what Git ignores: the file is.
                                             {"path": "build/libvalue.so", "kind": "native", "checks": []}]})
        items = {item["name"]: item for item in record["items"]}
        self.assertEqual((items["tidy"]["tree_changes"], items["tidy"]["tree_changes_count"], "tree_changes" in items["behind"]),
                         (["left.txt", "settings.txt"], 2, False))
        self.assertEqual((record["summary"]["checks_changing_tree"], record["summary"]["files_changed_by_checks"]), (["tidy"], 3))
        self.assertEqual((self.root / "settings.txt").read_text(), "plain\n")  # the trial's tree, never the checkout
        tried = self.latest(record, plan)
        self.assertEqual(tried["tree_changes"], {key: changes[key] for key in ("status", "files", "files_count", "checks")})
        audit = scope_check.readiness(self.root, plan, draft=False)["main"]
        told = scope_check.readiness(self.root, plan, draft=False, trial=tried)["main"]
        self.assertEqual((told["status"], told["issues"]),
                         ("blocked", [*audit["issues"], {"code": "check_changes_original", "check": "tidy"}]))
        with patch("nanolize.execution_readiness.audit_execution_readiness",
                   return_value={"status": "ready", "issues": [], "notes": []}):
            self.assertEqual([scope_check.readiness(self.root, plan, draft=False, trial=found)["main"]["status"]
                              for found in (None, tried)], ["ready", "blocked"])
        said, = execution_server._trial_warnings(tried)
        self.assertIn("found that its checks changed the tree they ran in (tidy): left.txt, settings.txt, build/libvalue.so. "
                      "A job binds the original's tree before and after the checks of its baseline capture and ends for "
                      "such a change", said)
        # Where no check can be named (a native binary alone), the readiness says it without one.
        alone = {"tree_changes": {"status": "changed", "files": [changes["files"][2]], "files_count": 1, "checks": []}}
        self.assertEqual(check_trial.readiness_issues(alone), [{"code": "check_changes_original"}])
        self.assertEqual(check_trial.readiness_issues(None), [])

    def test_a_trial_whose_tree_no_recipe_prepared_says_nothing_of_it(self):
        # Without recipes the tree is the checkout, which the review's own audit reads; after a recipe that failed
        # the tree is not what a job's capture finds.
        self.assertNotIn("prepared_inputs", self.trial())
        fails = {**self.recipe, "argv": [sys.executable, "-B", "-c", LINKS + "raise SystemExit(1)\n"]}
        record = self.trial(prepare_checks=[fails])
        self.assertNotIn("prepared_inputs", record)
        self.assertNotIn("checks_inputs_refused", record["summary"])

    def test_the_question_is_the_captures_own_and_takes_the_builds_own_link_as_a_job_does(self):
        from nanolize import check_trial
        subprocess.run([sys.executable, "-B", "-c", LINKS], cwd=self.root, check=True)
        found = check_trial.prepared_inputs(self.root, self.plan)
        self.assertEqual((found["status"], [entry["check"] for entry in found["refused"]]), ("refused", ["cases"]))
        os.unlink(self.root / "build/cases")
        shutil.copy(self.root / "tests/cases.txt", self.root / "build/cases")  # a file the build made: read
        self.assertEqual(check_trial.prepared_inputs(self.root, self.plan),
                         {"status": "read", "checks": 3, "refused": [], "refused_count": 0})
        # A tree that is no Git checkout cannot tell what the build left from what the commit holds.
        plain = self.base / "plain"
        shutil.copytree(self.root, plain, ignore=shutil.ignore_patterns(".git"), symlinks=True)
        self.assertEqual(check_trial.prepared_inputs(plain, self.plan)["status"], "not_tried")

    def refusals(self, audit):
        return sorted((issue["code"], issue["check"]) for issue in audit["issues"] if "inputs_unavailable" in issue["code"])

    def test_the_audit_of_a_job_refuses_in_a_prepared_tree_what_the_trial_refuses_there_and_nothing_else(self):
        # Before: the audit asked without the job's word. In the tree the recipes left it refused the build's own
        # link behind a starter (the form the skill's page gives), which the capture and the trial both read.
        from nanolize import check_trial, execution_readiness
        subprocess.run([sys.executable, "-B", "-c", LINKS], cwd=self.root, check=True)
        audit = execution_readiness.audit_execution_readiness
        trial = [entry["check"] for entry in check_trial.prepared_inputs(self.root, self.plan)["refused"]]
        self.assertEqual((trial, self.refusals(audit(self.root, self.plan, built=True))),
                         (["cases"], [("check_inputs_unavailable", "cases")]))
        # The capture of such a job reads what the audit lets through and stops at what it refuses.
        checks = {check["name"]: check for check in self.plan["manifest"]["checks"]}
        programs = verification.job_programs(self.root, list(checks.values()), True)
        self.assertEqual(sorted(verification._verification_inputs(self.root, [checks["behind"]], built=programs)["behind"]), [])
        with self.assertRaisesRegex(verification.LinkedInputs, "build/cases"):
            verification._verification_inputs(self.root, list(checks.values()), built=programs)
        # Outside a job the audit is as strict as the reader is there: both links are refused, as by a capture by hand.
        self.assertEqual(self.refusals(audit(self.root, self.plan)),
                         [("check_inputs_unavailable", "behind"), ("check_inputs_unavailable", "cases")])
        with self.assertRaisesRegex(verification.LinkedInputs, "build/run.py"):
            verification._verification_inputs(self.root, [checks["behind"]])
        self.assertIsNone(verification.job_programs(self.root, list(checks.values()), False))
        # In the checkout before any preparation nothing is refused, with the word or without it.
        shutil.rmtree(self.root / "build")
        self.assertEqual((self.refusals(audit(self.root, self.plan)), self.refusals(audit(self.root, self.plan, built=True))), ([], []))

    def test_the_seals_rule_reaches_a_check_that_names_a_built_link_after_the_preparation_as_before_it(self):
        # The audit lists what each check reads with the same word. Without it, a check whose command names the
        # build's own link is one whose names cannot be listed once the preparation has run, and the seal's rule
        # (no check freezes production source as its own oracle) was applied to it in the checkout and not in the
        # job's own tree.
        from nanolize import execution_readiness
        self.checks["behind"] = {**self.checks["behind"], "inputs": ["behind.py"]}  # its capability's own source
        plan = self.planned("printed", "behind", "cases")

        def frozen(**word):
            audit = execution_readiness.audit_execution_readiness(self.root, plan, **word)
            return [issue["check"] for issue in audit["issues"] if issue["code"] == "check_freezes_production_source"]
        self.assertEqual((frozen(), frozen(built=True)), (["behind"], ["behind"]))
        subprocess.run([sys.executable, "-B", "-c", LINKS], cwd=self.root, check=True)
        self.assertEqual(frozen(built=True), ["behind"])

    def test_the_trial_and_the_audit_ask_one_question_so_neither_can_refuse_what_the_other_reads(self):
        # By construction: whatever the one question answers is what both say, of the same checks.
        from nanolize import check_trial, execution_readiness
        subprocess.run([sys.executable, "-B", "-c", LINKS], cwd=self.root, check=True)
        asked = []

        def answer(root, checks, programs=None, whole=None):
            asked.append((sorted(check["name"] for check in checks), sorted(programs or ()), whole))
            return {"printed": ValueError("made up")}
        with patch.object(verification, "unread_inputs", side_effect=answer):
            found = check_trial.prepared_inputs(self.root, self.plan)
            audit = execution_readiness.audit_execution_readiness(self.root, self.plan, built=True)
        self.assertEqual(found["refused"], [{"check": "printed", "paths": [], "detail": "made up"}])
        self.assertEqual([(issue["code"], issue["check"], issue["detail"]) for issue in audit["issues"]
                          if "inputs_unavailable" in issue["code"]], [("check_inputs_unavailable", "printed", "made up")])
        # Both asked of every check of the plan, with the same answer of Git for the words of their commands. The
        # trial opens every input, as the capture does; the audit opens those of the checks it counts.
        # (build/cases leads to a file of the commit: no product of the build, and so none of Git's answer.)
        names, built = ["behind", "cases", "printed"], ["build/run.py"]
        self.assertEqual(asked, [(names, built, None), (names, built, {"behind", "cases", "printed"})])
        # So what the audit refuses of a tree is among what the trial refuses of it. A file too large to fingerprint
        # is one that only a reader who opens it refuses: the trial names it for every check, as the capture would.
        os.unlink(self.root / "build/cases")
        shutil.copy(self.root / "tests/cases.txt", self.root / "build/cases")
        with patch.object(verification, "MAX_INPUT_BYTES", 1):
            trial = check_trial.prepared_inputs(self.root, self.plan)["refused"]
            refused = self.refusals(execution_readiness.audit_execution_readiness(self.root, self.plan, built=True))
        self.assertEqual(([entry["check"] for entry in trial], refused), (["cases"], [("check_inputs_unavailable", "cases")]))
        self.assertIn("Cannot completely fingerprint verification inputs for check cases", trial[0]["detail"])


if __name__ == "__main__":
    unittest.main()
