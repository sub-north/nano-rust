# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original tests that could not stay in acceptance as written, given to the test designers to
migrate: which leaf gets which, what a designer answers, and how each test ends in the job's
record of the original checks. Scripted runners; no model."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as execution_fixture
from test_leaf_test_design import RUN_ONE
from test_leaf_test_validity import CASES, POLICY
from nanolize import effort_runner, leaf_test_design, original_checks
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

FOLDER = "tests/nanolize_contracts/"
OLD = "tests/test_old.py::"
EXPORT = "import extra\n\n\ndef test_export():\n    assert extra.export(2) == '4'\n"
IDLE = "import extra\n\n\ndef test_export():\n    extra.export(2)\n"  # asserts nothing: refused before it runs
RUN = "import core\n\n\ndef test_run():\n    assert core.run(3) == 6\n"
# A test file of the original: one test advances a simulated clock that a helper puts inside the project,
# one reads a private name that is no clock, one waits for real.
TIMED = ("import time\n\nimport core\n\n\nclass Timer:\n    def __init__(self):\n        self.now = 0.0\n\n"
         "    def time(self):\n        return self.now\n\n    def sleep(self, seconds):\n        self.now += seconds\n\n\n"
         "def fast(target, timer):\n    target._time = timer.time\n\n\n"
         "def test_timed():\n    timer = Timer()\n    fast(core, timer)\n    timer.sleep(3)\n    assert core.run(1) == 2\n\n\n"
         "def test_cache():\n    assert core._cache == {}\n\n\n"
         "def test_waits():\n    time.sleep(0.01)\n    assert core.run(1) == 2\n")
# One scripted runner: a designer answers for its leaf by mode, a reviewer accepts or vetoes.
RUNNER = """import json, sys
mode, result, log = sys.argv[1:4]
text = sys.stdin.read()
payload = next(json.loads(line) for line in text.splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps({"mode": mode, "payload": payload, "told": "migration lists tests" in text,
                             "told_reviewer": "stands for those tests" in text,
                             "told_apart": "accepted or refused whole" in text,
                             "told_to_name": "name in the reason the test functions that are at fault" in text,
                             "told_exclusions": "left out whole" in text,
                             "told_contract": "behavior a user can observe is what those names return" in text,
                             "names": open(payload["external_names_file"]).read() if "external_names_file" in payload else None,
                             "ends": text.split("\\n\\n")[-1][:44]}) + "\\n")
directory = payload.get("directory", "")
leaf = payload.get("leaf", {}).get("id")
given = [item["test"] for item in payload.get("migration", [])]
CONTENT = %(content)r
def test(*stands, content=None, prefix="test_"):
    name = "test_export" if leaf == "extra" else "test_run"
    return {"path": directory + prefix + name[5:] + ".py", "content": content or CONTENT[leaf], "features": [],
            "knowledge_ids": [], "migrates": list(stands)}
def left(keys, reason):
    return [{"test": key, "reason": reason} for key in keys]
answer = {
    # The first test given is migrated (the file also names a test nobody gave it), the second left out.
    "migrate": lambda: {"tests": [test(*given[:1], "tests/test_other.py::test_unknown")],
                        "excluded": [{"test": key, "reason": "It only checks the  private cache."} for key in given[1:2]]},
    # First only an exclusion; asked again for what is still open, the file that stands for it.
    "twice": lambda: ({"tests": [], "excluded": [{"test": key, "reason": "Nothing public."} for key in given[1:2]]}
                      if len(given) > 1 else {"tests": [test(*given)]}),
    # An answer that deals with none of them.
    "ignore": lambda: {"tests": [test()]},
    # An answer that says nothing at all: no file, and no test left out.
    "blank": lambda: {"tests": []},
    # A file of its own design and one that stands for the first test; told of a refusal, the migration again.
    "two": lambda: ({"tests": [test(*given[:1], prefix="test_again_")]} if payload["feedback"]
                    else {"tests": [test(), test(*given[:1], prefix="test_moved_")]}),
    # Two files of its own design that stand for no test; asked to correct one, the file as it lies in the workspace.
    "pair": lambda: ({"tests": [dict(test(prefix="test_moved_"), content=open(path).read()) for path in payload["revise"]]}
                     if payload.get("wanted") == "revision" else {"tests": [test(), test(prefix="test_moved_")]}),
    # Its own file and one that stands for every test given; asked to correct that one, the file as it lies in
    # the workspace, standing for the tests the session is given.
    "restands": lambda: ({"tests": [dict(test(*given, prefix="test_moved_"), content=open(path).read())
                                    for path in payload["revise"]]}
                         if payload.get("wanted") == "revision" else {"tests": [test(), test(*given, prefix="test_moved_")]}),
    # The same for a leaf with two sessions in a round: each writes a file that stands for all it was given.
    # Asked again, a file for the first test of its batch.
    "many": lambda: ({"tests": [test(*given[:1], prefix=payload.get("name_prefix", "test_") + "again_")]}
                     if payload["feedback"] else
                     {"tests": [test(*given, prefix=payload["name_prefix"] + "moved_")]} if "name_prefix" in payload
                     else {"tests": [test(), test(*given, prefix="test_moved_")]}),
    # Every session writes one file, named with its prefix, that stands for the first test it was given.
    "first": lambda: {"tests": [test(*given[:1], prefix=payload.get("name_prefix", "test_"))]},
    # A further session that speaks of three tests of the first session's batch; the first deals with none.
    "strays": lambda: ({"tests": [test("%(old)stest_00", prefix=payload["name_prefix"])],
                        "excluded": left(["%(old)stest_01"], "Nothing public."),
                        "unverifiable": left(["%(old)stest_02"], "It needs a server.")}
                       if "name_prefix" in payload else {"tests": [test()]}),
    # Nothing at all; told so, a file that asserts nothing; told of that, the file as it should be.
    "slow_start": lambda: ({"tests": []} if not payload["feedback"] else
                           {"tests": [test(content=%(idle)r)]} if "path" not in payload["feedback"][0] else {"tests": [test()]}),
    # The same, but the file of a further session asserts nothing and stands for the last test of its batch.
    "second_fails": lambda: {"tests": [test(*given[-1:], prefix=payload["name_prefix"], content=%(idle)r)
                                       if "name_prefix" in payload else test(*given[:1])]},
    # A file that asserts nothing stands for the first test, and the answer also says what it left out of it.
    "partly": lambda: {"tests": [test(*given[:1], content=%(idle)r)], "excluded": left(given[:1], "The rest reads the cache.")},
    # The same, and asked again it leaves the test out whole in an answer whose file stands for nothing.
    "retreats": lambda: ({"tests": [test()], "excluded": left(given[:1], "Nothing public.")} if payload["feedback"]
                         else {"tests": [test(*given[:1], content=%(idle)r)], "excluded": left(given[:1], "The rest.")}),
    # A file that is valid stands for the first test, which the answer also calls unverifiable and leaves out.
    "cannot": lambda: {"tests": [test(*given[:1])], "excluded": left(given[:1], "It reads a socket."),
                       "unverifiable": left(given[:1], "It needs a  live server.")},
    # A valid file stands for the first test, and the answer says which part of that test the file left out.
    "part": lambda: {"tests": [test(*given[:1])],
                     "excluded": left(given[:1], "The comparison under cuda.is_available() needs a device.")},
    # First a refused file that stands for the first test without a part of it; asked again, a valid file for all of it.
    "wholly": lambda: ({"tests": [test(*given[:1])]} if payload["feedback"]
                       else {"tests": [test(*given[:1], content=%(idle)r)], "excluded": left(given[:1], "The rest.")}),
    # Three tests left out whole.
    "leaves3": lambda: {"tests": [test()], "excluded": left(given[:3], "It only checks the private cache.")},
    # Two tests left out whole, for different reasons.
    "leaves": lambda: {"tests": [test()], "excluded": left(given[:1], "It only checks the private cache.")
                       + left(given[1:2], "No server to ask here.")},
    "accept": lambda: ({"verdicts": [{"test": item["test"], "accept": True, "reason": "internal state only"}
                                     for item in payload["excluded"]]} if "excluded" in payload else
                       {"verdicts": [{"path": item["path"], "accept": True, "reason": "checked"} for item in payload["tests"]]}),
    # A reviewer that refuses an exclusion whose reason is that the behavior could not be checked.
    "strict": lambda: ({"verdicts": [{"test": item["test"], "accept": "server" not in item["reason"],
                                      "reason": "It asserts what the call returns."} for item in payload["excluded"]]}
                       if "excluded" in payload else
                       {"verdicts": [{"path": item["path"], "accept": True, "reason": "checked"} for item in payload["tests"]]}),
    # The same two files with the one that stands for a test first, as the designer is asked to deal with them.
    "moved_first": lambda: ({"tests": [test(*given[:1], prefix="test_again_")]} if payload["feedback"]
                            else {"tests": [test(*given[:1], prefix="test_moved_"), test()]}),
    # A reviewer that vetoes the file named test_moved_ and accepts every other.
    "once": lambda: {"verdicts": [{"path": item["path"], "accept": "moved" not in item["path"],
                                   "reason": "test_export drops the assertion on the cache size."} for item in payload["tests"]]},
    # A reviewer that vetoes a file named test_moved_ until the file answers an earlier veto.
    "relents": lambda: {"verdicts": [{"path": item["path"], "accept": "moved" not in item["path"] or "earlier_vetoes" in item,
                                      "reason": "test_export drops the assertion on the cache size."}
                                     for item in payload["tests"]]},
    # A reviewer that names the first excluded test twice and forgets the last.
    "sloppy": lambda: ({"verdicts": [{"test": item["test"], "accept": True, "reason": "internal state only"}
                                     for item in [payload["excluded"][0], *payload["excluded"][:-1]]]}
                       if "excluded" in payload else
                       {"verdicts": [{"path": item["path"], "accept": True, "reason": "checked"} for item in payload["tests"]]}),
    # A reviewer that reads files only: asked about exclusions it ends without an answer.
    "files": lambda: {"verdicts": [{"path": item["path"], "accept": True, "reason": "checked"} for item in payload["tests"]]},
}[mode]()
open(result, "w").write(json.dumps(answer))
""" % {"content": {"extra": EXPORT, "core": RUN}, "idle": IDLE, "old": OLD}


def items(*names):
    return [{"test": OLD + name, "reason": "reads a private attribute", "names": ["core._cache"]} for name in names]


class MigrationDesignTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.root, self.state, self.log = base / "repo", base / "state", base / "runner.log"
        self.root.mkdir()
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        (self.root / "extra.py").write_text("from core import run\n\ndef export(value):\n    return str(run(value))\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/check_core.py").write_text(CASES)
        (self.root / "tests/run_one.py").write_text(RUN_ONE)
        (base / "runner.py").write_text(RUNNER)
        python = [sys.executable, "-B", "-c"]
        manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Migrate tests",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"], "depends_on": ["core"]},
            ],
            "checks": [
                {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
                 "test_nodes": ["tests/check_core.py"],
                 "argv": [sys.executable, "-B", "tests/check_core.py", "{junit_path}"]},
                {"name": "core-output", "capabilities": ["core"], "compare": "output",
                 "argv": [*python, "from core import run; print(run(3))"]},
                {"name": "extra-weak", "capabilities": ["extra"], "argv": [*python, "import extra"]},
            ],
        }
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = build_agent_knowledge(self.root, manifest)["manifest"]
        self.template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                         "env": {"PYTHONPATH": "."}}

    def runner(self, mode):
        return effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.root.parent / "runner.py"), mode, "{result_path}", str(self.log)]})

    def design(self, mode, targets, reviewer=None, rounds=1, policy=POLICY, **more):
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        self.left_out, self.not_migrated = [], []
        return leaf_test_design.design_tests(
            tree, base, plan_capabilities(tree, self.manifest, excluded=[]), list(targets), validate_policy(policy),
            leaf_test_design._template(self.template), directory, identity, self.runner(mode),
            reviewer and self.runner(reviewer), rounds, time.time() + 3000, left_out=self.left_out,
            not_migrated=self.not_migrated, **more)

    def logged(self, mode=None):
        return [item for item in map(json.loads, self.log.read_text().splitlines()) if mode in (None, item["mode"])]

    def test_a_leaf_with_more_tests_than_one_session_takes_is_given_all_of_them_in_batches(self):
        # Before: a leaf's queue was cut to its first forty tests once, before the rounds, so the rest was
        # never given to a designer (398 tests of one job became 89, 238 of another 156).
        names = ["test_%02d" % number for number in range(45)]
        given = []
        accepted, rejected, failures, _ = self.design("first", ["extra"], migrate={"extra": items(*names)}, given=given)
        self.assertEqual((rejected, failures), ([], []))
        first, second = sorted(self.logged("first"), key=lambda item: -len(item["payload"]["migration"]))
        self.assertEqual(([item["test"] for item in first["payload"]["migration"]],
                          [item["test"] for item in second["payload"]["migration"]]),
                         ([OLD + name for name in names[:40]], [OLD + name for name in names[40:]]))
        # The first is the leaf's session as it always was; a further one is asked for the migration alone.
        self.assertEqual(({key: first["payload"].get(key) for key in ("wanted", "name_prefix")},
                          {key: second["payload"].get(key) for key in ("wanted", "name_prefix")}),
                         ({"wanted": None, "name_prefix": None}, {"wanted": "migration", "name_prefix": "test_b2_"}))
        self.assertTrue(second["told"])
        self.assertEqual({key: value for key, value in second["payload"].items() if key not in ("migration", "wanted", "name_prefix")},
                         {key: value for key, value in first["payload"].items() if key != "migration"})
        self.assertEqual(given, [OLD + name for name in names])  # every test was put before a designer
        self.assertEqual(sorted((test["path"], test["migrates"]) for test in accepted), [
            (FOLDER + "extra/test_b2_export.py", [OLD + "test_40"]), (FOLDER + "extra/test_export.py", [OLD + "test_00"])])
        self.assertEqual(sorted(path.name for path in self.state.glob("*/round-1/*")), ["extra", "extra-b2"])

    def test_a_later_round_tells_a_session_of_the_refusals_that_concern_its_own_batch(self):
        names = ["test_%02d" % number for number in range(45)]
        given = []
        _, rejected, failures, _ = self.design("second_fails", ["extra"], rounds=2, migrate={"extra": items(*names)},
                                               given=given)
        refused = FOLDER + "extra/test_b2_export.py"
        self.assertEqual([(item["round"], item["path"], item["reasons"]) for item in rejected if item["round"] == 1],
                         [(1, refused, ["no_assertion"])])
        payloads = [item["payload"] for item in self.logged("second_fails")]
        # Round 2: 44 tests are open (a file stands for the first), so the leaf's batches are 40 and 4. The
        # refused file stood for the last test, which is in the second batch: only that session reads of it.
        later = sorted(payloads[2:], key=lambda payload: -len(payload["migration"]))
        self.assertEqual(sorted(len(payload["migration"]) for payload in payloads[:2]), [5, 40])
        self.assertEqual([len(payload["migration"]) for payload in later], [40, 4])
        self.assertEqual(([payload["feedback"] for payload in later]),
                         [[], [{"path": refused, "reasons": ["no_assertion"]}]])
        self.assertEqual(later[1]["migration"][-1]["test"], OLD + "test_44")
        self.assertEqual(len(given), 45)
        # What an answer says of a test of another session's batch counts for nothing. Before, each answer
        # could speak of the leaf's whole queue: a test one session left out and another called unverifiable
        # was settled as left out and counted as unverifiable too.
        self.log.unlink()
        accepted, _, _, _ = self.design("strays", ["extra"], migrate={"extra": items(*names)})
        self.assertEqual(([test.get("migrates") for test in accepted], self.left_out, self.not_migrated), ([None, None], [], []))
        # A session that could not start before the time to start was over was given nothing.
        self.log.unlink()
        late = []
        _, _, failures, _ = self.design("first", ["extra"], migrate={"extra": items(*names)}, given=late,
                                        start_by=time.time() - 1)
        self.assertEqual((late, [item["status"] for item in failures]), ([], ["design_deadline"]))

    def test_every_leaf_has_its_first_session_before_a_leaf_has_a_further_one(self):
        # Before: the sessions were queued leaf by leaf. A leaf with 85 tests (three sessions) listed first
        # took a single worker three times before the next leaf's only session; where rounds may start for
        # a short time, that session never started and its leaf's test was given to nobody.
        names = ["test_%02d" % number for number in range(85)]
        given = []
        self.design("first", ["extra", "core"], covered=["core"], policy={**POLICY, "runner_workers": 1}, given=given,
                    migrate={"extra": items(*names), "core": items("test_cache")})
        self.assertEqual([(item["payload"]["leaf"]["id"], item["payload"].get("name_prefix")) for item in self.logged("first")],
                         [("extra", None), ("core", None), ("extra", "test_b2_"), ("extra", "test_b3_")])
        self.assertEqual(len(given), 86)

    def test_every_session_of_a_leaf_is_told_when_its_last_round_said_nothing_at_all(self):
        # A round whose answers for a leaf listed no file and left no test out is said in the leaf's next
        # request (no_file): an entry without a path, which belongs to no batch and so to every session.
        names = ["test_%02d" % number for number in range(45)]
        accepted, rejected, failures, _ = self.design("blank", ["extra"], rounds=2, migrate={"extra": items(*names)})
        self.assertEqual((accepted, rejected, failures), ([], [], []))
        payloads = [item["payload"] for item in self.logged("blank")]
        said = [{"reasons": list(leaf_test_design.NO_FILE)}]
        self.assertEqual(sorted(len(payload["migration"]) for payload in payloads), [5, 5, 40, 40])
        self.assertEqual([payload["feedback"] for payload in payloads], [[], [], said, said])
        # The entry speaks of the last round alone. Before, it stayed: a third request read that no answer
        # of the last round listed a file, beside the refusal of the file that round had listed.
        self.log.unlink()
        accepted, _, _, _ = self.design("slow_start", ["extra"], rounds=3)
        refused = {"path": FOLDER + "extra/test_export.py", "reasons": ["no_assertion"]}
        self.assertEqual(([item["payload"]["feedback"] for item in self.logged("slow_start")], len(accepted)),
                         ([[], said, [refused]], 1))
        # An answer that only leaves a test out has said something: its next request is told nothing of it.
        self.log.unlink()
        self.design("twice", ["extra"], rounds=2, migrate={"extra": items("test_cache", "test_internal")})
        self.assertEqual([item["payload"]["feedback"] for item in self.logged("twice")], [[], []])

    def test_a_designer_is_given_the_original_tests_and_says_which_file_stands_for_which(self):
        said = []
        accepted, rejected, failures, _ = self.design("migrate", ["extra"], reviewer="accept",
                                                      migrate={"extra": items("test_cache", "test_internal", "test_third")},
                                                      progress=lambda **fields: said.append(fields))
        self.assertEqual((rejected, failures), ([], []))
        # The design says where it is; the last thing it does is the review of what was left out whole.
        self.assertEqual([item["stage"] for item in said], ["designers", "trial", "review", "exclusion_review"])
        self.assertEqual(said[-1], {"stage": "exclusion_review", "round": None, "tests": 1})
        test, = accepted
        # Only what the designer was given counts; the file is a designed test like any other.
        self.assertEqual((test["path"], test["migrates"]), (FOLDER + "extra/test_export.py", [OLD + "test_cache"]))
        self.assertEqual(test["check"]["role"], "contract")
        self.assertEqual(self.left_out, [{"capability": "extra", "test": OLD + "test_internal",
                                          "reason": "It only checks the private cache."}])
        asked, = self.logged("migrate")
        self.assertTrue(asked["told"])
        self.assertTrue(asked["told_apart"])  # a file is accepted or refused whole: migrations in files of their own
        self.assertEqual(asked["payload"]["migration"], items("test_cache", "test_internal", "test_third"))
        # The reviewer is told what the file stands for, and to compare.
        review, exclusions = self.logged("accept")
        self.assertTrue(review["told_reviewer"])
        self.assertTrue(review["told_to_name"])  # a veto names the tests at fault and the faithful ones
        self.assertEqual([item["migrates"] for item in review["payload"]["tests"]], [[OLD + "test_cache"]])
        # A second reviewer reads the test that was left out whole, with the designer's reason and with what
        # the contract states of the leaf, as the leaf's designer was given it.
        self.assertEqual(exclusions["payload"], {"capability": "extra", "label": "Extra", "excluded": [
            {"test": OLD + "test_internal", "reason": "It only checks the private cache."}],
            "statements": asked["payload"]["knowledge"]})
        self.assertEqual([item["statement"] for item in asked["payload"]["knowledge"]], ["Extra"])
        self.assertEqual(self.not_migrated, [])

    def test_a_leaf_is_asked_again_for_the_tests_that_are_still_open(self):
        accepted, _, _, _ = self.design("twice", ["extra"], rounds=2, migrate={"extra": items("test_cache", "test_internal")})
        first, second = self.logged("twice")
        self.assertEqual(([item["test"] for item in first["payload"]["migration"]],
                          [item["test"] for item in second["payload"]["migration"]]),
                         ([OLD + "test_cache", OLD + "test_internal"], [OLD + "test_cache"]))
        self.assertEqual([test["migrates"] for test in accepted], [[OLD + "test_cache"]])
        self.assertEqual([item["test"] for item in self.left_out], [OLD + "test_internal"])
        # A leaf without such tests is told nothing of migration, and its answer's claims count for nothing.
        self.log.unlink()
        accepted, _, _, _ = self.design("migrate", ["extra"])
        self.assertNotIn("migrates", accepted[0])
        asked, = self.logged("migrate")
        self.assertEqual((asked["told"], "migration" in asked["payload"]), (False, False))

    def test_a_test_left_out_in_part_is_not_excluded_when_its_file_is_refused(self):
        # Before: the designer was told to list "the part of it you leave out" in excluded too. When the
        # file for the public part was refused, the test was settled as excluded whole and never given
        # again (13 of the 23 tests of one tqdm job).
        cache = OLD + "test_cache"
        accepted, rejected, _, _ = self.design("partly", ["extra"], rounds=2, migrate={"extra": items("test_cache")})
        # It ends unverified, and the record keeps what its designer said of it (before: nothing).
        self.assertEqual((accepted, self.left_out, self.not_migrated), ([], [], [
            {"capability": "extra", "test": cache, "state": "exclusion_after_part", "reason": "The rest reads the cache."}]))
        first, second = self.logged("partly")
        self.assertEqual([item["test"] for item in second["payload"]["migration"]], [cache])  # still open: asked again
        self.assertEqual(second["payload"]["feedback"], [{"path": FOLDER + "extra/test_export.py", "reasons": ["no_assertion"]}])
        self.assertEqual(rejected[0]["reasons"], ["no_assertion"])
        # An answer that then leaves the test out whole does not count either: its designer said that a
        # part of it is public behavior. The test stays open, so it ends unverified and never excluded.
        self.log.unlink()
        accepted, _, _, _ = self.design("retreats", ["extra"], reviewer="accept", rounds=2, migrate={"extra": items("test_cache")})
        self.assertEqual(([test.get("migrates") for test in accepted], self.left_out, self.not_migrated), ([None], [], [
            {"capability": "extra", "test": cache, "state": "exclusion_after_part", "reason": "Nothing public."}]))
        self.assertEqual([item["mode"] for item in self.logged()], ["retreats", "retreats", "accept"])  # no exclusion to review

    def test_a_test_a_designer_could_not_check_stays_unverified_and_is_not_asked_again(self):
        # Before: the answer had two outlets, so "it needs a server" was written into excluded and the
        # record said that nothing of the test is public behavior.
        cache = OLD + "test_cache"
        accepted, rejected, failures, _ = self.design("cannot", ["extra"], reviewer="accept", rounds=2,
                                                      migrate={"extra": items("test_cache")})
        self.assertEqual((rejected, failures), ([], []))  # the answer is read: the schema knows the list
        # Neither excluded nor migrated, whatever else the answer says of it: the file is a test of the
        # leaf that stands for nothing, and its reviewer is not told to compare it with the original.
        self.assertEqual(([test.get("migrates") for test in accepted], self.left_out), ([None], []))
        self.assertEqual(self.not_migrated, [{"capability": "extra", "test": cache, "state": "unverifiable",
                                              "reason": "It needs a live server."}])
        self.assertEqual([item["mode"] for item in self.logged()], ["cannot", "accept"])  # not given to a second round
        self.assertNotIn("migrates", self.logged("accept")[0]["payload"]["tests"][0])

    def test_a_reviewer_reads_what_a_designer_left_out_whole_and_may_refuse_it(self):
        # Before: a file that stood for a test was compared with it by the reviewer, and a test left out
        # whole was read by nobody: any reason took it out of the job's evidence for good.
        cache, internal = OLD + "test_cache", OLD + "test_internal"
        tests = {"extra": items("test_cache", "test_internal")}
        self.design("leaves", ["extra"], reviewer="strict", migrate=tests)
        self.assertEqual(self.left_out, [{"capability": "extra", "test": cache, "reason": "It only checks the private cache."}])
        self.assertEqual(self.not_migrated, [{"capability": "extra", "test": internal, "state": "exclusion_refused",
                                              "reason": "No server to ask here.", "review": "It asserts what the call returns."}])
        asked = self.logged("strict")[-1]
        self.assertTrue(asked["told_exclusions"])
        self.assertEqual([item["test"] for item in asked["payload"]["excluded"]], [cache, internal])
        # A review that gave no verdicts accepted nothing: both stay unverified, and the record says why.
        self.log.unlink()
        accepted, _, _, _ = self.design("leaves", ["extra"], reviewer="files", migrate=tests)
        self.assertEqual((len(accepted), self.left_out), (1, []))
        self.assertEqual([(item["test"], item["state"], item["reason"]) for item in self.not_migrated], [
            (cache, "exclusion_not_reviewed", "It only checks the private cache."),
            (internal, "exclusion_not_reviewed", "No server to ask here.")])
        self.assertEqual((asked["told_contract"], "external_names_file" in asked["payload"]), (False, False))
        # For a graph-contract manifest the reviewer is given the contract's names, and told that what they
        # show is the behavior a user can observe: the same definition of public as the designer's and the
        # file reviewer's. Before, it was this reviewer's own reading of the original.
        self.log.unlink()
        _, base, directory, _ = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        listing = {leaf_test_design.EXTERNAL_NAMES_FILE: "extra.export\n"}
        verdicts = leaf_test_design._review_exclusions(
            tree, {"extra": {"label": "Extra"}}, {"extra": {cache: "It only checks the private cache."}},
            directory / "review-exclusions", self.runner("accept"), listing=listing)
        self.assertEqual(verdicts, {"extra": {cache: (True, "internal state only")}})
        told, = self.logged("accept")
        self.assertEqual((told["told_contract"], told["names"], told["payload"]["external_names_file"]),
                         (True, "extra.export\n", leaf_test_design.EXTERNAL_NAMES_FILE))
        self.assertTrue(told["ends"].startswith("Return exactly one verdict per supplied test"))  # the verdicts stay last
        # A verdict is read by its test: one that is missing or given twice costs that test alone. Before,
        # such an answer lost every verdict of its session, up to forty.
        self.log.unlink()
        three = items("test_cache", "test_internal", "test_third")
        self.design("leaves3", ["extra"], reviewer="sloppy", migrate={"extra": three})
        self.assertEqual(([item["test"] for item in self.left_out], [(item["test"], item["state"]) for item in self.not_migrated]),
                         ([internal], [(cache, "exclusion_not_reviewed"), (OLD + "test_third", "exclusion_not_reviewed")]))
        # Without a reviewer nothing is reviewed, a file no more than an exclusion: the designer's word stands.
        self.design("leaves", ["extra"], migrate=tests)
        self.assertEqual(([item["test"] for item in self.left_out], self.not_migrated), ([cache, internal], []))

    def test_a_review_of_left_out_tests_that_ended_without_its_answer_is_tried_once_more_in_halves(self):
        # The same failure as a review of designed files that was stopped before its first verdict (I-2): every
        # test its session had been given stayed exclusion_not_reviewed, so unverified, and nothing tried again.
        left = {"extra": {OLD + "test_%d" % index: "It only checks internal state." for index in range(5)}}
        nodes, calls = {"extra": {"label": "Extra"}}, []

        def reviewing(ends):
            def run(role, tree, prompt, payload, schema, directory, config, *files):
                tests = [item["test"] for item in payload["excluded"]]
                calls.append((len(tests), directory.name))
                if ends.get(directory.name) == "not set up":
                    raise OSError(122, "Disk quota exceeded")
                if directory.name in ends and ends[directory.name] != "answered, a process left":
                    return {"status": ends[directory.name], "result": None}
                return {"status": "cleanup_pending" if directory.name in ends else "completed", "result": {"verdicts": [
                    {"test": test, "accept": not test.endswith("_4"), "reason": "internal state only"} for test in tests]}}
            return run

        def review(ends, end=float("inf")):
            calls.clear()
            with patch.object(leaf_test_design, "_run", reviewing(ends)):
                return leaf_test_design._review_exclusions(self.root, nodes, left, self.state / "review-exclusions",
                                                           {"run_timeout": 60.0}, end)["extra"]
        every = {OLD + "test_%d" % index: (index != 4, "internal state only") for index in range(5)}
        nothing = dict.fromkeys(every, (False, None))
        # The session of the leaf's five tests ends without its answer, however it ends: three and two are
        # reviewed again, and those verdicts stand. Before: (False, None) for all five.
        for status in ("failed", "timeout", "invalid_result", "output_limit"):
            with self.subTest(status=status):
                self.assertEqual(review({"extra": status}), every)
                # The first try, then its two halves, which run at the same time: in either order.
                self.assertEqual((calls[0], sorted(calls[1:])), ((5, "extra"), [(2, "extra-again-2"), (3, "extra-again-1")]))
        # A session that answered, with a process of its not known to have ended (cleanup_pending): the runner read
        # the answer before it changed the run's status, so the verdicts stand. Before: (False, None) for all five.
        self.assertEqual((review({"extra": "answered, a process left"}), calls), (every, [(5, "extra")]))
        self.assertEqual((review({"extra": "cleanup_pending"}), calls), (nothing, [(5, "extra")]))  # without an answer
        # A half that ends without its answer too leaves its tests without a verdict; nothing is tried a third time.
        self.assertEqual(review({"extra": "failed", "extra-again-1": "timeout"}),
                         {**every, **dict.fromkeys(list(every)[:3], (False, None))})
        self.assertEqual(len(calls), 3)
        # Not tried again: a review that could not be set up, one that had no time left, and one that ends
        # with less than half the reviewer's limit (60 s here) left before the design's end.
        self.assertEqual((review({"extra": "not set up"}), calls), (nothing, [(5, "extra")]))
        self.assertEqual((review({}, time.time() - 1), calls), (nothing, []))
        self.assertEqual((review({"extra": "timeout"}, time.time() + 20), calls), (nothing, [(5, "extra")]))

    def test_a_veto_of_a_migrating_file_goes_back_even_when_the_leaf_has_another_accepted_file(self):
        # Before: the round after the review was for the leaves the review left without any accepted test.
        # A leaf that kept another file was not asked again, and the tests its vetoed file stood for stayed
        # open (8 tests of one requests job, 7 of a tqdm job whose reviewer had called their migration faithful).
        cache = OLD + "test_cache"
        accepted, rejected, failures, _ = self.design("two", ["extra"], reviewer="once", migrate={"extra": items("test_cache")})
        moved, veto = FOLDER + "extra/test_moved_export.py", ["reviewer_veto", "test_export drops the assertion on the cache size."]
        self.assertEqual((failures, [(item["round"], item["path"], item["reasons"]) for item in rejected]),
                         ([], [("review", moved, veto)]))
        first, second = self.logged("two")
        # The round after the review: the test that is open again, and the veto as the feedback a refused file gets.
        self.assertEqual(([item["test"] for item in second["payload"]["migration"]], second["payload"]["feedback"],
                          second["payload"]["existing_paths"]),
                         ([cache], [{"path": moved, "reasons": veto}], [FOLDER + "extra/test_export.py"]))
        # The leaf keeps its accepted file, so that session is a revision: it corrects the vetoed file, is
        # given the test the file stood for, with the instructions on migration, and is asked for nothing new.
        # (Before, such a leaf was asked like one without any test, for tests and scenario files, with the
        # vetoed file among its earlier files: four such sessions of one series wrote four unrelated files.)
        self.assertEqual((second["payload"].get("wanted"), second["payload"].get("revise"),
                          "earlier_files" in second["payload"], second["told"]), ("revision", [moved], False, True))
        # What it wrote was tried and reviewed like any round's, and now stands for the test.
        self.assertEqual([[test["path"].rsplit("/", 1)[-1] for test in entry["payload"]["tests"]] for entry in self.logged("once")],
                         [["test_export.py", "test_moved_export.py"], ["test_again_export.py"]])
        self.assertEqual([(test["path"].rsplit("/", 1)[-1], test.get("migrates")) for test in accepted],
                         [("test_export.py", None), ("test_again_export.py", [cache])])
        self.assertEqual(len(list(self.state.glob("*/review-2"))), 1)
        # A veto of a file that stood for no original test goes back too, to be corrected and for nothing
        # else: the leaf's one session of that round is given no original test, also where tests of the leaf
        # are still open (they were given in the rounds, and a correction is no round for them).
        self.log.unlink()
        accepted, rejected, failures, _ = self.design("pair", ["extra"], reviewer="once", migrate={"extra": items("test_cache")})
        self.assertEqual([item["mode"] for item in self.logged()], ["pair", "once", "pair", "once"])
        first, second = (item["payload"] for item in self.logged("pair"))
        self.assertEqual(([item["test"] for item in first["migration"]], first.get("revise")), ([cache], None))
        self.assertEqual((second["wanted"], second["revise"], "migration" in second, second["feedback"]),
                         ("revision", [moved], False, [{"path": moved, "reasons": veto}]))
        self.assertFalse(self.logged("pair")[1]["told"])  # nor is it told how to migrate
        self.assertEqual(([test["path"] for test in accepted], failures), ([FOLDER + "extra/test_export.py"], []))

    def test_a_session_asked_again_for_original_tests_starts_from_the_file_that_stood_for_them(self):
        # A veto of a file that stood for an original test: the leaf keeps another file, the test is open
        # again and is given again, and the session finds the vetoed file in its workspace as the reviewer
        # read it. (Before, it was given the test, the path and the reason, and wrote the migration again.)
        self.design("two", ["extra"], reviewer="once", migrate={"extra": items("test_cache")})
        moved = FOLDER + "extra/test_moved_export.py"
        first, second = (item["payload"] for item in self.logged("two"))
        self.assertEqual(("earlier_files" in first, second["revise"], [item["test"] for item in second["migration"]],
                          second.get("wanted")), (False, [moved], [OLD + "test_cache"], "revision"))
        workspace = next(self.state.glob("*/round-2/extra/workspace"))
        self.assertEqual((workspace / moved).read_text(), EXPORT)
        # A leaf with several sessions in a round: the refused file goes to the session whose batch holds a
        # test it stood for, as the refusal does, and to no other; the others are told that its path is taken.
        self.log.unlink()
        names = ["test_%02d" % number for number in range(45)]
        self.design("second_fails", ["extra"], rounds=2, migrate={"extra": items(*names)})
        refused = FOLDER + "extra/test_b2_export.py"
        later = sorted((item["payload"] for item in self.logged("second_fails")[2:]), key=lambda payload: -len(payload["migration"]))
        self.assertEqual([(payload.get("earlier_files"), payload["existing_paths"]) for payload in later],
                         [(None, [FOLDER + "extra/test_export.py", refused]), ([refused], [FOLDER + "extra/test_export.py"])])
        held = sorted(path.parent.parent.parent.parent.parent.name for path in self.state.glob("*/round-2/*/workspace/" + refused))
        self.assertEqual(held, ["extra-b2"])
        self.assertEqual(next(self.state.glob("*/round-2/extra-b2/workspace/" + refused)).read_text(), IDLE)

    def test_a_corrected_file_stands_again_for_the_original_tests_its_vetoed_file_stood_for(self):
        # A revising session is given the tests its vetoed file stood for, so what its answer says of them
        # counts: the corrected file stands for them again, and the second review is told what it stands
        # for. (A revision was given no original test. An answer's migrates counts only for tests its session
        # was given, so a corrected file would have lost them and they would have ended unverified.)
        cache, other = OLD + "test_cache", OLD + "test_other"
        moved = FOLDER + "extra/test_moved_export.py"
        accepted, rejected, failures, _ = self.design("restands", ["extra"], reviewer="relents",
                                                      migrate={"extra": items("test_cache", "test_other")})
        self.assertEqual(([(test["path"].rsplit("/", 1)[-1], test.get("migrates")) for test in accepted], failures,
                          [(item["round"], item["path"]) for item in rejected]),
                         ([("test_export.py", None), ("test_moved_export.py", [cache, other])], [], [("review", moved)]))
        second = self.logged("restands")[1]["payload"]
        self.assertEqual((second["wanted"], second["revise"], [item["test"] for item in second["migration"]]),
                         ("revision", [moved], [cache, other]))
        again = self.logged("relents")[1]["payload"]["tests"]
        self.assertEqual([(test["path"], test["migrates"], [veto["path"] for veto in test["earlier_vetoes"]]) for test in again],
                         [(moved, [cache, other], [moved])])
        self.assertEqual((self.left_out, self.not_migrated), ([], []))
        revision = leaf_test_design._designer_prompt(60, migration=True, revision=True)
        self.assertIn("Where the payload of such a session also holds migration, it lists the original tests that the "
                      "files of revise stood for", revision)

    def test_a_leaf_whose_vetoed_files_stood_for_more_tests_than_a_session_is_given_takes_no_revision(self):
        # Two sessions of the leaf each wrote a file that the review vetoes, and together the files stood for
        # 42 tests: more than one session is given. The leaf is then asked as before, with all its open tests
        # in batches, and each session starts from the vetoed file of its own batch.
        names = ["test_%02d" % number for number in range(42)]
        self.design("many", ["extra"], reviewer="once", migrate={"extra": items(*names)})
        later = sorted((item["payload"] for item in self.logged("many")[2:]), key=lambda payload: -len(payload["migration"]))
        self.assertEqual([(len(payload["migration"]), payload.get("wanted"), "revise" in payload, payload["earlier_files"])
                          for payload in later],
                         [(40, None, False, [FOLDER + "extra/test_moved_export.py"]),
                          (2, "migration", False, [FOLDER + "extra/test_b2_moved_export.py"])])

    def test_a_part_that_a_designer_left_out_of_a_migrated_test_is_recorded(self):
        # A test may be migrated without a part of it: one that checks internal state only, or one that runs
        # only on a device where none can be had. Before, what its designer said it left out was kept only where
        # no file stood for the test at the end: a test that counted as migrated said nothing of the part.
        cache, parts = OLD + "test_cache", []
        accepted, rejected, failures, _ = self.design("part", ["extra"], migrate={"extra": items("test_cache")}, parts=parts)
        self.assertEqual(([test["migrates"] for test in accepted], rejected, failures), ([[cache]], [], []))
        self.assertEqual(parts, [{"capability": "extra", "test": cache,
                                  "reason": "The comparison under cuda.is_available() needs a device."}])
        self.assertEqual((self.left_out, self.not_migrated), ([], []))  # it is migrated, and neither of these
        # A part of a test whose file is refused is none: the test stays open, as before.
        del parts[:]
        self.design("partly", ["extra"], migrate={"extra": items("test_cache")}, parts=parts)
        self.assertEqual(parts, [])
        # Designer and reviewer are told the same: what decides is whether a device can be had where the files run.
        migration, review = (leaf_test_design._designer_prompt(60, migration=True),
                             leaf_test_design._reviewer_prompt(migration=True))
        self.assertIn("What you do with that part follows test_environment's gpu. Where it is true, migrate the part "
                      "as well, in a file whose entry has gpus.", migration)
        self.assertIn("the device parameters of a test that is parametrized over devices", migration)
        self.assertIn("Where gpu is true such a part is public behavior like any other, and a file that leaves it out "
                      "is vetoed.", review)
        # Review D-6: the reviewer was told that "the job records the part as left out", but the job records only
        # what the designer chose to say, and the reviewer could not see whether anything was said: a device part
        # left out without a word was accepted and recorded nowhere. The file's entry now holds what was said,
        # and a part that is left out and not declared is a veto.
        self.assertNotIn("the job records the part as left out", review)
        self.assertIn("gpu is false and the entry's left_out lists that original test with a sentence that names the "
                      "part", review)
        self.assertIn("Veto a file that leaves a device part out of a test that left_out does not list", review)
        said = {"test": cache, "reason": "The comparison under cuda.is_available() needs a device."}
        for mode, entry in (("part", [said]), ("migrate", None)):
            self.log.unlink()
            self.design(mode, ["extra"], reviewer="accept", migrate={"extra": items("test_cache")})
            reviewed = next(item["payload"]["tests"] for item in self.logged("accept") if "tests" in item["payload"])
            self.assertEqual([(test["migrates"], test.get("left_out")) for test in reviewed], [([cache], entry)], mode)
        # Review D-11: what an earlier answer said of a part does not stand once a later file stands for the test
        # and says nothing: the record named a part of a test that was migrated whole.
        self.log.unlink()
        del parts[:]
        accepted, _, _, _ = self.design("wholly", ["extra"], rounds=2, migrate={"extra": items("test_cache")}, parts=parts)
        self.assertEqual(([test["migrates"] for test in accepted], parts), ([[cache]], []))
        # A job counts the tests that are migrated without a part apart, among the migrated ones.
        from nanolize import execution
        with patch.object(execution, "_migration_counts", lambda *args: {"migrated": 2, "excluded": 0, "unverified": 0}):
            counts = [execution._settle_migration(
                "job", {}, {"extra": items("test_cache", "test_timed")}, [],
                [{"check": {"name": "contract-extra-1"}, "migrates": [cache, OLD + "test_timed"]}], [], parts=given)
                for given in ([{"capability": "extra", "test": cache, "reason": "A device part."}], [])]
        self.assertEqual([each.get("migrated_in_part") for each in counts], [1, None])

    def test_an_original_test_that_depends_on_an_internal_clock_is_marked_for_its_designer(self):
        # Before: a designer was given such a test like any other, and one that kept its steps wrote real
        # waits (in one measurement on tqdm the slowest migrated test took 4.9 s, and 0.8 s once it was told).
        names = ("test_timed", "test_cache", "test_waits")
        # A design whose tests are in no file that can be read gives out what it always gave.
        self.design("ignore", ["extra"], migrate={"extra": items(*names)})
        self.assertEqual(self.logged("ignore")[0]["payload"]["migration"], items(*names))
        self.log.unlink()
        (self.root / "tests/test_old.py").write_text(TIMED)
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "old tests"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = build_agent_knowledge(
            self.root, {key: value for key, value in self.manifest.items() if key != "knowledge"})["manifest"]
        self.design("ignore", ["extra"], migrate={"extra": items(*names)})
        timed, cache, waits = self.logged("ignore")[0]["payload"]["migration"]
        # The test that makes time pass through a private attribute, by the names it was seen by; the entries
        # of the two others are what they were: a private name that is no clock, and a real wait.
        self.assertEqual(timed, {**items("test_timed")[0], "internal_clock": ["target._time", "Timer"]})
        self.assertEqual([cache, waits], items("test_cache", "test_waits"))
        prompt = leaf_test_design._designer_prompt(60, migration=True)
        self.assertIn("An entry of migration that holds internal_clock or internal_helper", prompt)
        self.assertIn("wait for real for a fraction of a second at most", prompt)
        self.assertNotIn("internal_clock", leaf_test_design._designer_prompt(60))
        # The reviewer of a file that stands for a marked test is told the marks, and that for a test with an
        # internal clock, and no other, a public rate set to show the behavior at once or a short wait is no
        # changed input. (Before: its payload held no mark, and it was to veto a file that "no longer gives
        # the input the original test gave", which is what the designer of such a test is told to write.)
        self.log.unlink()
        self.design("migrate", ["extra"], reviewer="accept", migrate={"extra": items(*names)})
        reviewed = next(item["payload"]["tests"] for item in self.logged("accept") if "tests" in item["payload"])
        self.assertEqual([(test["migrates"], test["marked"]) for test in reviewed], [(
            [OLD + "test_timed"], [{"test": OLD + "test_timed", "internal_clock": ["target._time", "Timer"]}])])
        # A file that stands for a test without a mark has none, whatever the other tests of its leaf have.
        self.log.unlink()
        self.design("migrate", ["extra"], reviewer="accept", migrate={"extra": items("test_cache", "test_timed")})
        reviewed = next(item["payload"]["tests"] for item in self.logged("accept") if "tests" in item["payload"])
        self.assertEqual([(test["migrates"], "marked" in test) for test in reviewed], [([OLD + "test_cache"], False)])
        review = leaf_test_design._reviewer_prompt(migration=True)
        self.assertIn("For a test that marked lists with internal_clock or library_clock a function that sets a public "
                      "rate, interval or delay to a value that makes the behavior show at once", review)
        self.assertIn("For a test that marked does not list, a changed rate, interval, delay or wait is a changed input.",
                      review)
        # A mark of another file (what a fixture the test takes or every test below a conftest.py gets does, or
        # a helper it uses) is told, and is none of the two: it says nothing of what the test itself does.
        # Both roles are told the same of it (review D-4: the designer was told to change how time passes and
        # the reviewer that this is a changed input): to read whether the test depends on it, and what follows.
        self.assertIn("under autouse_clock (what a fixture that every test of its directory gets does of them)", review)
        self.assertIn("where what the original test asserts depends on what is replaced there, the function is judged "
                      "as one for a test with an internal clock; where it does not, it must give the original's inputs "
                      "unchanged", review)
        self.assertIn("Where it does not, the mark changes nothing: migrate the test with the inputs the original gives. "
                      "Where it does, deal with the test as with one that has an internal clock", prompt)
        self.assertNotIn("A rewritten test can do neither", prompt)
        self.assertIn("An entry may also hold library_clock", prompt)
        self.assertNotIn("marked", leaf_test_design._reviewer_prompt())
        # Only a regular file of the tree is read, as itself: never a path that leaves it or passes a link.
        tree = self.root
        (tree / "linked").symlink_to(tree / "tests")
        mark = leaf_test_design._clock_marked
        for place in ("linked/test_old.py", "../" + tree.name + "/tests/test_old.py", str(tree / "tests/test_old.py"),
                      "tests/absent.py", "tests", ""):
            given = {"extra": [{"test": place + "::test_timed", "reason": "", "names": []}]}
            self.assertEqual(mark(tree, given), given, place)
        self.assertEqual(mark(tree, {"extra": items("test_timed")})["extra"][0]["internal_clock"], ["target._time", "Timer"])
        self.assertEqual(mark(tree, {}), {})
        # Whatever the reading of one file raises, that file marks nothing and the others are read. (Before,
        # the error left the design: a file of 1,100 classes that derive from each other ended the step.)
        (tree / "tests/test_deep.py").write_text("def test_deep():\n    pass\n")
        deep = {"test": "tests/test_deep.py::test_deep", "reason": "", "names": []}
        reading = leaf_test_design.design_static.clock_dependence

        def read(source, *rest, **more):
            if "test_deep" in source:
                raise RecursionError("maximum recursion depth exceeded")
            return reading(source, *rest, **more)
        with patch("nanolize.design_static.clock_dependence", read):
            timed, unread = mark(tree, {"extra": [*items("test_timed"), deep]})["extra"]
        self.assertEqual((timed["internal_clock"], unread), (["target._time", "Timer"], deep))

    def test_the_contracts_names_and_the_projects_modules_decide_what_is_marked_in_a_design(self):
        # A graph-contract manifest. What its contract covers is no mark (a public attribute of a class it
        # lists, of an instance and of the class itself), and what is the project's is read as such (a
        # private name of a library's module is not). Without the contract's names, or without its word
        # that the name is a class, the first test would be marked, without the project's modules the second.
        # core.py holds the library's time by another name: what a test replaces under that name is the
        # library's, which only the project's source shows; untold, the third test would be marked as an
        # internal clock. It replaces the library's clock, which is a mark of its own.
        # The test file starts with a byte-order mark, which is no part of its text. (Before, such a file
        # did not parse here and none of its tests was marked.)
        (self.root / "core.py").write_text("import time as ticks\n\n\ndef run(value):\n    return value * 2\n")
        (self.root / "extra.py").write_text("from core import run\n\n\nclass Limiter:\n    clock = None\n\n\n"
                                            "def export(value):\n    return str(run(value))\n")
        (self.root / "tests/test_old.py").write_text(
            "\ufeffimport threading\n\nimport core\nimport extra\n\n\ndef frozen():\n    return 5\n\n\n"
            "def test_listed(monkeypatch):\n    limiter = extra.Limiter()\n    limiter.clock = frozen\n"
            "    monkeypatch.setattr(extra.Limiter, 'clock', frozen)\n\n\n"
            "def test_library():\n    assert threading._sleep\n\n\n"
            "def test_renamed(monkeypatch):\n    monkeypatch.setattr(core.ticks, 'sleep', frozen)\n\n\n"
            "def test_module():\n    core.time = frozen\n    assert core.run(1) == 2\n", encoding="utf-8")
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "old tests"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        graph = {key: value for key, value in self.manifest.items() if key != "knowledge"}
        graph["capabilities"] = [dict(node) for node in graph["capabilities"]]
        next(node for node in graph["capabilities"] if node["id"] == "extra")["interface"] = [
            "Public callable extra.export(value)", "Public class extra.Limiter"]
        next(node for node in graph["capabilities"] if node["id"] == "core")["surface"] = "internal"
        self.manifest = graph
        names = ("test_listed", "test_library", "test_renamed", "test_module")
        self.design("ignore", ["extra"], migrate={"extra": items(*names)})
        listed, library, renamed, module = self.logged("ignore")[0]["payload"]["migration"]
        self.assertEqual([listed, library], items("test_listed", "test_library"))
        self.assertEqual(renamed, {**items("test_renamed")[0], "library_clock": ["core.ticks.sleep"]})
        self.assertEqual(module, {**items("test_module")[0], "internal_clock": ["core.time"]})
        # The names of that kind: a module of the library that gives time or waiting, imported as
        # something else at the top of a module of the project or in a block there; not in a function.
        parsed = {"pkg.log": (ast.parse("import time as time_mod, os as system\ntry:\n    import asyncio.tasks as tasks\n"
                                        "except ImportError:\n    import threading\n\n\ndef late():\n"
                                        "    import datetime as dt\n"), False)}
        self.assertEqual(leaf_test_design._library_clocks(parsed), {"pkg.log.time_mod", "pkg.log.tasks"})

    def test_the_conftests_above_a_test_file_and_the_helpers_it_imports_are_read_for_its_marks(self):
        # Before: only the test's own file was read, so a clock that a conftest fixture or a helper of the
        # tests puts inside the project left the test without a mark.
        tests = self.root / "tests"
        (tests / "unit").mkdir()
        (tests / "conftest.py").write_text(
            "import pytest\n\nimport core\nfrom support import Clock\n\n\n@pytest.fixture\ndef clock(monkeypatch):\n"
            "    timer = Clock()\n    monkeypatch.setattr(core, 'time', timer.time)\n    return timer\n")
        (tests / "support.py").write_text(
            "class Clock:\n    def time(self):\n        return 0\n\n    def sleep(self, seconds):\n        pass\n\n\n"
            "def wire(target, timer):\n    target._time = timer.time\n")
        (tests / "unit/conftest.py").write_text(
            "import time\n\nimport pytest\n\n\n@pytest.fixture(autouse=True)\ndef no_sleep(monkeypatch):\n"
            "    monkeypatch.setattr(time, 'sleep', lambda seconds: None)\n")
        (tests / "unit/test_old.py").write_text(
            "import core\nfrom support import Clock, wire\n\n\ndef test_fixture(clock):\n    assert core.run(1) == 2\n\n\n"
            "def test_helper():\n    wire(core, Clock())\n\n\ndef test_plain():\n    assert core.run(1) == 2\n")
        place = "tests/unit/test_old.py::"
        given = {"extra": [{"test": place + name, "reason": "", "names": []} for name in ("test_fixture", "test_helper", "test_plain")]}
        fixture, helper, plain = leaf_test_design._clock_marked(self.root, given, (), {"core", "extra"}, (), ())["extra"]
        ambient = {"autouse_clock": ["time.sleep"]}  # of the nearest conftest.py: every test below it has it
        self.assertEqual(({key: fixture[key] for key in leaf_test_design.CLOCK_MARKS if key in fixture},
                          {key: helper[key] for key in leaf_test_design.CLOCK_MARKS if key in helper},
                          {key: plain[key] for key in leaf_test_design.CLOCK_MARKS if key in plain}),
                         ({"shared_clock": ["core.time", "Clock"], **ambient},
                          {"shared_clock": ["target._time"], **ambient}, ambient))
        # What is read beside the file: the helper it imports, found in a directory above it, and the
        # conftest.py files above it, the nearest first, each with its own helpers. A module of the project
        # (core.py lies at the top, and is no file of the tests) or of the standard library is no helper, and
        # neither is a file behind a link.
        source = (tests / "unit/test_old.py").read_text()
        beside = leaf_test_design._beside(self.root, "tests/unit/test_old.py", source)
        self.assertEqual((sorted(beside["helpers"]), [sorted(helpers) for _, helpers in beside["conftests"]]),
                         (["support"], [[], ["support"]]))
        self.assertIn("no_sleep", beside["conftests"][0][0])
        (tests / "linked.py").symlink_to(tests / "support.py")
        (tests / "unit/pkg").mkdir()
        (tests / "unit/pkg/__init__.py").write_text("")
        (tests / "unit/pkg/near.py").write_text("VALUE = 1\n")
        found = leaf_test_design._helpers(
            self.root, "tests/unit/pkg/test_x.py",
            "import os\nimport core\nimport linked\nfrom . import near\nfrom .near import VALUE\nfrom .. import absent\n")
        self.assertEqual(sorted(found), [".near"])

    def test_the_owner_may_have_a_test_with_an_internal_clock_settled_before_any_designer_reads_it(self):
        # Every marked test is given to its designer (in one series four of eight such tests were migrated).
        # An owner whose project only loses rounds on them may choose otherwise: such a test is then settled
        # as unverified before any session, test by test, where its leaf's interface shows nothing to make
        # time pass through. It is in no payload, is not counted as given, and has a state of its own.
        (self.root / "tests/test_old.py").write_text(TIMED)
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "old tests"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        graph = {key: value for key, value in self.manifest.items() if key != "knowledge"}
        graph["capabilities"] = [dict(node) for node in graph["capabilities"]]
        next(node for node in graph["capabilities"] if node["id"] == "extra")["interface"] = ["Public callable extra.export(value)"]
        next(node for node in graph["capabilities"] if node["id"] == "core")["surface"] = "internal"
        self.manifest = graph
        names, given = ("test_timed", "test_cache", "test_waits"), []
        self.design("ignore", ["extra"], migrate={"extra": items(*names)}, given=given)
        self.assertEqual(([item["test"] for item in self.logged("ignore")[0]["payload"]["migration"]], given, self.not_migrated),
                         ([OLD + name for name in names], [OLD + name for name in names], []))
        self.log.unlink()
        del given[:]
        self.design("ignore", ["extra"], policy={**POLICY, "internal_clock_tests": "unverifiable"},
                    migrate={"extra": items(*names)}, given=given)
        left = [OLD + "test_cache", OLD + "test_waits"]
        self.assertEqual(([item["test"] for item in self.logged("ignore")[0]["payload"]["migration"]], given), (left, left))
        self.assertEqual([(item["capability"], item["test"], item["state"]) for item in self.not_migrated],
                         [("extra", OLD + "test_timed", "internal_clock_unattempted")])
        self.assertTrue(self.not_migrated[0]["reason"].endswith("The clock was seen by: target._time, Timer"))
        # Decided for each test's own leaf: an interface with a class, a clock or a pace to set is attempted.
        takes = leaf_test_design._takes_time
        self.assertEqual([takes({"interface": [entry]}) for entry in (
            "Public callable extra.export(value)", "Public name extra.LIMIT", "Public class extra.Limiter",
            "Public callable extra.poll(mininterval=0.1) -> None", "Public callable extra.run(clock=None)",
            "Public callable extra.wait_for(event)", "Public callable extra.fetch(url, timeout=3)",
            "A setting refresh and its default")], [False, False, True, True, True, True, True, False])
        self.assertFalse(takes({}))
        # Review D-3: how long something lasts is a way to make time pass too (a cache's ttl is where tests with
        # a simulated clock are most common), and so is a timer that a callable returns.
        for entry in ("Public callable cache.memoize(ttl=60)", "Public callable cache.get(key, max_age=30)",
                      "Public callable limiter.allow(key, duration=1.0)", "Public callable session.expire(seconds=5)",
                      "Public callable retry.call(func, backoff=0.1, deadline=None)", "Public callable poller.poll(every=0.5)",
                      "Public callable pkg.debounce(ms=50)", "Public callable pkg.schedule(job, after=3)",
                      "Public name pkg.DEFAULT_TTL", "Public callable pkg.run(value) -> Timer"):
            self.assertTrue(takes({"interface": [entry]}), entry)
        # A test that only a fixture of another file marks is no test with an internal clock of its own: the
        # setting settles none unread (the test of a conftest fixture that most tests take asserts run(2) == 4).
        (self.root / "tests/conftest.py").write_text(
            "import pytest\n\nimport core\n\n\nclass FakeTimer:\n    def time(self):\n        return 0.0\n\n"
            "    def sleep(self, seconds):\n        pass\n\n\n@pytest.fixture\ndef app():\n"
            "    core._timer = FakeTimer()\n    return core\n")
        (self.root / "tests/test_shared.py").write_text("def test_doubles(app):\n    assert app.run(2) == 4\n")
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "a shared fixture"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        shared = {"test": "tests/test_shared.py::test_doubles", "reason": "", "names": []}
        self.log.unlink()
        del given[:], self.not_migrated[:]
        self.design("ignore", ["extra"], policy={**POLICY, "internal_clock_tests": "unverifiable"},
                    migrate={"extra": [shared]}, given=given)
        self.assertEqual((self.logged("ignore")[0]["payload"]["migration"], given, self.not_migrated),
                         ([{**shared, "shared_clock": ["core._timer", "FakeTimer"]}], [shared["test"]], []))
        # The setting is the owner's, and is one of two words.
        self.assertEqual(validate_policy({**POLICY, "internal_clock_tests": "unverifiable"})["internal_clock_tests"], "unverifiable")
        self.assertNotIn("internal_clock_tests", validate_policy({**POLICY, "internal_clock_tests": None}))
        with self.assertRaisesRegex(ValueError, "internal_clock_tests must be"):
            validate_policy({**POLICY, "internal_clock_tests": True})
        # A job counts such tests apart: neither given, nor not given for want of time, nor a dropped exclusion.
        from nanolize import execution
        counts = {"total": 8, "given": 4, "not_given": 0, "migrated": 3, "excluded": 0, "unverified": 5,
                  "unverifiable": 1, "exclusions_dropped": 0, "internal_clock_unattempted": 4, "unassigned": 0}
        self.assertEqual(execution._migration_ended(counts),
                         " Of 8 original tests to migrate, 3 are migrated, 0 left out with a reason and 5 stay unverified; "
                         "of those, 4 were set aside unread for the clock inside the project they depend on, as the "
                         "owner's setting says and 1 could not be checked where a designer runs or assert on a docstring.")
        with patch.object(execution, "_migration_counts", lambda *args: {"migrated": 0, "excluded": 0, "unverified": 3}):
            settled = execution._settle_migration(
                "job", {}, {"extra": items(*names)}, [], [], [], handed=left,
                not_migrated=[{"test": OLD + "test_timed", "state": "internal_clock_unattempted"}])
        self.assertEqual({key: settled[key] for key in ("given", "not_given", "exclusions_dropped", "internal_clock_unattempted")},
                         {"given": 2, "not_given": 0, "exclusions_dropped": 0, "internal_clock_unattempted": 1})

    def test_no_two_checks_of_a_design_have_one_name(self):
        # Before: a check's number was how many files were accepted and proposed when it was made. The
        # first file of this leaf (number 1) is vetoed, the second (number 2) stays, and the file of the
        # round after the review was number 2 again: the run of the two together was refused for two
        # checks of one name, and the whole design stopped.
        accepted, rejected, failures, _ = self.design("moved_first", ["extra"], reviewer="once",
                                                      migrate={"extra": items("test_cache")})
        self.assertEqual(([test["path"].rsplit("/", 1)[-1] for test in accepted], failures),
                         (["test_export.py", "test_again_export.py"], []))
        names = [test["check"]["name"] for test in accepted]
        self.assertEqual((len(set(names)), [name.rsplit("-", 1)[-1] for name in names]), (2, ["2", "3"]))
        self.assertEqual([item["round"] for item in rejected], ["review"])

    def test_a_leaf_that_has_its_valid_tests_is_asked_only_while_a_test_of_it_is_open(self):
        # core has valid tests: it is a target for its original tests alone, here without scenario files.
        accepted, _, failures, _ = self.design("migrate", ["core"], rounds=2, covered=["core"],
                                               migrate={"core": items("test_cache", "test_internal")})
        self.assertEqual(([(test["capability"], test["migrates"]) for test in accepted], failures),
                         ([("core", [OLD + "test_cache"])], []))
        self.assertEqual(len(self.logged("migrate")), 1)  # both tests were dealt with: no second round
        # One that deals with none of them is asked again, and they stay open: nothing is left out for it.
        self.log.unlink()
        accepted, rejected, _, _ = self.design("ignore", ["core"], rounds=2, covered=["core"],
                                               migrate={"core": items("test_cache")})
        self.assertEqual(len(self.logged("ignore")), 2)
        self.assertEqual(([test.get("migrates") for test in accepted], self.left_out), ([None], []))
        # Without a test to migrate such a leaf is no target at all.
        self.log.unlink()
        self.assertEqual(self.design("migrate", ["core"], covered=["core"])[0], [])
        self.assertFalse(self.log.exists())

    def test_each_test_goes_to_the_designer_of_the_leaf_it_belongs_to(self):
        def record(*tests, check=("core",)):
            return [{"name": "old-tests", "check": {"name": "old-tests", "argv": ["python", "-m", "pytest", "tests/test_old.py"],
                                                    "capabilities": list(check)},
                     "files": ["tests/test_old.py"], "left_out": "split", "names": [], "tests": list(tests)}]

        def test(name, disposition="migrate", **more):
            return {"id": OLD + name, "coupled": True, "disposition": disposition, **more}

        manifest = {**self.manifest, "original_checks": record(
            test("test_own", reason="reads core._cache", names=["core._cache"], capabilities=["extra"]),
            test("test_check"),                              # no capability of its own: its check's
            test("test_parent", capabilities=["app"]),       # a parent: the first selected leaf under it
            test("test_internal", "internal", reason="private only"), test("test_kept", "kept"))}
        plan = plan_capabilities(self.root, manifest, excluded=[])
        given, outside = leaf_test_design.migration_targets(plan)
        self.assertEqual(given, {"extra": [{"test": OLD + "test_own", "reason": "reads core._cache", "names": ["core._cache"]}],
                                 "core": [{"test": OLD + "test_check", "reason": "", "names": []},
                                          {"test": OLD + "test_parent", "reason": "", "names": []}]})
        self.assertEqual(outside, [])
        self.assertEqual(leaf_test_design.unassigned_migrations(plan), [])
        # A test that names no capability, under a check that names none, belongs to no leaf: nobody is
        # given it, and it is no test outside the selection either. Before, no count of the job held it.
        nowhere = {**self.manifest, "original_checks": record(test("test_own", capabilities=["extra"]), test("test_stray"),
                                                              check=())}
        plan = plan_capabilities(self.root, nowhere, excluded=[])
        self.assertEqual((sorted(leaf_test_design.migration_targets(plan)[0]), leaf_test_design.migration_targets(plan)[1],
                          leaf_test_design.unassigned_migrations(plan)), (["extra"], [], [OLD + "test_stray"]))
        plan = plan_capabilities(self.root, manifest, excluded=[])
        # A test whose capabilities left the selection left with them; one that still names a selected one stays.
        plan = plan_capabilities(self.root, manifest, excluded=["extra"])
        given, outside = leaf_test_design.migration_targets(plan)
        self.assertEqual((sorted(given), outside), (["core"], [OLD + "test_own"]))
        self.assertEqual(leaf_test_design.migration_targets(plan_capabilities(self.root, self.manifest, excluded=[])), ({}, []))
        # A test function that two left-out checks name (the whole suite, and its file) is one thing: given once.
        twice = record(test("test_own", reason="first", capabilities=["extra"]), test("test_check"))
        suite = {**twice[0], "name": "old-suite", "check": {**twice[0]["check"], "name": "old-suite"},
                 "tests": [test("test_own", reason="second", capabilities=["core"]), test("test_only_here")]}
        plan = plan_capabilities(self.root, {**self.manifest, "original_checks": twice + [suite]}, excluded=[])
        given, outside = leaf_test_design.migration_targets(plan)
        self.assertEqual(({leaf: [item["test"].rpartition("::")[2] for item in tests] for leaf, tests in given.items()}, outside),
                         ({"extra": ["test_own"], "core": ["test_check", "test_only_here"]}, []))
        self.assertEqual(given["extra"][0]["reason"], "first")

    def test_a_test_two_checks_name_is_settled_once_and_the_counts_are_the_records(self):
        # Before: a test function named by a check of the whole suite and by a check of its file was given
        # twice and settled under the first check only: the event said "4 migrated, 0 unverified" beside a
        # record with 2 unverified, and the gap never closed.
        from nanolize import execution

        def entry(name, *tests):
            return {"name": name, "check": {"name": name, "argv": ["python", "-m", "pytest", "tests"], "capabilities": ["core"]},
                    "files": ["tests/test_old.py"], "left_out": "split", "names": [],
                    "tests": [{"id": OLD + test, "coupled": True, "disposition": "migrate"} for test in tests]}

        manifest = {**self.manifest, "original_checks": [entry("old-suite", "test_cache", "test_private", "test_open"),
                                                         entry("old-file", "test_cache", "test_private")]}
        plan = plan_capabilities(self.root, manifest, excluded=[])
        given, outside = leaf_test_design.migration_targets(plan)
        self.assertEqual(([item["test"].rpartition("::")[2] for item in given["core"]], outside),
                         (["test_cache", "test_private", "test_open"], []))
        accepted = [{"check": {"name": "contract-core-1"}, "migrates": [OLD + "test_cache"]}]
        left_out = [{"capability": "core", "test": OLD + "test_private", "reason": "private only"}]
        with tempfile.TemporaryDirectory() as directory:
            counts = execution._settle_migration(Path(directory), plan, given, outside, accepted, left_out)
            self.assertEqual(counts, {"total": 3, "given": 3, "not_given": 0, "migrated": 1, "excluded": 1, "unverified": 1,
                                      "unverifiable": 0, "exclusions_dropped": 0, "unassigned": 0})
            record = original_checks.stored(Path(directory), plan)
            # Under both checks, and the record's own totals are the event's numbers.
            for check in record["checks"]:
                self.assertEqual(check["tests"][OLD + "test_cache"], {"state": "migrated", "public": False, "by": "contract-core-1"})
                self.assertEqual(check["tests"][OLD + "test_private"]["state"], "excluded")
            self.assertEqual({key: record["summary"][key] for key in ("migrated", "excluded", "unverified")},
                             {"migrated": 1, "excluded": 1, "unverified": 1})


class ConvertedRecordTests(unittest.TestCase):
    """What a real conversion writes into the record is what the designers are given."""

    def test_the_tests_a_conversion_marks_for_migration_go_to_the_designer_of_their_leaf(self):
        import test_recovered_tests as conversion
        scene = conversion.Scene("converted")
        scene.setUp()
        self.addCleanup(scene.doCleanups)
        manifest, report = scene.converted()
        self.assertEqual(report["checks_split"]["meter tests"]["migrate"], 2)
        plan = plan_capabilities(scene.root, manifest, excluded=[])
        given, outside = leaf_test_design.migration_targets(plan)
        reason = ("The test, or what it uses of its file, reads the private attribute meter.Meter._instances off a name "
                  "it imported.")
        self.assertEqual((given, outside), ({"core": [
            {"test": "tests/tests_meter.py::test_close_forgets", "reason": reason, "names": ["meter.Meter._instances"]},
            {"test": "tests/tests_meter.py::TestTotals::test_count", "reason": reason, "names": ["meter.Meter._instances"]}]}, []))
        # The tests the conversion recovered, judged internal or no behavior test are given to nobody.
        dispositions = {test["id"].rpartition("::")[2]: test["disposition"] for test in conversion.recorded(manifest).values()}
        self.assertEqual({dispositions[item["test"].rpartition("::")[2]] for item in given["core"]}, {"migrate"})
        self.assertGreater(len(dispositions), 2)

    def test_a_record_that_cannot_take_a_test_never_fails_the_job(self):
        from unittest.mock import patch
        from nanolize import execution
        accepted = [{"check": {"name": "contract-core-1"}, "migrates": [OLD + "test_cache"]}]
        left_out = [{"capability": "core", "test": OLD + "test_private", "reason": "private only"}]
        migrate = {"core": items("test_cache", "test_private", "test_open")}
        with tempfile.TemporaryDirectory() as directory:
            for error in (ValueError("No left-out original check has this test"), OSError("disk full")):
                with patch.object(original_checks, "settle", side_effect=error) as settle, \
                        patch.object(original_checks, "stored", side_effect=error):
                    counts = execution._settle_migration(Path(directory), {}, migrate, [OLD + "test_gone"], accepted, left_out)
                self.assertEqual({key: counts[key] for key in ("total", "given", "migrated", "excluded", "unverified")},
                                 {"total": 3, "given": 3, "migrated": 0, "excluded": 0, "unverified": 3})
                self.assertEqual(settle.call_count, 3)

    def test_the_counts_of_a_migration_have_one_denominator(self):
        # Before: "Of 156 original tests given to migrate, 23 are migrated, 47 left out with a reason and
        # 168 stay unverified": given counted what was handed out, the three states every test to migrate.
        from nanolize import execution
        migrate = {"core": items(*("test_%02d" % number for number in range(45)))}
        tests = [item["test"] for item in migrate["core"]]
        accepted = [{"check": {"name": "contract-core-1"}, "migrates": tests[:2]}]
        left_out = [{"capability": "core", "test": tests[2], "reason": "private only"}]
        said = [{"capability": "core", "test": tests[3], "state": "unverifiable", "reason": "It asks a server."},
                {"capability": "core", "test": tests[4], "state": "exclusion_refused", "reason": "r", "review": "v"},
                {"capability": "core", "test": tests[5], "state": "exclusion_not_reviewed", "reason": "r"}]
        states = {tests[0]: "migrated", tests[1]: "migrated", tests[2]: "excluded"}
        with tempfile.TemporaryDirectory() as directory, patch.object(original_checks, "settle"), \
                patch.object(original_checks, "stored"), patch.object(original_checks, "states", return_value=states):
            counts = execution._settle_migration(Path(directory), {}, migrate, [], accepted, left_out, handed=tests[:40],
                                                 not_migrated=said, unassigned=2)
        self.assertEqual(counts, {"total": 45, "given": 40, "not_given": 5, "migrated": 2, "excluded": 1, "unverified": 42,
                                  "unverifiable": 1, "exclusions_dropped": 2, "unassigned": 2})
        self.assertEqual(counts["migrated"] + counts["excluded"] + counts["unverified"], counts["total"])
        self.assertEqual(execution._migration_ended(counts),
                         " Of 45 original tests to migrate, 2 are migrated, 1 left out with a reason and 42 stay unverified; "
                         "of those, 1 could not be checked where a designer runs or assert on a docstring, 2 were left out by their designer and not "
                         "taken as left out and 5 were never given to a designer.")
        self.assertEqual(execution._migration_ended({**counts, "unverifiable": 0, "exclusions_dropped": 0}),
                         " Of 45 original tests to migrate, 2 are migrated, 1 left out with a reason and 42 stay unverified; "
                         "of those, 5 were never given to a designer.")
        self.assertEqual(execution._migration_ended({**counts, "unverifiable": 0, "exclusions_dropped": 0, "not_given": 0}),
                         " Of 45 original tests to migrate, 2 are migrated, 1 left out with a reason and 42 stay unverified.")


# In a job: one runner for the designers and the reviewers; the payload says which it is.
JOB_RUNNER = """import json, sys
result = sys.argv[1]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
if "leaf" in payload:
    given = [item["test"] for item in payload.get("migration", [])]
    answer = {"tests": [{"path": payload["directory"] + "test_read.py", "content": %(read)r, "features": [], "knowledge_ids": [],
                         "migrates": given[:1]}],
              # The second test is left out whole; of the first, which the file stands for, a part is.
              "excluded": [{"test": key, "reason": "It checks the private cache only."} for key in given[1:2]]
              + [{"test": key, "reason": "Its comparison on a device needs a GPU."} for key in given[:1]
                 if key.endswith("test_cache")],
              "unverifiable": [{"test": key, "reason": "It asks a server."} for key in given if key.endswith("test_server")]}
elif "excluded" in payload:
    answer = {"verdicts": [{"test": item["test"], "accept": True, "reason": "internal"} for item in payload["excluded"]]}
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
"""
READ = "import core\n\n\ndef test_read():\n    assert core.read({'x': 0}, 'x', 9) == 0\n"


class JobMigrationTests(unittest.TestCase):
    setUp = execution_fixture.ExecutionTests.setUp
    git = execution_fixture.ExecutionTests.git
    write_runner = execution_fixture.ExecutionTests.write_runner
    controller = execution_fixture.ExecutionTests.controller
    selection = execution_fixture.ExecutionTests.selection
    wait = execution_fixture.ExecutionTests.wait
    private = execution_fixture.ExecutionTests.private

    def test_a_job_settles_how_each_original_test_marked_for_migration_ended(self):
        (self.base / "leaf.py").write_text(JOB_RUNNER % {"read": READ})
        (self.root / "tests/run_one.py").write_text(RUN_ONE)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A runner for one test file")

        def test(name, disposition="migrate", **more):
            return {"id": OLD + name, "coupled": True, "disposition": disposition, **more}

        self.manifest["original_checks"] = [{
            "name": "old-tests", "files": ["tests/test_old.py"], "left_out": "split", "names": [],
            "check": {"name": "old-tests", "argv": [sys.executable, "-m", "pytest", "tests/test_old.py"], "capabilities": ["core"]},
            "tests": [test("test_cache", reason="reads core._cache", names=["core._cache"]), test("test_private"),
                      test("test_open"), test("test_server"), test("test_internal", "internal", reason="private only"),
                      test("test_export", capabilities=["extra"]),
                      # A test the conversion recovered: it names the check that stands for it. The trial of a
                      # designed file plans its own checks alone; with this record in its manifest that plan
                      # was refused for naming a check it did not hold, and the whole design stopped (tomli).
                      test("test_public", "recovered", check=self.manifest["checks"][0]["name"])]}]
        # A second left-out check that names no capability, with a test that names none: it belongs to no leaf.
        self.manifest["original_checks"].append({
            "name": "old-loose", "files": ["tests/test_loose.py"], "left_out": "split", "names": [],
            "check": {"name": "old-loose", "argv": [sys.executable, "-m", "pytest", "tests/test_loose.py"], "capabilities": []},
            "tests": [{"id": "tests/test_loose.py::test_stray", "coupled": True, "disposition": "migrate"}]})
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        leaf = [sys.executable, "-B", str(self.base / "leaf.py"), "{result_path}"]
        template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"], "env": {"PYTHONPATH": "."}}
        controller = self.controller(check_validation={**POLICY, "strict": False, "runner_argv": leaf,
                                                       "test_template": template})
        result = self.wait(controller, controller.submit(self.selection(controller), "migration"), timeout=240)
        design = json.loads(self.private(result, "designed-tests.json").read_text())
        path = FOLDER + "core/test_read.py"
        self.assertEqual([(item["path"], item["capability"], item["migrates"]) for item in design["accepted"]], [(path, "core", 1)])
        # The one migrated test is migrated without a part of it, and the counts say so apart (review D-6:
        # a test migrated in part read as a migration like any other wherever the job counted).
        self.assertEqual(design["migration"], {"total": 4, "given": 4, "not_given": 0, "migrated": 1, "excluded": 1,
                                               "unverified": 2, "migrated_in_part": 1, "unverifiable": 1,
                                               "exclusions_dropped": 0, "unassigned": 1})
        # Why a test that was given ended unverified, where its designer or the reviewer said so.
        self.assertEqual(design["not_migrated"], [{"capability": "core", "test": OLD + "test_server", "state": "unverifiable",
                                                   "reason": "It asks a server."}])
        # And of a test that counts as migrated, the part its designer says the file left out.
        self.assertEqual(design["migrated_in_part"], [{"capability": "core", "test": OLD + "test_cache",
                                                       "reason": "Its comparison on a device needs a GPU."}])
        plan = json.loads(self.private(result, "plan.json").read_text())
        record = original_checks.load(Path(self.private(result, "plan.json")).parent, plan)
        states = record["checks"][0]["tests"]
        self.assertEqual({key.rpartition("::")[2]: value["state"] for key, value in states.items()}, {
            "test_cache": "migrated", "test_private": "excluded", "test_open": "unverified", "test_server": "unverified",
            "test_internal": "excluded",
            "test_export": "excluded", "test_public": "kept"})
        self.assertNotIn("Test design stopped", " ".join(event["message"] for event in result["events"]))
        self.assertEqual(states[OLD + "test_cache"]["by"], design["accepted"][0]["check"])
        self.assertEqual(states[OLD + "test_private"]["reason"], "It checks the private cache only.")
        self.assertEqual(states[OLD + "test_export"]["reason"], "Its capabilities are outside this job's selection.")
        self.assertEqual(record["checks"][1]["tests"]["tests/test_loose.py::test_stray"]["state"], "unverified")
        self.assertEqual((record["summary"]["migrated"], record["summary"]["unverified"]), (1, 3))
        # Two tests are not verified, so the job delivers with that gap; its event counts how the tests ended.
        self.assertEqual(result["status"], "completed_with_gaps", result)
        events = " ".join(event["message"] for event in result["events"])
        self.assertIn("Designing tests. 4 original tests that could not stay as written are given to the designers of 1 leaves "
                      "to migrate.", events)
        self.assertIn("Of 4 original tests to migrate, 1 are migrated, 1 left out with a reason and 2 stay unverified; of "
                      "those, 1 could not be checked where a designer runs or assert on a docstring.", events)
        self.assertIn("1 of the migrated tests were migrated without a part of them that their designer names", events)
        # ... with every reason a designer is told to leave a part out for and to say so: the part checks internal
        # state only, it runs only on a device that cannot be had (test_designer.migration), or it needs a
        # capability the job leaves out (test_designer.edition). The event and the host's reference for the field
        # named the first two.
        told = leaf_test_design.prompts.text("test_designer.migration"), leaf_test_design.prompts.text("test_designer.edition")
        for words, entry in (("because that rest checks internal state only", told[0]), ("and that it needs a device", told[0]),
                             ("say in excluded which part you left out and which capability it needs", told[1])):
            self.assertIn(words, entry)
        said = events[events.index("1 of the migrated tests were migrated without"):]
        page = " ".join((Path(__file__).resolve().parents[1] / "skills" / "nanolize-run" / "references"
                         / "events-and-results.md").read_text(encoding="utf-8").split())
        for reason in ("it checks internal state only", "it runs only on a device that cannot be had",
                       "it needs a capability the job leaves out"):
            self.assertIn(reason, said[:said.index("nothing checks that part")])
            self.assertIn(reason, page[page.index("`migration.migrated_in_part`"):][:900])
        # The test that belongs to no selected leaf is said when the step starts, whatever the step then does.
        self.assertIn("1 original tests that could not stay as written belong to no selected leaf: they are given to no "
                      "designer and stay unverified.", events)
        self.assertNotIn("test_cache", json.dumps(result))  # no public record names an original test
        self.assertEqual(self.git("show", result["branch"] + ":" + path), READ.strip())

    def test_a_job_says_the_tests_that_belong_to_no_leaf_when_no_leaf_is_given_any(self):
        # Before: such tests were counted in the sentence about the tests given to the designers, so a job
        # in which no leaf was given a test said nothing of them, though it designed tests for other reasons.
        (self.base / "leaf.py").write_text(JOB_RUNNER % {"read": READ})
        (self.root / "tests/run_one.py").write_text(RUN_ONE)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A runner for one test file")
        self.manifest["original_checks"] = [{
            "name": "old-loose", "files": ["tests/test_loose.py"], "left_out": "split", "names": [],
            "check": {"name": "old-loose", "argv": [sys.executable, "-m", "pytest", "tests/test_loose.py"], "capabilities": []},
            "tests": [{"id": "tests/test_loose.py::test_stray", "coupled": True, "disposition": "migrate"}]}]
        # extra is selected in this job and its only check does not depend on it: the design runs for it.
        self.manifest["checks"].append({"name": "extra-weak", "capabilities": ["extra"],
                                        "argv": [sys.executable, "-B", "-c", "import extra"]})
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        leaf = [sys.executable, "-B", str(self.base / "leaf.py"), "{result_path}"]
        template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"], "env": {"PYTHONPATH": "."}}
        controller = self.controller(check_validation={**POLICY, "strict": False, "runner_argv": leaf,
                                                       "test_template": template})
        result = self.wait(controller, controller.submit({**self.selection(controller), "excluded": []}, "stray"), timeout=240)
        design = json.loads(self.private(result, "designed-tests.json").read_text())
        self.assertEqual({item["capability"] for item in design["rejected"]}, {"extra"})  # the design ran
        self.assertEqual((design["migration"]["total"], design["migration"]["unassigned"]), (0, 1))
        events = " ".join(event["message"] for event in result["events"])
        self.assertIn("1 original tests that could not stay as written belong to no selected leaf: they are given to no "
                      "designer and stay unverified.", events)
        self.assertNotIn("original tests to migrate", events)  # nothing was given to a designer: no sentence of none


if __name__ == "__main__":
    unittest.main()
