# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The design calls of a controller job, in whole jobs: where main's rules for a design meet them.

A controller job may design more than once before its seal, and for the leaves it names (the
branch). main's design also writes performance files, sends a file a reviewer vetoed back once, and
counts how each original test to migrate ended. A review of the merge examined where these meet and
wrote a test for each meeting that nothing covered. test_design_calls_performance tests the same
function with stand-ins for the designers; here the designers' sessions, their files, the trials
and one comparison of the kernel are real (scripted runners, the real pytest; no model):

- the first call writes the performance files of every leaf and the contract, says leaf by leaf
  what it accepted, and a later call leaves the contract alone; the seal freezes it, and a
  candidate is measured against the contract's commit;
- with scenario files for every leaf, only the leaf a call names is asked for them, and only once;
- a performance file a reviewer vetoes goes back once, also in a call that named another leaf;
- each call sends a vetoed test file back once, and the record keeps every call's refused files
  that nobody was asked to correct;
- the counts of a migration over three calls that name their leaves;
- a worker's stop raised under a capture before the seal is no compute node that cannot be used.
"""
import importlib.util
import json
import sys
import unittest
from unittest.mock import patch

import test_leaf_test_design as design
import test_next_freeze as next_freeze
import test_performance_design as timed
import test_regressions_freeze as frozen
from nanolize import check_executor, execution, performance, run_dashboard
from nanolize.job_tools import freeze, invoke, ledger, read_state
from nanolize.strategies import advice, controller

FOLDER = "tests/nanolize_contracts/"
OLD = "tests/test_structure.py"
TEST = "import extra\n\n\ndef test_export():\n    assert extra.export(5) == '5'\n"
COUNT = timed.COUNT_READS
# One runner for the designers and the reviewers of a job. A designer answers by what its payload asks for:
# leaf extra's test where it is asked for tests, leaf core's count file where it is asked for performance files.
# A reviewer accepts every file, but a count file in a job whose mode file says "veto". Every payload is logged.
RUNNER = """import json, sys
from pathlib import Path
result, log, mode = sys.argv[1], sys.argv[2], Path(sys.argv[3])
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps(payload) + "\\n")
said = mode.read_text().strip() if mode.exists() else ""
if "leaf" in payload:
    leaf, directory, wanted = payload["leaf"]["id"], payload["directory"], payload.get("wanted")
    answer = {"tests": []}
    if leaf == "extra" and wanted in (None, "tests_and_scenarios"):
        answer["tests"] = [{"path": directory + "test_export.py", "content": %(test)r, "features": [], "knowledge_ids": []}]
    if "performance" in payload:
        if leaf == "core":
            answer["performance"] = [{"path": directory + "count_reads.py", "content": %(count)r, "kind": "count"}]
        else:
            answer.update(performance=[], performance_none="It only turns a value into text.")
else:
    answer = {"verdicts": [{"path": test["path"], "accept": not (said == "veto" and "count_" in test["path"]),
                            "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
""" % {"test": TEST, "count": COUNT}
# The job's author: both selected files; told "slow" in its instructions, a read that looks its key up three times.
AUTHOR = """from pathlib import Path
import json, sys
root, control = map(Path, sys.argv[1:3]); sys.stdin.read()
path = control / 'feedback.json'
feedback = json.loads(path.read_text()) if path.exists() else {}
slow = 'slow' in ((feedback.get('controller_request') or {}).get('instructions') or '')
(root / 'core.py').write_text(%(slow)r if slow else %(fast)r)
(root / 'extra.py').write_text('def export(value):\\n    return str(value)\\n')
""" % {"fast": "def read(config, key, default):\n    return config[key] if key in config else default\n",
       "slow": "def read(config, key, default):\n    if key in config and key in config and key in config:\n"
               "        return config[key]\n    return default\n"}
FILES = {"extra": {"test_export.py": TEST,
                   "test_zero.py": "import extra\n\n\ndef test_zero():\n    assert extra.export(0) == '0'\n"},
         "core": {"test_stored.py": "import core\n\n\ndef test_stored():\n    assert core.read({'x': 0}, 'x', 9) == 0\n",
                  "test_default.py": "import core\n\n\ndef test_default():\n    assert core.read({}, 'x', 9) == 9\n"}}
# A designer that writes its leaf's two files (the first stands for the original tests it was given) and, asked
# for a revision, lists the files to correct as they lie in its workspace; a reviewer that vetoes test_zero.py
# and test_default.py, every time.
REVISING = """import json, re, sys
result, log = sys.argv[1:3]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps(payload) + "\\n")
FILES = %(files)r
if "leaf" in payload:
    leaf, directory = payload["leaf"]["id"], payload["directory"]
    if payload.get("wanted") == "revision":
        answer = {"tests": [{"path": path, "features": [], "knowledge_ids": []} for path in payload["revise"]]}
    else:
        given = [item["test"] for item in payload.get("migration") or []]
        answer = {"tests": [{"path": directory + name, "content": content, "features": [], "knowledge_ids": [],
                             **({"migrates": given} if given and not index else {})}
                            for index, (name, content) in enumerate(FILES[leaf].items())]}
else:
    answer = {"verdicts": [{"path": test["path"], "reason": "it would pass whatever the leaf did",
                            "accept": not test["path"].endswith(("test_zero.py", "test_default.py"))}
                           for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
""" % {"files": FILES}
# Designers of a migration over several calls. Until the phase file says "b" a file stands for test_cache
# alone, test_private is left out with a reason and test_server is called unverifiable; from then on one
# file stands for every test it is given. A reviewer accepts every file and every exclusion.
MIGRATING = """import json, sys
result, log, phase = sys.argv[1:4]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
directory = payload.get("directory", "")
if "leaf" in payload:
    given = [item["test"] for item in payload.get("migration", [])]
    later = open(phase).read().strip() == "b"
    stands = given if later else [key for key in given if key.endswith("test_cache")]
    answer = {"tests": [], "excluded": [], "unverifiable": []}
    if stands:
        answer["tests"] = [{"path": directory + ("test_later.py" if later else "test_read.py"), "content": %(read)r,
                            "features": [], "knowledge_ids": [], "migrates": stands}]
    if not later:
        answer["excluded"] = [{"test": key, "reason": "It checks the private cache only."} for key in given
                              if key.endswith("test_private")]
        answer["unverifiable"] = [{"test": key, "reason": "It asks a server."} for key in given
                                  if key.endswith("test_server")]
    if payload["leaf"]["id"] == "extra":
        answer["tests"].append({"path": directory + "test_export.py", "content": %(test)r, "features": [],
                                "knowledge_ids": []})
elif "excluded" in payload:
    answer = {"verdicts": [{"test": item["test"], "accept": True, "reason": "internal"} for item in payload["excluded"]]}
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
""" % {"read": timed.READ, "test": design.JOB_TEST}


def stamp(path):
    """What tells a file written again from the one that was there (each write replaces it)."""
    status = path.stat()
    return status.st_ino, status.st_mtime_ns, status.st_size


class DesigningJob(frozen.DesignJob):
    """test_regressions_freeze's controller job (leaf core has its valid tests, leaf extra has none), up to
    its captured baseline, with the leaf sessions of ``runner``."""

    def owed(self, config, then=None):
        """The capture a design that committed files owes, taken here. A design ends at its commit, and the
        mainline captures the baseline with its tests once: its next step, unless leaves are left to design
        for (``then``), for which it designs first, so that several designs pay one capture."""
        state = read_state(config)
        self.assertIsNotNone(freeze.capture_owed(state))
        step = advice.step(state)
        self.assertEqual((step.tool, step.params.get("leaves")),
                         ("design_leaf_tests", then) if then else ("capture_baseline", None))
        return self.op(config, "capture_baseline")

    def job(self, runner, *arguments, template=None, **settings):
        self.repository()
        (self.base / "leaf.py").write_text(runner)
        self.log = self.base / "leaf.log"
        leaf = [sys.executable, "-B", str(self.base / "leaf.py"), "{result_path}", str(self.log), *map(str, arguments)]
        validation = settings.pop("validation", {})
        policy = {**design.POLICY, "strict": False, "runner_argv": leaf, "budget_seconds": 1200,
                  **({"test_template": template} if template else {}), **validation}
        owner = self.controller(strategy="controller", controller_policy={"runner_argv": next_freeze.PASS},
                                check_validation=policy, max_attempts=4, **settings)
        with patch.object(owner, "_launch"):
            job = owner.submit({**self.selection(owner), "excluded": []}, "designing")
        self.config, self.directory = json.loads(self.private(job, "config.json").read_text()), self.private(job, "")
        for name in ("create_workspace", "capture_baseline"):
            self.op(self.config, name)
        return self.config, self.directory

    def logged(self):
        """The payloads of the designers' sessions so far, in order."""
        lines = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return [item for item in lines if "leaf" in item]

    def events(self):
        return [event["message"] for event in json.loads((self.directory / "public.json").read_text())["events"]]


def migrating(case, *names, capabilities=("core",), file=OLD, name="structure tests"):
    """An entry of ``case``'s manifest for the tests ``names`` of ``file`` that a conversion marked for migration."""
    (case.root / file).write_text("import core\n\n" + "".join(
        "\ndef %s():\n    assert core._cache == {}\n" % item for item in names))
    return {"name": name, "files": [file], "left_out": "private_structure", "names": ["core._cache"],
            "check": {"name": name, "capabilities": list(capabilities), "env": {"PYTHONPATH": "."},
                      "argv": [sys.executable, "-B", "bin/pytest", file]},
            "tests": [{"id": file + "::" + item, "coupled": True, "disposition": "migrate",
                       "reason": "The test reads the private attribute core._cache.", "names": ["core._cache"],
                       "capabilities": list(capabilities)} for item in names]}


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class TimedDesignJob(DesigningJob):
    """The job with performance acceptance on: the designed files run under the real pytest of this interpreter,
    and the performance file is a count file, so no benchmark is timed."""

    def timed(self, scenarios=None):
        self.mode = self.base / "mode"
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "{test_file}",
                             "--junitxml={junit_path}"], "env": {"PYTHONPATH": "."}}
        # Scope "leaves": every selected leaf that can have a criterion is measured, which is what these tests
        # are about (the default scope measures the project's own claims: tests/test_performance_declared_design.py).
        return self.job(RUNNER, self.mode, template=template, performance={"scope": "leaves"},
                        validation={"scenarios": scenarios} if scenarios else {})

    def asked(self):
        """(leaf, wanted, whether it was asked for performance files) of every designer session so far."""
        return [(item["leaf"]["id"], item.get("wanted"), "performance" in item) for item in self.logged()]

    def contract(self):
        return json.loads((self.directory / performance.CONTRACT).read_text())

    def plan(self):
        return json.loads((self.directory / "plan.json").read_text())


class PerformanceCallsTests(TimedDesignJob):
    def test_the_first_call_writes_the_contract_for_every_leaf_and_a_later_call_leaves_it_alone(self):
        config, directory = self.timed()
        self.assertEqual(freeze.order(config), ("create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract"))
        before = self.plan()["git_head"]
        # The first call names the leaf that has its valid tests: no test is designed, and the performance
        # files are designed all the same, for every leaf that can have a criterion.
        first = invoke(config, "design_leaf_tests", {"leaves": ["core"]})
        self.assertEqual((first["outcome"], first["plan_changed"]), ("done", True), first)
        self.assertEqual(sorted(self.asked()), [("core", "performance", True), ("extra", "performance", True)])
        contract, plan = self.contract(), self.plan()
        self.assertEqual({leaf: item["criteria"] for leaf, item in contract["leaves"].items()}, {"core": 1, "extra": 0})
        self.assertEqual(contract["leaves"]["extra"]["reason"], "designer_declined")
        self.assertEqual([(item["kind"], item["capability"]) for item in contract["files"]], [("count", "core")])
        self.assertEqual(contract["original_git_head"], plan["git_head"])
        self.assertNotEqual(plan["git_head"], before)
        # Its result: what it accepted leaf by leaf (the performance file apart), no leaf named as given none, and
        # what it left for a later call.
        self.assertEqual(first["per_leaf"], [{"leaf": "core", "accepted": 0, "pinned": 0, "rejected": {},
                                              "performance": {"accepted": 1, "rejected": {}}}])
        self.assertEqual((first["recapture_owed"], first["committed"]),
                         (True, {"tests": 0, "scenarios": 0, "performance": 1}))
        self.assertNotIn("not_targeted", first)
        self.assertEqual(first["left"], {"leaves_without_valid_test": ["extra"]})
        self.assertEqual(first["sessions"], {"started": 3, "completed": 3, "failed": {}})  # two designers, one review
        record = self.designed(directory)
        self.assertEqual((record["leaves"], record["accepted"], "calls" in record), ([], [], False))
        self.assertEqual(([item["path"].rsplit("/", 1)[1] for item in record["performance"]], record["performance_declined"]),
                         (["count_reads.py"], [{"capability": "extra", "reason": "It only turns a value into text."}]))
        # The advice designs for what the call left before it captures the baseline (one capture for both)
        # and seals, and the context says what is left. The capture is taken by hand here, before that design.
        self.owed(config, then=["extra"])
        state = read_state(config)
        step = advice.step(state)
        self.assertEqual((step.tool, step.params), ("design_leaf_tests", {"leaves": ["extra"]}))
        context = controller._context(state, step, 1, 600, None)
        self.assertEqual((context["design_left"], context["job"]["performance"]["criteria"]),
                         ({"leaves_without_valid_test": ["extra"]}, 1))
        # The later call: it designs extra's test, asks nobody for a performance file and leaves the contract as it is.
        written, held = stamp(directory / performance.CONTRACT), (directory / performance.CONTRACT).read_bytes()
        second = invoke(config, "design_leaf_tests")
        self.assertEqual((second["outcome"], second["plan_changed"]), ("done", True), second)
        self.assertEqual(self.asked()[2:], [("extra", "tests_and_scenarios", False)])
        self.assertEqual((stamp(directory / performance.CONTRACT), (directory / performance.CONTRACT).read_bytes()),
                         (written, held))
        self.assertEqual([row["leaf"] for row in second["per_leaf"]], ["extra"])
        self.assertNotIn("performance", second["per_leaf"][0])
        # The contract's commit is the first call's, which the original still holds under its new head.
        later = self.plan()["git_head"]
        self.assertNotEqual(later, contract["original_git_head"])
        original = directory / freeze.ORIGINAL
        self.assertEqual(execution._text_git(original, "rev-parse", "HEAD"), later)
        self.assertEqual(execution._git(original, "merge-base", "--is-ancestor", contract["original_git_head"], later,
                                        check=False).returncode, 0)
        # designed-tests.json after both: every call's record, and at the top what a reader of one record reads.
        record = self.designed(directory)
        self.assertEqual((record["leaves"], [item["path"].rsplit("/", 1)[1] for item in record["accepted"]],
                          [item["path"].rsplit("/", 1)[1] for item in record["performance"]],
                          record["performance_declined"], "performance_not_designed" in record, len(record["calls"])),
                         (["extra"], ["test_export.py"], ["count_reads.py"],
                          [{"capability": "extra", "reason": "It only turns a value into text."}], False, 2))
        # Nothing is left: the advice captures what the second call owes and seals, and the seal freezes the
        # contract with the other records.
        self.owed(config)
        self.assertEqual(advice.step(read_state(config)).tool, "seal_contract")
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")
        hashes = json.loads((directory / "checkpoint.json").read_text())["frozen_hashes"]
        self.assertIn(str(directory / performance.CONTRACT), hashes)
        self.assertIn(str(directory / "designed-tests.json"), hashes)
        self.assertEqual(invoke(config, "design_leaf_tests")["reason"], "The job's contract is already frozen")
        (directory / performance.CONTRACT).write_bytes(held.replace(b'"criterion": true', b'"criterion": false'))
        with self.assertRaisesRegex(execution.CheckpointInvalid, "Frozen evidence"):
            execution._validate_checkpoint(config)
        (directory / performance.CONTRACT).write_bytes(held)
        # A candidate is measured by the kernel itself against the contract's commit, not the original's head.
        self.runner.write_text(AUTHOR)
        self.assertEqual(invoke(config, "run_agent")["outcome"], "completed")
        self.assertEqual(invoke(config, "save_candidate", {"reason": "The first implementation"})["outcome"], "done")
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        state = read_state(config)
        self.assertEqual((advice.advise(state)["next"]["missing"], advice.step(state).tool),
                         (["performance"], "compare_performance"))
        measured = invoke(config, "compare_performance")
        self.assertEqual((measured["outcome"], measured["criteria"], measured["passed"], measured["failed"]),
                         ("passed", 1, 1, []), measured)
        entry, found = ledger.current(read_state(config), "performance")
        self.assertEqual((found["original_git_head"], found["candidate_git_head"], entry["candidate"]),
                         (contract["original_git_head"], execution._text_git(directory / "worktree", "rev-parse", "HEAD"),
                          "candidate-1"))
        # A candidate that does more work than the count file allows fails it.
        self.assertEqual(invoke(config, "run_agent", {"role": "repair", "instructions": "slow"})["outcome"], "completed")
        self.assertEqual(invoke(config, "save_candidate", {"reason": "Three lookups"})["outcome"], "done")
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        slower = invoke(config, "compare_performance")
        self.assertEqual((slower["outcome"], [(item["id"], item["capability"], item["kind"]) for item in slower["failed"]]),
                         ("failed", [("perf-1", "core", "count")]), slower)

    def test_only_the_leaf_a_call_names_is_asked_for_scenario_files_and_only_once(self):
        # The owner's policy wants scenario files for every leaf. The first call names core alone. extra, which
        # the call did not name, gets its session for performance files and for nothing else (before: it was
        # asked for scenario files too, as a leaf that has its valid tests, and the next call asked again).
        config, directory = self.timed(scenarios="all")
        first = invoke(config, "design_leaf_tests", {"leaves": ["core"]})
        self.assertEqual(first["outcome"], "done", first)
        asked = {leaf: wanted for leaf, wanted, measured in self.asked() if measured}
        self.assertEqual(asked, {"core": "scenarios", "extra": "performance"})
        self.assertEqual((self.designed(directory)["leaves"], first["left"]), (["core"], {"leaves_without_valid_test": ["extra"]}))
        # The later call designs extra's test. core had its turn for scenario files: a leaf gets them once.
        count = len(self.asked())
        self.assertEqual(invoke(config, "design_leaf_tests")["outcome"], "done")
        self.assertEqual({leaf for leaf, _, _ in self.asked()[count:]}, {"extra"})

    def test_a_vetoed_performance_file_goes_back_once_in_a_call_that_named_another_leaf(self):
        path = FOLDER + "core/count_reads.py"
        config, directory = self.timed()
        self.mode.write_text("veto")
        first = invoke(config, "design_leaf_tests", {"leaves": ["extra"]})
        self.assertEqual((first["outcome"], first["plan_changed"]), ("done", True), first)
        # core, which the call did not name, is asked for its performance file, and once more after the veto,
        # for it alone; extra is asked once.
        self.assertEqual(sorted(self.asked()), [("core", "performance", True), ("core", "performance", True),
                                                ("extra", "tests_and_scenarios", True)])
        again = [item for item in self.logged() if item["leaf"]["id"] == "core"][1]
        self.assertEqual([(item["path"], item["reasons"][0]) for item in again["feedback"]], [(path, "reviewer_veto")])
        # No revision (the leaf is asked for a performance file, as it was before the veto), but the session
        # starts from the vetoed file, which is in its workspace as the reviewer read it.
        self.assertNotIn("revise", again)
        self.assertEqual(again["earlier_files"], [path])
        # Per leaf, the performance file is counted apart from the tests, by its reason code.
        self.assertEqual({row["leaf"]: (row["accepted"], row["rejected"], row.get("performance")) for row in first["per_leaf"]},
                         {"extra": (1, {}, None), "core": (0, {}, {"accepted": 0, "rejected": {"reviewer_veto": 2}})})
        self.assertEqual(first["sessions"], {"started": 5, "completed": 5, "failed": {}})
        record = self.designed(directory)
        self.assertEqual(([item["path"].rsplit("/", 1)[1] for item in record["accepted"]], record["performance"],
                          [(item["round"], item["path"], item["performance"]) for item in record["rejected"]]),
                         (["test_export.py"], [], [("review", path, "count")] * 2))
        # The second veto is the one nobody was asked to correct, marked as a performance file.
        self.assertEqual(record["unrevised"], [{"round": "review", "capability": "core", "path": path,
                                                "performance": "count"}])
        contract = self.contract()
        self.assertEqual((contract["files"], contract["leaves"]["core"], contract["leaves"]["extra"]["reason"]),
                         ([], {"criteria": 0, "reason": "no_accepted_file"}, "designer_declined"))
        # The event says the two refusals with the performance files, and not as files nothing checks any more.
        said = " ".join(self.events())
        self.assertIn("Accepted 1 designed tests for 1 leaves; 0 proposals rejected.", said)
        self.assertIn("Accepted 0 performance files with 0 criteria for 0 leaves; 2 performance files rejected.", said)
        self.assertNotIn("were not given back to a designer", said)
        shown = run_dashboard._design_summary(directory / "designed-tests.json")
        self.assertEqual((shown["accepted"], shown["rejected"], shown["unrevised"]), (1, 0, 0))
        # The job has its contract: once the capture the call owes is made, nothing is left to design, and no
        # later call writes a performance file.
        self.owed(config)
        self.assertEqual(advice.step(read_state(config)).tool, "seal_contract")
        written = stamp(directory / performance.CONTRACT)
        self.mode.write_text("")
        later = invoke(config, "design_leaf_tests", {"leaves": ["core"]})
        self.assertEqual((later["outcome"], later["reason"], later["not_targeted"]),
                         ("not_run", "no_target", {"has_valid_test": ["core"]}))
        self.assertEqual(stamp(directory / performance.CONTRACT), written)


class RevisionTests(DesigningJob):
    def repository(self, test=design.JOB_TEST):
        entry = migrating(self, "test_shape")
        super().repository(test)
        self.manifest["original_checks"] = [entry]

    def revising(self):
        """(leaf, wanted, the files to revise) of every designer session so far, in order."""
        return [(item["leaf"]["id"], item.get("wanted"), [path.rsplit("/", 1)[1] for path in item.get("revise") or []])
                for item in self.logged()]

    def test_each_design_call_sends_a_vetoed_file_back_once_and_the_record_keeps_every_calls_unrevised_files(self):
        config, directory = self.job(REVISING)
        zero, default = FOLDER + "extra/test_zero.py", FOLDER + "core/test_default.py"
        # The first call, for the leaf without a valid test.
        first = invoke(config, "design_leaf_tests", {"leaves": ["extra"]})
        self.assertEqual((first["outcome"], first["plan_changed"]), ("done", True), first)
        self.assertEqual(self.revising(), [("extra", None, []), ("extra", "revision", ["test_zero.py"])])
        # Per leaf: the file that stayed is accepted once; the vetoed file and its corrected version are two
        # refusals of one path (the record keeps both), neither of them an accepted test.
        self.assertEqual(first["per_leaf"], [{"leaf": "extra", "accepted": 1, "pinned": 0,
                                              "rejected": {"reviewer_veto": 2}}])
        # The sessions of the call count the revision's designer and the second review.
        self.assertEqual(first["sessions"], {"started": 4, "completed": 4, "failed": {}})
        record = self.designed(directory)
        self.assertEqual(([item["path"] for item in record["accepted"]], [(item["round"], item["path"]) for item in record["rejected"]]),
                         ([FOLDER + "extra/test_export.py"], [("review", zero), ("review", zero)]))
        # Only the second veto is one nobody was asked to correct.
        self.assertEqual(record["unrevised"], [{"round": "review", "capability": "extra", "path": zero, "cases": 1}])
        self.assertEqual(first["left"], {"original_tests_to_migrate": {"tests": 1, "leaves": {"core": 1}}})
        self.assertTrue(any("1 of the refused files, holding 1 tests and scenario functions, were not given back to a "
                            "designer" in message for message in self.events()), self.events())
        # The second call, which the advice names before the capture the first owes and after it alike: the
        # leaf with an original test to migrate.
        self.assertEqual(self.owed(config, then=["core"])["leaves_without_valid_test"], [])
        step = advice.step(read_state(config))
        self.assertEqual((step.tool, step.params), ("design_leaf_tests", {"leaves": ["core"]}))
        second = invoke(config, step.tool, step.params)
        self.assertEqual((second["outcome"], second["plan_changed"]), ("done", True), second)
        self.assertEqual(self.revising()[2:], [("core", None, []), ("core", "revision", ["test_default.py"])])
        self.assertEqual(second["per_leaf"], [{"leaf": "core", "accepted": 1, "pinned": 0, "rejected": {"reviewer_veto": 2},
                                               "migration": {"migrated": 1, "excluded": 0, "unverified": 0}}])
        # Its own sessions alone: the first call's lie in the directory the second's is made in.
        self.assertEqual(second["sessions"], {"started": 4, "completed": 4, "failed": {}})
        self.assertEqual(freeze.sessions(directory / "design", own=False)["started"], 8)
        record = self.designed(directory)
        self.assertEqual([call.get("unrevised") for call in record["calls"]],
                         [[{"round": "review", "capability": "extra", "path": zero, "cases": 1}],
                          [{"round": "review", "capability": "core", "path": default, "cases": 1}]])
        # The top of the record holds both calls' unrevised files, as it holds both calls' accepted and rejected ones.
        self.assertEqual(record["unrevised"], [item for call in record["calls"] for item in call["unrevised"]])
        self.assertEqual(([item["path"].rsplit("/", 1)[1] for item in record["accepted"]], len(record["rejected"]),
                          record["leaves"], record["migration"]["migrated"]),
                         (["test_export.py", "test_stored.py"], 4, ["core", "extra"], 1))
        # The run page counts them for the job and for each call.
        shown = run_dashboard._design_summary(directory / "designed-tests.json")
        self.assertEqual((shown["accepted"], shown["rejected"], shown["unrevised"], shown["unrevised_cases"],
                          [(call["unrevised"], call["designed_for"]) for call in shown["calls"]]),
                         (2, 4, 2, 2, [(1, ["extra"]), (1, ["core"])]))
        self.owed(config)
        self.assertEqual(advice.step(read_state(config)).tool, "seal_contract")
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")


class MigrationCountsTests(DesigningJob):
    """main's counts of a migration (total, given, migrated, excluded, unverified, unassigned) over calls that
    name their leaves: four original tests of leaf core to migrate, one that belongs to no selected leaf, and
    leaf extra without a valid test."""

    def repository(self, test=design.JOB_TEST):
        entries = [migrating(self, "test_cache", "test_private", "test_open", "test_server", file="tests/test_old.py",
                             name="old tests"),
                   {**migrating(self, "test_stray", capabilities=(), file="tests/test_loose.py", name="loose tests"),
                    "left_out": "split", "names": []}]
        entries[1]["tests"] = [{"id": "tests/test_loose.py::test_stray", "coupled": True, "disposition": "migrate"}]
        super().repository(test)
        self.manifest["original_checks"] = entries

    def test_the_counts_of_three_calls_that_name_leaves(self):
        phase = self.base / "phase"
        phase.write_text("a")
        config, directory = self.job(MIGRATING, phase)
        for number, params in enumerate(({"leaves": ["extra"]}, {"leaves": ["core"]}, None), 1):
            if number == 3:
                phase.write_text("b")  # the designers now stand for every test they are given
            self.assertEqual(invoke(config, "design_leaf_tests", params)["outcome"], "done", number)
        record = self.designed(directory)
        # The tests that belong to no selected leaf are said once, by the job's first call.
        self.assertEqual(sum("belong to no selected leaf" in text for text in self.events()), 1)
        # At the top: every test to migrate; how many were given, by every call (the two still open were given
        # again); how they stand now; and the one that is given to nobody.
        self.assertEqual(record["migration"], {"total": 4, "given": 6, "migrated": 3, "excluded": 1, "unverified": 0,
                                               "unassigned": 1})
        self.assertNotIn("not_migrated", record)  # kept only for the tests that still are unverified
        self.assertEqual([item["state"] for item in record["calls"][1]["not_migrated"]], ["unverifiable"])
        # Three designs, one capture: the baseline with all their tests, then the seal.
        self.assertEqual(len(execution._pending_designs(directory)), 3)
        self.owed(config)
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")


class StopInTheFreezeTests(unittest.TestCase):
    """main: a capture before the seal moves a job under auto to this machine when its node cannot be used
    (check_executor.in_freeze). The branch: a worker's stop is raised wherever its main thread is (WORKER_STOPS)."""

    def test_a_workers_stop_under_a_capture_before_the_seal_is_no_node_that_cannot_be_used(self):
        moved = []
        for stop in (execution.JobHeld("held"), execution.ResourceTrackingFailed("lost"), execution.JobCancelled("stop")):
            def capture(error=stop):
                raise error
            with patch.object(check_executor, "fall_back", side_effect=AssertionError("asked to move")), \
                    self.assertRaises(type(stop)):
                check_executor.in_freeze({"job_dir": "/nonexistent"}, capture, lambda *told: moved.append(told))
        self.assertEqual(moved, [])


if __name__ == "__main__":
    unittest.main()
