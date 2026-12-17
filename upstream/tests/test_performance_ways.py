# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How each claim of a job that measures what the project declares is measured (its way: a designer's
benchmark, a command claim it names, or not at all with the reason), as the contract and a comparison's
record keep it, and which gap of performance a delivery has for it: none where a record passed, the gap of
what is slower where criteria failed, and the gap of what was not measured only where no criterion decided
anything and a claim was owed a measurement. Contracts and records built by hand; nothing runs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import test_advice as policy
from test_performance_declared import CHECK, Tree, case, claim, on, settings, timed_file
from nanolize import performance, performance_commands, performance_evidence as evidence
from nanolize.job_tools import acceptance, deliver

GAP, UNMEASURED = evidence.GAP, evidence.UNMEASURED


def command_row(identifier, status="measured", criteria=(True,), reason=None, gpus=0):
    """A command claim as a contract lists it after its freeze (performance_commands.frozen): ``criteria``
    says of each number whether its repeats on the original were steady."""
    numbers = [{"name": "tokens_per_second" if index == 0 else "figure_%d" % index, "regex": "([0-9.]+) t/s",
                "direction": "higher", "tolerance_percent": 5, "max_spread_percent": 2.5,
                "criterion": status == "measured" and steady,
                **({} if status == "measured" and steady else {"reason": reason or "not_stable"})}
               for index, steady in enumerate(criteria)]
    return {"id": identifier, "measures": "Tokens per second of the small model.", "gpus": gpus, "repeats": 3, "scripts": [],
            "check": {**CHECK, "name": "command-" + identifier}, "status": status,
            **({"reason": reason} if status != "measured" else {}), "numbers": numbers}


def designed(claim_row, way="designed", **more):
    """An owner's claim as the freeze step hands it to the contract: with its way, and the reason where it has one."""
    return {**claim_row, "way": way, **more}


class Job:
    """A job directory with the contract of ``claims`` (each as the freeze step hands it over), ``files`` and
    ``commands``; ``config`` is the job's configuration."""
    def __init__(self, test, claims, files=(), commands=()):
        temporary = tempfile.TemporaryDirectory()
        test.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        tree = Tree(test, *(item["path"] for item in files))
        owner = [{key: value for key, value in item.items() if key not in ("reason", "way")} for item in claims]
        self.config = {**on(*owner), "job_dir": str(self.directory)}
        self.contract = performance.build_contract(tree.root, settings(*owner), "0" * 40, None, list(files), {}, 0.0,
                                                   scope="declared", claims=list(claims), commands=list(commands))
        performance.write_contract(self.directory, self.contract)

    def record(self, status, outcomes=None, ran=None):
        """A comparison's record: ``outcomes`` by benchmark id for the criteria (passed unless named), ``ran``
        the paths of the files and the ids of the commands the comparison ran (all of them unless given)."""
        outcomes, contract, benchmarks, files, shown = outcomes or {}, self.contract, [], {}, {}
        for item in contract["files"]:
            if ran is None or item["path"] in ran:
                files[item["path"]] = {"ran": True}
            for entry in item["cases"]:
                benchmarks.append({"id": entry["id"], "kind": "time", "capability": item["capability"], "file": item["path"],
                                   "criterion": entry["criterion"], "claim": entry.get("claim"),
                                   "status": outcomes.get(entry["id"], "passed") if entry["criterion"] else "measured"})
        for row in contract.get("commands", []):
            if ran is None or row["id"] in ran:
                shown[performance_commands.path(row["id"])] = {"ran": True}
            for number in row["numbers"]:
                benchmarks.append({"id": number["id"], "kind": "command", "command": row["id"], "capability": None,
                                   "name": number["name"], "direction": number["direction"], "criterion": number["criterion"],
                                   "status": outcomes.get(number["id"], "passed") if number["criterion"] else "measured"})
        commands = performance_commands.results(contract, benchmarks, shown)
        return {"schema_version": 1, "operation": "performance_comparison", "status": status, "benchmarks": benchmarks,
                "claims": performance.claim_results(contract, benchmarks, files, commands),
                **({"commands": commands} if commands else {}), "summary": {}}


def bench(path, *cases):
    return timed_file(path, "core", list(cases))


class ContractRowTests(unittest.TestCase):
    def test_a_row_keeps_the_way_the_job_gave_the_claim(self):
        rows = performance.claims_ended(
            [designed(claim(1)), designed(claim(2), "none", reason="no_build_shell"), claim(3)],
            [case("bench_a", "claim-1")])
        self.assertEqual([(row["id"], row.get("way"), row["status"], row.get("reason")) for row in rows],
                         [("claim-1", "designed", "measured", None), ("claim-2", "none", "not_measured", "no_build_shell"),
                          ("claim-3", None, "not_measured", "no_accepted_file")])  # a claim that says no way has none, as before
        self.assertEqual(performance.claims_ended([{**claim(1), "way": "somehow"}], [])[0].get("way"), None)

    def test_a_claim_that_names_a_command_follows_that_commands_row(self):
        commands = [dict(command_row("speed", criteria=(True, False, True)), numbers=[
            {**number, "id": "perf-%d" % (index + 3)} for index, number in enumerate(command_row(
                "speed", criteria=(True, False, True))["numbers"])]),
            command_row("unsteady", criteria=(False,)), command_row("broken", "not_measured", reason="fails_on_original")]
        claims = [claim(1, command="speed"), claim(2, command="unsteady"), claim(3, command="broken"),
                  claim(4, command="nowhere")]
        rows = performance.claims_ended(claims, [case("bench_a", "claim-1")], commands)
        self.assertEqual([(row["way"], row["command"], row["status"], row.get("reason"), row.get("criteria"),
                           row.get("benchmarks")) for row in rows], [
            # The command's numbers are its benchmarks, and the steady ones its criteria. A file's case that names
            # the claim is none of it: no designer was asked.
            ("command", "speed", "measured", None, 2, ["perf-3", "perf-4", "perf-5"]),
            ("command", "unsteady", "measured", "command_without_criterion", 0, []),
            ("command", "broken", "not_measured", "command_not_measured", None, None),
            ("command", "nowhere", "not_measured", "command_not_measured", None, None)])
        # Without the commands' rows such a claim cannot be said to be measured.
        self.assertEqual(performance.claims_ended(claims[:1], [])[0]["status"], "not_measured")

    def test_a_contract_with_such_a_claim_is_one_a_job_writes_and_reads(self):
        job = Job(self, [claim(1, command="speed"), designed(claim(2))], [bench("bench_a.py", case("bench_a", "claim-2"))],
                  [command_row("speed", criteria=(True, True))])
        contract = performance.contract(job.directory)
        rows = {row["id"]: row for row in contract["claims"]}
        self.assertEqual((rows["claim-1"]["benchmarks"], rows["claim-1"]["criteria"], rows["claim-2"]["benchmarks"]),
                         (["perf-2", "perf-3"], 2, ["perf-1"]))
        self.assertEqual((contract["summary"]["claims"], contract["summary"]["claims_measured"]), (2, 2))
        # What is no contract: a claim of a command that names a file's case, a designed claim that names a
        # command's number, a way that is none.
        for change in ({"benchmarks": ["perf-1"]}, {"way": "somehow"}):
            broken = {**contract, "claims": [{**rows["claim-1"], **change}, rows["claim-2"]]}
            with self.assertRaisesRegex(ValueError, "a claim of the contract"):
                performance._checked(broken)
        with self.assertRaisesRegex(ValueError, "a claim of the contract"):
            performance._checked({**contract, "claims": [rows["claim-1"], {**rows["claim-2"], "benchmarks": ["perf-2"]}]})

    def test_a_claim_of_a_command_stays_in_an_edition_that_leaves_its_capability_out(self):
        job = Job(self, [claim(1, "extra", command="speed"), designed(claim(2, "extra")), designed(claim(3))],
                  [timed_file("bench_x.py", "extra", [case("bench_x", "claim-2")]), bench("bench_a.py", case("bench_a", "claim-3"))],
                  [command_row("speed")])
        edition = performance.for_edition(job.contract, ["core"])
        self.assertEqual([(row["id"], row["status"], row.get("reason")) for row in edition["claims"]],
                         [("claim-1", "measured", None), ("claim-2", "not_measured", "capability_not_selected"),
                          ("claim-3", "measured", None)])
        self.assertEqual(edition["not_in_edition"]["claims"], ["claim-2"])

    def test_a_claim_whose_capability_the_job_left_out_keeps_its_way_and_is_owed(self):
        # The job itself left the capability out after the design (it could not be verified here): the claim's row
        # reads capability_not_selected, and its way stays what the submission said, a designed benchmark. That is
        # no answer of the plan before the job was submitted, so the claim is owed: the gap of what was not measured.
        job = Job(self, [designed(claim(1, "extra"))], [timed_file("bench_x.py", "extra", [case("bench_x", "claim-1")])])
        edition = performance.for_edition(job.contract, ["core"])
        self.assertEqual([(row["id"], row["status"], row["way"], row["reason"]) for row in edition["claims"]],
                         [("claim-1", "not_measured", "designed", "capability_not_selected")])
        performance.write_contract(job.directory, edition)
        self.assertEqual([evidence.gap(job.config, record) for record in (None, {"status": "no_criteria"})], [UNMEASURED, UNMEASURED])
        self.assertEqual(evidence.unsettled(job.config, None), {"unmeasured": ["claim-1"], "undecided": []})
        # The same reason from the plan before the job was submitted (the user left the capability out) owes nothing.
        said = Job(self, [designed(claim(1, "extra"), "none", reason="capability_not_selected")])
        self.assertEqual([evidence.gap(said.config, record) for record in (None, {"status": "no_criteria"})], [None, None])

    def test_a_contract_whose_rows_of_commands_are_no_list_is_refused_as_any_changed_file(self):
        job = Job(self, [designed(claim(1))], [bench("bench_a.py", case("bench_a", "claim-1"))])
        for odd in (None, 5, "text", {"id": "x"}):
            with self.assertRaises(ValueError, msg=repr(odd)):
                performance._checked({**job.contract, "commands": odd})
            (job.directory / performance.CONTRACT).write_text(__import__("json").dumps({**job.contract, "commands": odd}))
            with self.assertRaises(ValueError, msg=repr(odd)):
                performance.contract(job.directory)
            # What reads the contract for an author's prompt and for the gap takes it as a file that cannot be read.
            self.assertIsNone(performance.told(job.config))
            self.assertEqual(evidence.gap(job.config, None), UNMEASURED)

    def test_what_a_submission_said_of_the_claims_is_kept_with_the_job_and_read_back(self):
        rows = [{"id": "claim-1", "capability": "core", "way": "designed", "language": "python", "said": "x"},
                {"id": "claim-2", "capability": "extra", "way": "none", "reason": "capability_not_selected",
                 "reason_class": "not_applicable", "said": "y"}]
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(performance.submitted_ways(directory))  # a job that kept none
            performance.write_ways(directory, rows)
            self.assertEqual(performance.submitted_ways(directory), {"claim-1": rows[0], "claim-2": rows[1]})
            for odd in ("{", '{"claims": 5}', '{"claims": [{"id": "claim-1", "way": "somehow"}]}', '{"claims": [5]}'):
                (Path(directory) / performance.WAYS_FILE).write_text(odd)
                self.assertIsNone(performance.submitted_ways(directory), odd)

    def test_a_design_call_gives_a_claim_the_way_that_was_said_of_it_before(self):
        from nanolize import execution
        designed_before, none_before = {"way": "designed"}, {"way": "none", "reason": "capability_not_selected"}
        # (what was said before, whether the plan as it stands gives the claim no benchmark) -> the row's way
        self.assertEqual([execution._way(said, unmeasured) for said, unmeasured in (
            (designed_before, False), (designed_before, True),   # said designed: designed, also once its capability is gone
            (none_before, True), (none_before, False),           # said none: none while it gets none
            (None, True), (None, False))],                       # a job that kept no answer goes by its plan
            ["designed", "designed", "none", "designed", "none", "designed"])
        # Where no submission's answer is kept, the rows of the contract an earlier design call wrote are it.
        job = Job(self, [designed(claim(1), reason="design_not_run"), designed(claim(2, "extra"), "none", reason="exempted"),
                         claim(3, command="speed")], commands=[command_row("speed")])
        self.assertEqual({name: row["way"] for name, row in execution._contract_ways(job.directory).items()},
                         {"claim-1": "designed", "claim-2": "none", "claim-3": "command"})
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(execution._contract_ways(empty), {})


class RecordRowTests(unittest.TestCase):
    def setUp(self):
        self.job = Job(self, [claim(1, command="speed"), designed(claim(2)), designed(claim(3), "none", reason="kept_as_original")],
                       [bench("bench_a.py", case("bench_a", "claim-2"))], [command_row("speed", gpus=2)])

    def rows(self, record):
        return {row["id"]: {key: row.get(key) for key in ("way", "command", "compared", "outcome", "uncompared", "gpus")}
                for row in record["claims"]}

    def test_a_claim_of_a_command_is_compared_where_the_command_ran_and_ends_as_its_numbers(self):
        passed = self.rows(self.job.record("passed"))
        self.assertEqual(passed["claim-1"], {"way": "command", "command": "speed", "compared": True, "outcome": "passed",
                                             "uncompared": None, "gpus": 2})  # the GPUs the command declares
        self.assertEqual(passed["claim-2"], {"way": "designed", "command": None, "compared": True, "outcome": "passed",
                                             "uncompared": None, "gpus": 0})
        self.assertEqual(passed["claim-3"]["way"], "none")
        slower = self.rows(self.job.record("failed", {"perf-2": "slower"}))
        self.assertEqual((slower["claim-1"]["outcome"], slower["claim-2"]["outcome"]), ("slower", "passed"))
        # The command's batch did not run: the claim was not compared, and says nothing of an outcome or a GPU.
        left = self.rows(self.job.record("inconclusive", ran={"bench_a.py"}))
        self.assertEqual(left["claim-1"], {"way": "command", "command": "speed", "compared": False, "outcome": None,
                                           "uncompared": None, "gpus": 0})
        # From the contract alone (no comparison): nothing was compared.
        alone = {row["id"]: row for row in performance.claim_results(self.job.contract, [])}
        self.assertEqual((alone["claim-1"]["compared"], alone["claim-1"]["gpus"], alone["claim-2"]["compared"]), (False, 0, False))

    def test_every_view_of_a_claim_says_its_way_and_its_command(self):
        record = self.job.record("passed")
        states = {row["id"]: row for row in evidence.claim_outcomes(record["claims"])}
        self.assertEqual([(states[name].get("way"), states[name].get("command")) for name in ("claim-1", "claim-2", "claim-3")],
                         [("command", "speed"), ("designed", None), ("none", None)])
        shown = evidence.public(self.job.config, {"selection": {"kept": ["core"]}}, record, self.job.contract, {})
        self.assertEqual([(row["way"], row.get("command"), row.get("reason")) for row in shown["claims"]],
                         [("command", "speed", None), ("designed", None, None), ("none", None, "kept_as_original")])
        self.assertEqual(evidence.public_view(shown)["claims"], shown["claims"])
        # What has not the form of a way or of an id is not shown.
        odd = evidence.claim_outcomes([{**record["claims"][0], "way": "somehow", "command": "Not An Id"}])[0]
        self.assertEqual(("way" in odd, "command" in odd), (False, False))


class GapTests(unittest.TestCase):
    """The rule, case by case (performance_evidence.gap)."""

    def gap(self, job, record):
        return evidence.gap(job.config, record)

    def test_a_record_that_passed_leaves_no_gap_whatever_else_the_claims_say(self):
        # One claim's criterion passes; beside it a claim the design left, and one whose benchmark is no criterion.
        job = Job(self, [designed(claim(1)), designed(claim(2), reason="designer_declined"), designed(claim(3))],
                  [bench("bench_a.py", case("bench_a", "claim-1")),
                   bench("bench_c.py", case("bench_c", "claim-3", False, reason="slowdown_not_detected"))])
        record = job.record("passed")
        self.assertIsNone(self.gap(job, record))
        self.assertEqual(evidence.unsettled(job.config, record), {"unmeasured": ["claim-2", "claim-3"], "undecided": []})
        self.assertFalse(evidence.missed(job.config, record))

    def test_criteria_that_failed_are_the_gap_of_what_is_slower(self):
        job = Job(self, [designed(claim(1)), designed(claim(2), "none", reason="capability_not_selected")],
                  [bench("bench_a.py", case("bench_a", "claim-1"))])
        self.assertEqual(self.gap(job, job.record("failed", {"perf-1": "slower"})), GAP)

    def test_no_criterion_and_nothing_owed_is_no_gap(self):
        # Every claim not applicable.
        applicable = Job(self, [designed(claim(1), "none", reason="capability_not_selected"),
                                designed(claim(2), "none", reason="kept_as_original")])
        # ... and claims the job has no way to measure, as its plan showed before it was submitted (way "none").
        cannot = Job(self, [designed(claim(1), "none", reason="no_build_shell"),
                            designed(claim(2), "none", reason="language_without_designed_benchmark"),
                            designed(claim(3), "none", reason="no_exclusive_source"),
                            designed(claim(4), "none", reason="no_own_compile_unit"),
                            designed(claim(5), "none", reason="capability_not_selected")])
        for job in (applicable, cannot):
            for record in (job.record("no_criteria"), None, performance.not_evaluated("behavior_acceptance_pending")):
                self.assertIsNone(self.gap(job, record))
                self.assertEqual(evidence.unsettled(job.config, record), {"unmeasured": [], "undecided": []})

    def test_no_criterion_and_a_claim_that_should_have_been_measured_is_the_gap_of_what_was_not_measured(self):
        for reason, way in (("designer_declined", "designed"), ("too_slow", "designed"), ("design_not_run", "designed"),
                            ("capability_groups_others", "none"), ("exempted", "none"), ("internal_capability", "none"),
                            ("no_gpu_available", "none"),
                            # A reason of the class "cannot measure" that the plan did not show: a trial found it
                            # from the tree after the job was submitted (a crate shared with another leaf, a package
                            # file that gives no shell, a leaf the trial finds without a Python file).
                            ("no_own_compile_unit", "designed"), ("no_build_shell", "designed"),
                            ("no_exclusive_python_source", "designed"),
                            # And a claim the job set out to measure whose capability left the edition after the
                            # contract was written: what the plan said of it before the Submit was that it is measured.
                            ("capability_not_selected", "designed"), ("kept_as_original", "designed")):
            with self.subTest(reason=reason):
                job = Job(self, [designed(claim(1), way, reason=reason), designed(claim(2), "none", reason="kept_as_original")])
                self.assertEqual(self.gap(job, job.record("no_criteria")), UNMEASURED)
                self.assertEqual(evidence.unsettled(job.config, None), {"unmeasured": ["claim-1"], "undecided": []})
        # A row of a contract that was frozen before claims said their way: held as it always was.
        old = Job(self, [{**claim(1), "reason": "no_exclusive_python_source"}])
        self.assertEqual((old.contract["claims"][0].get("way"), self.gap(old, old.record("no_criteria"))), (None, UNMEASURED))
        # A benchmark that was measured and is no criterion decides nothing either.
        idle = Job(self, [designed(claim(1))], [bench("bench_a.py", case("bench_a", "claim-1", False, reason="too_noisy"))])
        self.assertEqual(self.gap(idle, idle.record("no_criteria")), UNMEASURED)

    def test_a_comparison_that_decided_nothing_or_was_never_made_leaves_what_has_a_criterion_undecided(self):
        job = Job(self, [designed(claim(1)), designed(claim(2), "none", reason="kept_as_original")],
                  [bench("bench_a.py", case("bench_a", "claim-1"))])
        for record in (job.record("inconclusive", {"perf-1": "inconclusive"}), job.record("inconclusive", ran=()), None,
                       performance.not_evaluated("behavior_acceptance_pending")):
            self.assertEqual(self.gap(job, record), UNMEASURED)
            self.assertEqual(evidence.unsettled(job.config, record), {"unmeasured": [], "undecided": ["claim-1"]})

    def test_a_job_without_a_list_of_claims_is_held_as_it_always_was(self):
        leaves = {"performance": {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}}
        for record, expected in (({"status": "passed"}, None), ({"status": "failed"}, GAP), ({"status": "no_criteria"}, UNMEASURED),
                                 ({"status": "inconclusive"}, UNMEASURED), (None, UNMEASURED),
                                 (performance.not_evaluated("no_contract"), UNMEASURED)):
            self.assertEqual(evidence.gap(leaves, record), expected, record)
            self.assertIsNone(evidence.unsettled(leaves, record))
        # A job of claims whose contract is not there, or is no contract: nothing says that nothing was owed.
        with tempfile.TemporaryDirectory() as directory:
            config = {**on(claim(1)), "job_dir": directory}
            self.assertEqual((evidence.unsettled(config, None), evidence.gap(config, None)), (None, UNMEASURED))
            (Path(directory) / performance.CONTRACT).write_text("{}")
            self.assertEqual((evidence.unsettled(config, None), evidence.gap(config, None)), (None, UNMEASURED))
        self.assertEqual(evidence.gap(on(claim(1)), {"status": "no_criteria"}), UNMEASURED)  # no job directory at all
        # No performance acceptance, and a project that declares nothing: no gap, as before.
        self.assertEqual((evidence.gap({}, None), evidence.gap(on(), None)), (None, None))

    def test_a_record_of_the_commands_alone_on_code_with_gaps_establishes_nothing(self):
        job = Job(self, [claim(1, command="speed")], commands=[command_row("speed")])
        record = {**job.record("passed"), "behavior": evidence.UNVERIFIED}
        self.assertEqual((evidence.status(record), self.gap(job, record)), ("inconclusive", UNMEASURED))

    def test_a_claim_of_a_command_is_judged_once_and_a_command_alone_by_itself(self):
        named = Job(self, [claim(1, command="speed")], commands=[command_row("speed", "not_measured", reason="fails_on_original")])
        self.assertEqual((self.gap(named, named.record("no_criteria")), evidence.unsettled(named.config, None)),
                         (UNMEASURED, {"unmeasured": ["claim-1"], "undecided": []}))  # not the command a second time
        alone = Job(self, [designed(claim(1), "none", reason="kept_as_original")],
                    commands=[command_row("speed", criteria=(False,))])
        self.assertEqual((self.gap(alone, alone.record("no_criteria")), evidence.unsettled(alone.config, None)),
                         (UNMEASURED, {"unmeasured": ["speed"], "undecided": []}))
        waiting = Job(self, [designed(claim(1), "none", reason="kept_as_original")], commands=[command_row("speed")])
        self.assertEqual(evidence.unsettled(waiting.config, None), {"unmeasured": [], "undecided": ["speed"]})
        self.assertIsNone(self.gap(waiting, waiting.record("passed")))


class RealRunTests(unittest.TestCase):
    """The four claims of the real run on a C++ project: one on a rewritten C++ leaf, one on the back end the
    job keeps as the original's, two on capabilities outside the selection."""
    OTHERS = [designed(claim(2, "cpu-kernels"), "none", reason="kept_as_original"),
              designed(claim(3, "bench-tool"), "none", reason="capability_not_selected"),
              designed(claim(4, "web-ui"), "none", reason="capability_not_selected")]

    def delivered(self, job, record):
        """(the gaps of performance, the delivery's status) for a candidate whose behavior is accepted and that
        has the comparison ``record``."""
        behavior = {**policy.report(), "obligation_ledger": {"summary": {"complete": True}}}
        report = acceptance.evaluate_acceptance(
            job.config, policy.PLAN, "delivery", binding={"candidate": "candidate-1"}, verification=behavior,
            checks=None, installation={"status": "passed"}, coverage={"outcome": "ready", "issues": []},
            baseline={"verification_status": "ready"}, selected="candidate-1", unstable=[], performance=record)
        config = {**job.config, "installation_checks": [{"name": "smoke"}], "publish_remote": None}
        others = [name for name in report["gaps"] if name not in evidence.GAPS]
        self.assertEqual(others, [], report["details"])
        mine = [name for name in report["gaps"] if name in evidence.GAPS]
        # Where the owner authorized a remote, either gap of performance holds the publication back, by its own word.
        self.assertEqual(acceptance.delivery({**config, "publish_remote": "origin"}, report)["publication"],
                         "blocked_performance" if mine else "push")
        return mine, acceptance.delivery(config, report)["outcome"]

    def test_with_the_first_claim_naming_the_projects_command_the_delivery_succeeds(self):
        job = Job(self, [claim(1, "decode", command="llama-bench"), *self.OTHERS], commands=[command_row("llama-bench")])
        self.assertEqual(self.delivered(job, job.record("passed")), ([], "succeeded"))
        # Its number slower, and the repairs spent: the gap that says so, as always.
        self.assertEqual(self.delivered(job, job.record("failed", {"perf-1": "slower"})), ([GAP], "completed_with_gaps"))

    def test_as_the_run_listed_them_nothing_was_owed_and_the_delivery_succeeds(self):
        # The claim on the C++ leaf without a build shell: the plan showed before Submit that it cannot be measured.
        job = Job(self, [designed(claim(1, "decode"), "none", reason="no_build_shell"), *self.OTHERS])
        self.assertEqual(self.delivered(job, job.record("no_criteria")), ([], "succeeded"))
        self.assertEqual(self.delivered(job, None), ([], "succeeded"))
        # On main the same four claims were the gap of a contract without a criterion. And where the claim was
        # to be designed and the design left it, the delivery says that it was not measured.
        owed = Job(self, [designed(claim(1, "decode"), reason="designer_declined"), *self.OTHERS])
        self.assertEqual(self.delivered(owed, owed.record("no_criteria")), ([UNMEASURED], "completed_with_gaps"))

    def test_the_seal_caps_nothing_where_nothing_was_owed(self):
        free = Job(self, [designed(claim(1, "decode"), "none", reason="no_build_shell"), *self.OTHERS])
        owed = Job(self, [designed(claim(1, "decode"), reason="designer_declined"), *self.OTHERS])
        caps = lambda job: [(cap["gap"], cap["reason"]) for cap in acceptance.seal_caps(  # noqa: E731
            {**job.config, "installation_checks": [{"name": "smoke"}]}, {**policy.PLAN, "checks": {}},
            coverage={"outcome": "ready", "issues": []},
            baseline={"verification_status": "ready"}, problems=[], original=None) if cap["gap"] in evidence.GAPS]
        self.assertEqual((caps(free), caps(owed)), ([], [(UNMEASURED, "no_criteria")]))


class GapDetailTests(unittest.TestCase):
    def test_the_detail_names_what_was_owed_and_the_words_say_it(self):
        job = Job(self, [designed(claim(1), reason="too_slow"), designed(claim(2)), designed(claim(3), "none", reason="kept_as_original")],
                  [bench("bench_b.py", case("bench_b", "claim-2"))])
        detail = evidence.gap_detail(job.config, job.record("inconclusive", {"perf-1": "inconclusive"}))
        self.assertEqual((detail["status"], detail["unmeasured"], detail["undecided"], detail["owed_total"]),
                         ("inconclusive", ["claim-1"], ["claim-2"], 2))
        # The words keep the reason they always had, which is the record's (why nothing was measured), and name
        # after it the claims that were owed a measurement; where a comparison ran, also which of them it left undecided.
        self.assertEqual(evidence.gap_words(detail), "performance not established: the measurement was inconclusive; owed a "
                         "measurement against the delivered code: claim-1, claim-2 (the comparison did not decide claim-2)")
        only = evidence.gap_detail(job.config, None)
        self.assertEqual((only["unmeasured"], only["undecided"], only["owed_total"]), (["claim-1"], ["claim-2"], 2))
        bound = "performance not measured: no comparison with the original is bound to the delivered candidate"
        self.assertEqual(evidence.gap_words({**only, "undecided": [], "owed_total": 1}),
                         bound + "; owed a measurement against the delivered code: claim-1")
        self.assertEqual(evidence.gap_words({**only, "unmeasured": [], "owed_total": 1}),
                         bound + "; owed a measurement against the delivered code: claim-2")
        self.assertEqual(evidence.gap_words({**only, "owed_total": 5}),
                         bound + "; owed a measurement against the delivered code: claim-1, claim-2 and 3 more")
        # A design that did not end is said as that, with no word of a criterion: the contract was never designed.
        stopped = evidence.gap_words({**evidence.gap_detail(job.config, performance.not_evaluated("design_not_run")),
                                      "unmeasured": ["claim-1"], "undecided": [], "owed_total": 1})
        self.assertEqual(stopped, "performance not measured: the design of the job's benchmarks did not run to its end; owed a "
                                  "measurement against the delivered code: claim-1")
        self.assertNotIn("criterion", stopped)
        # A job without a list says what it always said.
        leaves = {"performance": {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}}
        bare = evidence.gap_detail(leaves, {"status": "no_criteria"})
        self.assertEqual(("unmeasured" in bare, evidence.gap_words(bare)),
                         (False, "performance not measured: no designed benchmark could be made a criterion"))

    def test_either_gap_closes_by_the_one_rule_that_reads_the_records_status(self):
        closable = acceptance.closable
        job = Job(self, [designed(claim(1), reason="too_slow"), designed(claim(2))], [bench("bench_b.py", case("bench_b", "claim-2"))])
        # A comparison that left a criterion undecided is made again; one that only waited can still be made.
        undecided = evidence.gap_detail(job.config, job.record("inconclusive", {"perf-1": "inconclusive"}))
        waiting = evidence.gap_detail(job.config, performance.not_evaluated("behavior_acceptance_pending"))
        self.assertEqual([closable({}, UNMEASURED, detail) for detail in (undecided, waiting)], [True, True])
        # A contract without a criterion is what it is once it is sealed, and so is one that cannot be measured against.
        none = evidence.gap_detail(Job(self, [designed(claim(1), reason="too_slow")]).config, {"status": "no_criteria"})
        changed = evidence.gap_detail(job.config, performance.not_evaluated("contract_files_changed"))
        self.assertEqual([closable({}, UNMEASURED, detail, sealed=sealed) for detail in (none, changed) for sealed in (True, False)],
                         [False, True, False, True])
        # Criteria that failed can close while a repair is left, by either name.
        failed = {"status": "failed", "repairs": {"used": 1, "max": 2}}
        self.assertEqual([closable({}, name, failed) for name in evidence.GAPS], [True, True])
        self.assertEqual([closable({}, name, {"status": "failed", "repairs": {"used": 2, "max": 2}}) for name in evidence.GAPS],
                         [False, False])

    def test_a_delivery_says_the_gap_in_its_summary_by_either_name(self):
        owed = Job(self, [designed(claim(1), reason="too_slow")])
        free = Job(self, [designed(claim(1), "none", reason="kept_as_original")])
        judged = {"repairs": {"used": 0, "max": 2}}
        words = "performance not measured: no designed benchmark could be made a criterion; owed a measurement against the " \
                "delivered code: claim-1"
        self.assertEqual(deliver._performance_gap(owed.config, owed.record("no_criteria"), judged), words)
        self.assertFalse(deliver._performance_gap(free.config, free.record("no_criteria"), judged))
        self.assertFalse(deliver._performance_gap(owed.config, owed.record("no_criteria"), None))  # a job that does not judge it
        detail = evidence.gap_detail(owed.config, owed.record("no_criteria"))
        self.assertEqual([deliver._gap_words(name, detail) for name in evidence.GAPS], [words, words])

    def test_every_view_says_the_gpus_of_the_command_that_measured_a_claim(self):
        # A claim of device "cpu" that a command with two GPUs measures, and one of device "gpu" whose command
        # declares none: the record's rows say the command's GPUs, and so does every view of them.
        job = Job(self, [claim(1, command="fast"), claim(2, "core", "gpu", command="plain")],
                  commands=[command_row("fast", gpus=2), command_row("plain", gpus=0)])
        record = job.record("passed")
        self.assertEqual([row["gpus"] for row in record["claims"]], [2, 0])
        self.assertEqual([(row["id"], row["device"], row["gpus"]) for row in evidence.claim_rows(record["claims"])],
                         [("claim-1", "cpu", 2), ("claim-2", "gpu", 0)])
        shown = evidence.public(job.config, {"selection": {"kept": ["core"]}}, record, job.contract, {})
        self.assertEqual([row["gpus"] for row in evidence.public_view(shown)["claims"]], [2, 0])
        # A row that was not compared used none, and an odd count of a row another process wrote is not shown.
        self.assertEqual([row["gpus"] for row in evidence.claim_rows(job.record("inconclusive", ran=[])["claims"])], [0, 0])
        odd = [{**record["claims"][0], "gpus": 65}, {**record["claims"][1], "gpus": True}]
        self.assertEqual([row["gpus"] for row in evidence.claim_rows(odd)], [0, 1])
        # A designed claim of device "gpu" is measured with one, as it was.
        designed_job = Job(self, [designed(claim(1, "core", "gpu"))], [timed_file("bench_g.py", "core", [case("bench_g", "claim-1")])])
        self.assertEqual([row["gpus"] for row in evidence.claim_rows(designed_job.record("passed")["claims"])], [1])

    def test_every_view_says_which_claims_were_owed_no_measurement(self):
        job = Job(self, [designed(claim(1), "none", reason="kept_as_original"),          # said before Submit, not applicable
                         designed(claim(2), "none", reason="no_exclusive_source"),       # said before Submit, cannot measure
                         designed(claim(3), "none", reason="capability_questioned"),     # said before Submit, and owed
                         designed(claim(4), reason="capability_not_selected"),           # the job left its capability out
                         designed(claim(5), reason="designer_declined")])
        rows = evidence.claim_rows(job.contract["claims"])
        self.assertEqual([row.get("excused") for row in rows], [True, True, None, None, None])
        self.assertEqual(evidence.unsettled(job.config, None)["unmeasured"], ["claim-3", "claim-4", "claim-5"])
        self.assertEqual([evidence.excused(row) for row in job.contract["claims"]], [True, True, False, False, False])
        self.assertFalse(evidence.excused(None))
        # A page reads it back from the public rows, and takes nothing a row cannot say of itself.
        shown = evidence.public(job.config, {"selection": {"kept": ["core"]}}, None, job.contract, {})
        self.assertEqual([row.get("excused") for row in evidence.public_view(shown)["claims"]], [True, True, None, None, None])
        self.assertNotIn("excused", evidence.claim_rows([{"id": "claim-1", "status": "not_measured", "reason": "kept_as_original",
                                                          "excused": True}])[0])  # no way said: nothing was said before

    def test_a_candidates_own_comparison_says_on_the_run_page_whether_anything_was_owed(self):
        # The run page shows each attempt's and each candidate's comparison. One that decided nothing is given
        # the gap it leaves, so that a job which owed nothing does not draw every round as a gap and then succeed.
        import json
        from nanolize import run_dashboard
        free = Job(self, [designed(claim(1), "none", reason="kept_as_original")])
        owed = Job(self, [designed(claim(1), reason="too_slow")])
        measured = Job(self, [designed(claim(1))], [bench("bench_a.py", case("bench_a", "claim-1"))])

        def shown(job, record):
            (job.directory / "attempts" / "1").mkdir(parents=True, exist_ok=True)
            (job.directory / "attempts" / "1" / "performance.json").write_text(json.dumps(record))
            run_dashboard._CACHE.clear()
            attempt, = run_dashboard._job_progress(job.directory, job.config)["attempts"]
            return attempt["performance"]
        self.assertEqual(shown(free, free.record("no_criteria")), {"status": "no_criteria", "gap": None})
        self.assertEqual(shown(free, performance.not_evaluated("behavior_acceptance_pending")),
                         {"status": "not_measured", "reason": "behavior_acceptance_pending", "gap": None})
        self.assertEqual(shown(owed, owed.record("no_criteria")), {"status": "no_criteria", "gap": UNMEASURED})
        # A comparison that ran is read by its status: no such key beside it.
        self.assertNotIn("gap", shown(measured, measured.record("passed")))
        self.assertNotIn("gap", shown(measured, measured.record("inconclusive", {"perf-1": "inconclusive"})))
        # The helper itself: nothing for no summary, for a job that does not measure, and a contract that cannot be
        # read is one that owes (the job is held as it always was).
        with_gap = run_dashboard._owed(free.config, free.directory)
        self.assertEqual((with_gap(None), with_gap({"status": "passed"})), (None, {"status": "passed"}))
        from nanolize import pair
        draft = {**free.config, pair.KEY: {"role": "draft", "partner_job_id": "b" * 32, "partner_job_dir": str(free.directory)}}
        self.assertEqual(run_dashboard._owed(draft, free.directory)({"status": "no_criteria"}), {"status": "no_criteria"})
        self.assertEqual(run_dashboard._owed({}, free.directory)({"status": "no_criteria"}), {"status": "no_criteria"})
        (free.directory / performance.CONTRACT).write_text("{")
        self.assertEqual(run_dashboard._owed(free.config, free.directory)({"status": "no_criteria"}),
                         {"status": "no_criteria", "gap": UNMEASURED})

    def test_a_delivered_result_says_which_gap_it_has_and_a_page_reads_it_back(self):
        free = Job(self, [designed(claim(1), "none", reason="kept_as_original")])
        owed = Job(self, [designed(claim(1), reason="too_slow")])
        plan = {"selection": {"kept": ["core"]}}
        shown = [evidence.public(job.config, plan, job.record("no_criteria"), job.contract, {}) for job in (free, owed)]
        self.assertEqual([(item["status"], item["gap"]) for item in shown], [("no_criteria", None), ("no_criteria", UNMEASURED)])
        self.assertEqual([evidence.public_view(item)["gap"] for item in shown], [None, UNMEASURED])
        self.assertNotIn("gap", evidence.public_view({"status": "passed", "gap": "something_else"}))
        self.assertNotIn("gap", evidence.public_view({"status": "passed"}))  # a result from before deliveries said it
        # And the job's progress, in every round: nothing held where nothing was owed, else not established.
        words = [evidence.progress_fields(job.config, record, {})["performance_acceptance"]
                 for job in (free, owed) for record in (None, job.record("no_criteria"))]
        self.assertEqual(words, ["not_applicable", "not_applicable", "not_established", "not_established"])
        self.assertIn("not_applicable", evidence.ACCEPTANCE)
        # The draft job of a pair measures nothing: it has no gap, its result names none, and its progress says
        # what it always said, never that nothing was owed (that is the word of the job that holds the candidate).
        from nanolize import pair
        draft = {**free.config, pair.KEY: {"role": "draft", "partner_job_id": "b" * 32, "partner_job_dir": str(free.directory)}}
        self.assertEqual((pair.role(draft), performance.measures(draft), performance.measures(free.config)), ("draft", False, True))
        self.assertEqual([evidence.progress_fields(draft, record, {})["performance_acceptance"]
                          for record in (None, free.record("no_criteria"))], ["not_established", "not_established"])
        self.assertNotIn("gap", evidence.public(draft, plan, free.record("no_criteria"), free.contract, {}))
        self.assertIsNone(evidence.gap({**owed.config, pair.KEY: draft[pair.KEY]}, owed.record("no_criteria")))
        leaves = {"performance": {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}}
        self.assertEqual(evidence.progress_fields(leaves, None, {})["performance_acceptance"], "not_established")
        self.assertEqual(evidence.progress_fields(free.config, {"status": "passed"}, {})["performance_acceptance"], "passed")


if __name__ == "__main__":
    unittest.main()
