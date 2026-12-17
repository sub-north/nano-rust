# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What differs between a check's environment and its baseline's is named, by names alone.

A comparison holds a check's environment by one digest over the values of its variables, and the issue
``environment_changed`` was one sentence over that digest: nobody could tell which variable had moved. That met
everybody who verified by hand what a job had frozen, also from its bundle: a job's worker does not run in a
shell's environment (PYTHONNOUSERSITE=1, no VIRTUAL_ENV, no PYTHONPATH for its checks), so the comparison was
unverified in every shell, and said nothing of what to make equal. A baseline now keeps a record per variable
beside the fingerprint, and the issue names the checks and the variables. What a check is given is unchanged.
"""
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from nanolize import capability_verification, execution, runtime_guard, verification, verification_bundle
from nanolize.capabilities import plan_capabilities

RECORD = "environment_variables"  # in a baseline and in a bundle: the record per variable
CHECK = "prints-seven"
FIRST = "The execution environment differs from the baseline."
DIFFER = FIRST + " Check environments that differ: " + CHECK + "."
# What a baseline without the record says where its checks' environments differ: how to get the names, and no more.
UNRECORDED = ("The baseline keeps no record per variable (it was captured, or its bundle exported, by a version of "
              "nanolize that kept none), so nothing says which variable differs: capture the baseline again on the "
              "original (and export its bundle again) to have the variables named.")
FIXED = ("PATH", "PYTHONPATH", "PYTHONHOME", "PYTHONNOUSERSITE", "PYTHONSAFEPATH", "VIRTUAL_ENV", "OMP_NUM_THREADS",
         "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES")  # the variables every check is held to


@contextmanager
def started_from(environment):
    """This process as one that was started with ``environment``."""
    with patch.dict(os.environ, environment, clear=True):
        yield


@contextmanager
def earlier_version():
    """A capture as a version before the record made it: the baseline keeps no record per variable."""
    observe = verification.observe_baseline

    def without_the_record(*args, **kwargs):
        observed, after = observe(*args, **kwargs)
        observed.pop(RECORD, None)
        return observed, after

    with patch.object(verification, "observe_baseline", without_the_record):
        yield


class Project(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nanolize-check-environment-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "project"
        self.root.mkdir()
        (self.root / "core.py").write_text("def value():\n    return 7\n")
        # A shell that sets none of the variables every check is held to but PATH (and, for what nanolize itself
        # starts, the search path of its own root, which no check is given).
        self.shell = {**{name: value for name, value in os.environ.items() if name == "PATH" or name not in FIXED},
                      "PYTHONPATH": str(Path(runtime_guard.__file__).resolve().parent.parent)}
        self.more = {**self.shell, "PATH": "/nonexistent/nanolize-tools" + os.pathsep + self.shell["PATH"]}

    def capture(self, **declared):
        manifest = {"schema_version": 1, "name": "Toy", "goal": "Keep the value",
                    "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}],
                    "checks": [{"name": CHECK, "argv": [sys.executable, "-B", "-c", "import core; print(core.value())"],
                                "compare": "output", "capabilities": ["core"], **declared}]}
        return capability_verification.capture_capability_baseline(
            self.root, plan_capabilities(self.root, manifest, 50), allow_execution=True)

    def bundle(self, **declared):
        captured = self.capture(**declared)
        return verification_bundle.export_verification_bundle(self.root, captured["baseline_path"], self.base / "bundle.json")

    def verify(self, captured):
        return self.said(capability_verification.verify_capability_scope(
            self.root, captured["baseline_path"], allow_execution=True))

    def verify_bundle(self, exported, root=None, **stated):
        return self.said(verification_bundle.verify_verification_bundle(
            root or self.root, exported["bundle_path"], exported["bundle_sha256"], allow_execution=True, **stated))

    @staticmethod
    def said(report):
        """(status, the codes of the issues, the detail of environment_changed or "")."""
        issues = [issue for issue in report["issues"] if issue["code"] == "environment_changed"]
        for issue in issues:  # an issue of the form it always had: its code and its detail
            assert set(issue) == {"code", "detail"}, sorted(issue)
        return report["status"], [issue["code"] for issue in report["issues"]], "".join(issue["detail"] for issue in issues)

    def frozen(self, captured):
        """(the baseline's record, the text of its two files)."""
        wrapper = Path(captured["baseline_path"])
        _, original_file, original = capability_verification.load_frozen_baseline(wrapper)
        return original, wrapper.read_text() + Path(original_file).read_text()


class WhatACheckIsGivenTests(Project):
    def test_a_check_inherits_the_user_site_variable_as_the_starting_process_has_it(self):
        # What a check is given is what it always was: the variable of the process that starts it, or none where
        # its env_allowlist does not name it; its own env decides. No value is put in its place, so every
        # baseline, a job's and one captured by hand, compares as it did.
        def given(start, **declared):
            check = {"name": "c", "argv": [sys.executable, "-c", "pass"], **declared}
            with started_from({**self.shell, **({} if start is None else {"PYTHONNOUSERSITE": start})}):
                return runtime_guard.check_environment(check).get("PYTHONNOUSERSITE")
        for start in (None, "", "0", "1"):
            with self.subTest(start=start):
                self.assertEqual(given(start), start)
                self.assertEqual(given(start, env_allowlist=["PATH", "PYTHONNOUSERSITE"]), start)
                self.assertIsNone(given(start, env_allowlist=["PATH"]))
                self.assertEqual(given(start, env={"PYTHONNOUSERSITE": ""}), "")
                self.assertEqual(given(start, env_allowlist=["PATH"], env={"PYTHONNOUSERSITE": "1"}), "1")


class WhatDiffersIsNamedTests(Project):
    def test_what_a_jobs_worker_froze_names_the_variables_a_shell_with_an_activated_virtual_environment_must_change(self):
        # The worker's environment as a job's worker really has it (execution._worker_environment), taken from a
        # shell; then that shell with a virtual environment activated: VIRTUAL_ENV set, its bin first on PATH.
        # The shell holds, beside nanolize's own search path, only what a worker keeps of its starting process
        # (execution.SYSTEM_ENV): whatever else the machine that runs this test exports (a runner's own settings of
        # the interpreter) is in neither, so the two differ in the variables below and in nothing of the machine.
        shell = {name: value for name, value in self.shell.items() if name in execution.SYSTEM_ENV or name == "PYTHONPATH"}
        with started_from(shell):
            worker = execution._worker_environment(scheduler=False)
        self.assertEqual((worker["PYTHONNOUSERSITE"], worker["PATH"], [name for name in ("VIRTUAL_ENV", "PYTHONHOME",
                          "PYTHONSAFEPATH") if name in worker]), ("1", shell["PATH"], []))
        environment = "/nonexistent/nanolize-environment"
        activated = {**shell, "VIRTUAL_ENV": environment, "PATH": environment + "/bin" + os.pathsep + shell["PATH"]}
        with runtime_guard.inheriting_environment(worker):  # checks started as a worker's are (job_debug._as_worker)
            exported = self.bundle()
        with started_from(activated):
            status, codes, detail = self.verify_bundle(exported)
        self.assertEqual((status, codes), ("unverified", ["environment_changed"]))
        # (An interpreter with a user site may show another part of the record as well; the variables are these.)
        self.assertTrue(detail.startswith(DIFFER + " Variables that differ among them: PATH, PYTHONNOUSERSITE, VIRTUAL_ENV."),
                        detail)
        self.assertNotIn(environment, detail)
        # The one line the README gives makes the shell's variables the worker's, and the bundle verifies.
        as_the_worker = {name: value for name, value in activated.items() if name != "VIRTUAL_ENV"}
        with started_from({**as_the_worker, "PATH": shell["PATH"], "PYTHONNOUSERSITE": "1"}):
            self.assertEqual(self.verify_bundle(exported), ("checks_passed", [], ""))

    def test_the_variables_that_differ_are_named_and_no_value_is_in_the_message_or_in_the_record(self):
        values = ("nanolize-device-one", "nanolize-device-two", "/nonexistent/nanolize-tools-one", "/nonexistent/nanolize-tools-two")
        then = {**self.shell, "CUDA_VISIBLE_DEVICES": values[0], "PATH": values[2] + os.pathsep + self.shell["PATH"]}
        now = {**self.shell, "CUDA_VISIBLE_DEVICES": values[1], "PATH": values[3] + os.pathsep + self.shell["PATH"]}
        with started_from(then):
            captured = self.capture()
        with started_from(now):
            status, codes, detail = self.verify(captured)
        self.assertEqual((status, codes), ("unverified", ["environment_changed"]))
        self.assertEqual(detail, DIFFER + " Variables that differ among them: CUDA_VISIBLE_DEVICES, PATH.")
        original, text = self.frozen(captured)
        for value in values:
            self.assertNotIn(value, text)
        # The record: beside the environment that is compared, which keeps the form it had; one entry for the
        # one distinct environment, with a digest for each variable every check is held to that has a value.
        fingerprint = original["environment"]["check_environments"][CHECK]
        self.assertEqual(set(fingerprint), {"inheritance", "names", "sha256"})
        self.assertEqual(fingerprint["names"], sorted(FIXED))
        self.assertEqual(set(original[RECORD]), {fingerprint["sha256"]})
        variables = original[RECORD][fingerprint["sha256"]]
        self.assertEqual(set(variables), {"PATH", "CUDA_VISIBLE_DEVICES"})  # without a value: no entry
        self.assertTrue(all(re.fullmatch("[0-9a-f]{64}", digest) for digest in variables.values()), variables)
        self.assertEqual(len(set(variables.values())), len(variables))

    def test_a_bundle_names_the_variable_too(self):
        with started_from(self.shell):
            exported = self.bundle()
            self.assertEqual(self.verify_bundle(exported), ("checks_passed", [], ""))
        with started_from(self.more):
            status, codes, detail = self.verify_bundle(exported)
        self.assertEqual((status, codes, detail), ("unverified", ["environment_changed"],
                                                   DIFFER + " Variables that differ among them: PATH."))

    def test_the_plain_comparison_names_the_variable_too(self):
        checks = [{"name": CHECK, "argv": [sys.executable, "-B", "-c", "import core"], "timeout": 60}]
        with started_from(self.shell):
            recorded = verification.capture_baseline(self.root, checks, allow_execution=True)
        with started_from(self.more):
            status, codes, detail = self.said(verification.verify_repository(self.root, recorded["baseline_path"], allow_execution=True))
        self.assertEqual((codes.count("environment_changed"), detail), (1, DIFFER + " Variables that differ among them: PATH."))

    def test_a_variable_the_check_declares_is_a_candidate_by_its_name_and_has_no_digest_of_its_own(self):
        token = "NANOLIZE_TEST_TOKEN"
        declared = {"env_allowlist": ["PATH", token], "env": {"NANOLIZE_TEST_OWN": "the-check's-own"}}
        with started_from({**self.shell, token: "token-value-one"}):
            captured = self.capture(**declared)
        with started_from({**self.shell, token: "token-value-two"}):
            status, codes, detail = self.verify(captured)
        self.assertEqual((status, codes), ("unverified", ["environment_changed"]))
        # No record says that it is this one: it is given as the candidate it is. The value of the check's own env
        # is the baseline's on both sides and cannot be what differs, so its name is none.
        self.assertEqual(detail, DIFFER + " None of the variables every check is held to differs among them, so one that a "
                         "check inherits by its own env_allowlist does, among: " + token + ".")
        original, text = self.frozen(captured)
        variables, = original[RECORD].values()
        self.assertFalse({token, "NANOLIZE_TEST_OWN"} & set(variables), variables)
        alone = [hashlib.sha256(stated.encode()).hexdigest()
                 for stated in ("token-value-one", json.dumps("token-value-one"), json.dumps([token, "token-value-one"]))]
        self.assertFalse([digest for digest in alone if digest in text])

    def test_a_value_of_a_checks_own_env_that_names_the_checkout_is_a_candidate_in_another_checkout(self):
        # A bundle commits to such a value with the checkout taken out of it, and the fingerprint holds it whole: in
        # another checkout the environment differs for that value, and none of the inherited names moved.
        data, token = "NANOLIZE_TEST_DATA", "NANOLIZE_TEST_TOKEN"
        with started_from({**self.shell, token: "the-same-on-both-sides"}):
            exported = self.bundle(env={data: str(self.root / "data")}, env_allowlist=["PATH", token])
            other = self.base / "elsewhere"
            shutil.copytree(self.root, other, ignore=shutil.ignore_patterns(".nanolize", "__pycache__"))
            status, codes, detail = self.verify_bundle(exported, other, environment={data: str(other / "data")})
        self.assertEqual((status, codes), ("unverified", ["environment_changed"]))
        self.assertEqual(detail, DIFFER + " None of the variables every check is held to differs among them, so one that a "
                         "check inherits by its own env_allowlist or was given for its env by this verification does, "
                         "among: " + data + ", " + token + ".")


class ABaselineWithoutTheRecordTests(Project):
    def test_a_baseline_of_before_compares_as_it_did_and_says_how_to_get_the_names(self):
        with started_from(self.shell), earlier_version():
            captured = self.capture()
        self.assertNotIn(RECORD, self.frozen(captured)[0])
        with started_from(self.shell):
            self.assertEqual(self.verify(captured), ("checks_passed", [], ""))
        with started_from(self.more):
            self.assertEqual(self.verify(captured), ("unverified", ["environment_changed"], DIFFER + " " + UNRECORDED))

    def test_a_bundle_of_before_compares_as_it_did_and_says_how_to_get_the_names(self):
        with started_from(self.shell), earlier_version():
            exported = self.bundle()
        self.assertNotIn(RECORD, json.loads(Path(exported["bundle_path"]).read_text())["baseline"])
        with started_from(self.shell):
            self.assertEqual(self.verify_bundle(exported), ("checks_passed", [], ""))
        with started_from(self.more):
            self.assertEqual(self.verify_bundle(exported), ("unverified", ["environment_changed"], DIFFER + " " + UNRECORDED))


def fingerprint(sha256, inheritance="all", names=()):
    return {"inheritance": inheritance, "names": list(names), "sha256": sha256}


class TheMessageTests(unittest.TestCase):
    """verification.environment_difference over records as they are read from a baseline's or a bundle's file."""
    ONE = FIRST + " Check environments that differ: a."

    def said(self, recorded, observed, then, now, **stated):
        return verification.environment_difference(recorded, observed, then, now, **stated)

    def of_one_check(self, then, now, old=None, new=None, **stated):
        return self.said({"check_environments": {"a": fingerprint("then") if old is None else old}},
                         {"check_environments": {"a": fingerprint("now") if new is None else new}}, then, now, **stated)

    def test_three_checks_and_five_variables_are_named_the_rest_counted_and_a_part_named_by_its_key(self):
        recorded = {"python": {"version": "3.11"}, "check_environments": {name: fingerprint("then") for name in "abcde"}}
        observed = {"python": {"version": "3.12"}, "check_environments": {name: fingerprint("now") for name in "abcde"}}
        self.assertEqual(self.said(recorded, observed, {"then": dict.fromkeys("PQRSTUV", "1")}, {"now": dict.fromkeys("PQRSTUV", "2")}),
                         FIRST + " Check environments that differ: a, b, c (+2 more). Variables that differ among "
                         "them: P, Q, R, S, T (+2 more). Parts of the environment's record that differ as well: python.")
        # Without a check whose environment differs, a part alone, with a record or without one.
        same = {"check_environments": {"a": fingerprint("then")}}
        for then in (None, {}):
            self.assertEqual(self.said({**same, "python": 1, "platform": 1}, {**same, "python": 2, "platform": 1}, then, {}),
                             FIRST + " Parts of the environment's record that differ: python.")

    def test_what_is_named_depends_on_what_the_records_hold_for_the_check(self):
        self.assertEqual(self.of_one_check({"then": {"PATH": "1", "VIRTUAL_ENV": "1"}}, {"now": {"PATH": "2"}}),
                         self.ONE + " Variables that differ among them: PATH, VIRTUAL_ENV.")
        # Nothing recorded moved: the names of the check's own that can differ are the candidates. Those it inherits
        # by its env_allowlist; where the verification was given the values of its env (a bundle's), their names
        # too; with none, the check alone.
        own = [fingerprint(sha, ["PATH", "TOKEN"], ["DATA", "PATH", "TOKEN"]) for sha in ("then", "now")]
        same = ({"then": {"PATH": "1"}}, {"now": {"PATH": "1"}})
        self.assertEqual(self.of_one_check(*same, *own), self.ONE + " None of the variables every check is held to differs "
                         "among them, so one that a check inherits by its own env_allowlist does, among: TOKEN.")
        self.assertIn("env_allowlist or was given for its env by this verification does, among: DATA, TOKEN.",
                      self.of_one_check(*same, *own, stated=True))
        self.assertEqual(self.of_one_check(*same), self.ONE)
        self.assertEqual(self.of_one_check(*same, fingerprint("then", "all", ["DATA"]), fingerprint("now", "all", ["DATA"])),
                         self.ONE)
        # A check on one side only, and a record that lacks the check's environment.
        self.assertEqual(self.said({"check_environments": {}}, {"check_environments": {"a": fingerprint("now")}},
                                   {}, {"now": {}}), self.ONE)
        self.assertEqual(self.of_one_check({}, {"now": {"PATH": "1"}}), self.ONE)
        # No record at all: how to get the names, and nothing else.
        self.assertEqual(self.of_one_check(None, {"now": {"PATH": "1"}}), self.ONE + " " + UNRECORDED)

    def test_a_record_that_is_not_what_it_should_be_counts_as_absent_and_raises_nothing(self):
        now = {"now": {"PATH": "1"}}
        # A record that is there and is not what this version writes is not the baseline of a version that kept
        # none: the check alone is named, as for a record without the check's environment.
        for then in ([], "x", 7, {}, {"then": ["PATH"]}, {"then": "PATH"}, {"then": None}):
            with self.subTest(then=then):
                self.assertEqual(self.of_one_check(then, now), self.ONE)
        self.assertEqual(self.of_one_check({"then": {"PATH": ["v"]}}, now), self.ONE + " Variables that differ among them: PATH.")
        for old in ("zzz", ["then"], {"sha256": ["then"]}, {"sha256": "then", "names": 7}):  # no fingerprint, or half of one
            with self.subTest(old=old):
                self.assertEqual(self.of_one_check({"then": {"PATH": "1"}}, now, old=old), self.ONE)
        listed = [fingerprint(sha, [["x"]], [["x"], 3, "DATA"]) for sha in ("then", "now")]  # names that are no names
        self.assertEqual(self.of_one_check({"then": {}}, {"now": {}}, *listed), self.ONE)
        self.assertIn("among: DATA.", self.of_one_check({"then": {}}, {"now": {}}, *listed, stated=True))
        for recorded in (None, [], "x"):  # an environment that is no mapping differs in everything observed
            with self.subTest(recorded=recorded):
                self.assertEqual(self.said(recorded, {"python": 1, "check_environments": {"a": fingerprint("now")}}, {}, now),
                                 self.ONE + " Parts of the environment's record that differ as well: python.")
        self.assertEqual(self.of_one_check({"then": {"PATH": "1"}}, "x"), self.ONE)


if __name__ == "__main__":
    unittest.main()
