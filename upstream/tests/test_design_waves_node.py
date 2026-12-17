# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A design that tries its files as their designers end (design_tests' ``waves``, with ``together`` False), for
leaves whose designed files are vitest files and for leaves whose designed files are Jest files: a round that is
settled in waves does for such files what a round that is settled at once does.

test_design_waves asks this of pytest files. Here the projects are those of
test_vitest_design and test_jest_design (their stand-ins for node with vitest and with Jest) with a second leaf of
constants, and the designers are ordered by events, as there: a designer that is not to end first waits until a file is there,
which the trial of the wave before its own writes when it begins (in the design without waves: which the designer
before it writes when it ends), and for five minutes at most, so that a design that never gets there still ends
(a wait lasts as long as the trial before it does, on whatever machine). No test asserts a duration: what is
asserted is which files each trial tried, beside which files of the tree, and which sessions had ended when it
began.

Every comparison runs one project twice, without waves (``waves`` False, ``together`` True) and with them, and
compares how every file ended (accepted with which check, refused in which round for which reasons), the runner
failures, the refused files nobody was asked to correct, the files committed in the tree, and what each session was
given (its instructions and request, the designed files in its workspace, what the program of the rules before a
run said there). What is left out of the comparison, because it differs by what waves are: a check's name (it ends
in a number in the order of acceptance, which is the order the waves were settled in), the order of the lists the
design returns and of the files a review is given (the same), ``session_seconds`` of a request (the time the design
had left), and the trials themselves (one for a round, or one for a wave; a run of the accepted files together, or
none).

What the tests hold, each for vitest files and for Jest files unless it says otherwise:

1. A round: the files of the leaf whose designer ended are tried while the other designer still writes, then the
   other leaf's files beside the file accepted before; a refusal is told once, to the next round's session of its
   own leaf. And a leaf that has its test and a refused file is asked to correct that file whichever wave settled
   it (before, only a leaf of the round's last wave was: see the test).
2. What is decided before the sessions holds for the files of every wave: where a leaf's files stand (a project
   whose vitest collects files under src/ alone), the command (a project whose Jest takes the other word for its
   pattern), the exports a contract fixes, the program of the rules in a session's workspace.
3. A leaf that breaks importing. A trial decides that from its own files, and a trial of a wave holds fewer files
   than the trial of a round. Waves cannot change what a leaf is told or whether it is given up, for what the code
   does in three places. All sessions of a leaf in a round are settled in one wave (a leaf of which a session still
   writes is not chosen), so a trial holds every file of the round of each leaf it holds, with waves as without.
   A trial knocks a leaf out against the checks that declare it and no other (the knockout scope "declared"), and
   a designed file's check declares its own leaf: whether "every check failed while importing" is asked of the
   leaf's own files. And the leaves of which a file calls the project where a knocked-out function costs the file
   its cases (``calling`` in the trial) are the files' own leaves. The test pins the last of these, where a
   difference would show: the file with such a call shares its trial with the other leaf's file without waves and
   has a trial of its own with them. (Made a property of the trial and not of the leaf, the two designs differ.)
4. Leaves with a command of their own (vitest) beside a leaf of the one command's pytest files, in three waves:
   each refused file is told in the words of its own command's files, and the reviews are given the same files in
   the same groups.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_jest_design as jest
import test_vitest_design as vitest
from test_leaf_test_design import RUN_ONE
from test_leaf_test_validity import POLICY
from nanolize import design_static, design_static_es, effort_runner, graph_contract, leaf_test_design
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

# A designer: it writes the files its leaf has for this round in the script the test gave ({leaf: [{name: text} for
# each round]}) and lists them. What it was told, which designed files its workspace held when it started and what
# the program of the rules before a run said of its files is written down, one file a session, when it ends.
DESIGNER = '''import json, os, re, subprocess, sys, time
script, result, logs = sys.argv[1:4]
lines = sys.stdin.read().splitlines()
payload = next(json.loads(line) for line in lines if line.startswith("{"))
script = json.load(open(script))
if "leaf" not in payload:  # a reviewer: it accepts every file, and what it was given is written down
    os.makedirs(os.path.join(logs, "reviews"), exist_ok=True)
    with open(os.path.join(logs, "reviews", str(os.getpid()) + ".json"), "w") as stream:
        json.dump({"payload": payload, "prompt": [line for line in lines if not line.startswith("{")],
                   "listed": open(NAMES).read() if os.path.exists(NAMES) else None}, stream)
    with open(result, "w") as stream:
        json.dump({"verdicts": [{"path": test["path"], "accept": True, "reason": "sound"} for test in payload["tests"]]},
                  stream)
    sys.exit(0)
leaf = payload["leaf"]["id"]
number = int(re.search(r"/round-(\\d+)/[^/]+/workspace$", os.getcwd()).group(1))
key = leaf + "-" + str(number)
held = sorted(os.path.relpath(os.path.join(folder, name)) for folder, _, names in os.walk(".")
              for name in names if "nanolize_contracts" in folder.split(os.sep))
answers = script["files"].get(leaf, [])
files = answers[number - 1] if number <= len(answers) else {}
os.makedirs(payload["directory"], exist_ok=True)
for name, text in files.items():
    with open(payload["directory"] + name, "w") as stream:
        stream.write(text)
checked = subprocess.run([sys.executable, "-I", CHECKER, *[payload["directory"] + name for name in sorted(files)]],
                         capture_output=True, text=True).stdout.splitlines() if os.path.exists(CHECKER) else None
record = {"payload": payload, "prompt": [line for line in lines if not line.startswith("{")], "held": held,
          "program": os.path.exists(PROGRAM), "checked": checked,
          "listed": open(NAMES).read() if os.path.exists(NAMES) else None}
# It ends when the file it waits for is there, and after five minutes whatever happened.
awaited = script["waits"].get(key)
if awaited:
    until = time.time() + 300
    while not os.path.exists(awaited) and time.time() < until:
        time.sleep(0.02)
    record["saw"] = os.path.exists(awaited)
with open(os.path.join(logs, key + ".part"), "w") as stream:
    json.dump(record, stream)
os.replace(os.path.join(logs, key + ".part"), os.path.join(logs, key + ".json"))
with open(result, "w") as stream:
    json.dump({"tests": [{"path": payload["directory"] + name, "features": [], "knowledge_ids": []} for name in files]},
              stream)
'''.replace("CHECKER", repr(design_static_es.SCRIPT)).replace("PROGRAM", repr(design_static.SCRIPT)).replace(
    "NAMES", repr(leaf_test_design.EXTERNAL_NAMES_FILE))


def committed(root, files, message="more"):
    """Write ``files`` ({path: text}) into the repository ``root`` and commit them."""
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", message]):
        subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)


def designed(tree):
    """The designed files the tree holds, as git lists them."""
    return sorted(path for path in subprocess.run(["git", "ls-files"], cwd=tree, check=True, capture_output=True,
                                                  text=True).stdout.split() if "nanolize_contracts/" in path)


class Designs:
    """One project, designed twice: without waves and with them. A test class builds the project (``root``, ``state``,
    ``manifest``, ``template``, and the designer's program in ``base``)."""

    def design(self, files, order, waves, rounds=1, targets=("extra", "more"), template=None, reviewer=False, pair=None,
               **more):
        """One design of ``targets`` in a private copy of the project. The designers write ``files`` ({leaf: [the
        files of its answer in each round]}); in every round they end in ``order`` (leaves; or one such order for
        each round, of the leaves that round asks), each when something has happened: with waves when the trial of
        the wave before its own has begun (the stand-in for the trial says so), without them when the designer
        before it has ended. ``reviewer``: with a review, by a stand-in that accepts every file. ``pair``: what the
        knockout of its leaf showed of every file, in the place of a trial's runs (as test_vitest_design does it).
        Returns what the design gave back and what was seen of it."""
        number = next(self.serial)
        logs, marks = self.base / f"logs-{number}", self.base / f"marks-{number}"
        logs.mkdir()
        marks.mkdir()
        orders = [order] * rounds if isinstance(order[0], str) else list(order)

        def awaited(turn, position):
            if not waves:
                return logs / f"{orders[turn - 1][position - 1]}-{turn}.json"
            return marks / (f"baseline-{turn}.json" if position == 1 else f"baseline-{turn}-w{position}.json")
        (self.base / f"script-{number}.json").write_text(json.dumps({"files": files, "waits": {
            f"{leaf}-{turn}": str(awaited(turn, position))
            for turn, ending in enumerate(orders, 1) for position, leaf in enumerate(ending) if position}}))
        _, commit, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, commit, directory / "tree")
        runner = effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.base / "designer.py"), str(self.base / f"script-{number}.json"), "{result_path}",
            str(logs)]})
        trials, real, unrevised, placed = [], leaf_test_design._trial, [], {}
        # The runs before the sessions (for which leaves each was made), and what the gate of the exports a file
        # takes was handed for each file: which list (the first the design handed it, the second, ...: each is
        # kept, so that one list is told from another by what it is) and what it holds.
        probes, gated, lists = [], [], []
        uncollected, contract = leaf_test_design._uncollected, leaf_test_design._es_contract_reasons

        def probing(tree, template, lent=(), plan=None, leaves=(), until=None):
            probes.append(sorted(leaves))
            return uncollected(tree, template, lent, plan, leaves, until)

        def gating(test, files, external, *arguments, **named):
            if not any(external is seen for seen in lists):
                lists.append(external)
            gated.append((test["path"], next(index for index, seen in enumerate(lists) if seen is external), sorted(external)))
            return contract(test, files, external, *arguments, **named)

        def captured(tree, manifest, *arguments, **named):
            return {"validity": {"checks": {check["name"]: vitest.VALID for check in manifest["checks"]},
                                 "matrix": {check["name"]: {check["capabilities"][0]: pair} for check in manifest["checks"]}}}

        def trial(tree, plan, tests, policy, output, label, *arguments, **options):
            # What each trial tried, beside which designed files of the tree, and which sessions had ended by then.
            trials.append({"file": Path(output).name, "label": label, "tried": sorted(test["path"] for test in tests),
                           "repetitions": policy["repetitions"], "tree": designed(tree),
                           "ended": sorted(path.stem for path in logs.glob("*.json")),
                           "words": (options.get("kind"), options.get("runner"))})
            (marks / Path(output).name).write_text("begun\n")
            return real(tree, plan, tests, policy, output, label, *arguments, **options)
        with contextlib.ExitStack() as patches:
            for name, stand_in in (("_trial", trial), ("_uncollected", probing), ("_es_contract_reasons", gating),
                                   *((("_captured", captured), ("_leaving", lambda *arguments, **named: {})) if pair else ())):
                patches.enter_context(patch.object(leaf_test_design, name, stand_in))
            accepted, rejected, failures, _ = leaf_test_design.design_tests(
                tree, commit, plan_capabilities(tree, self.manifest, excluded=[]), list(targets), validate_policy(POLICY),
                leaf_test_design._template(template or self.template), directory, identity, runner,
                runner if reviewer else None, rounds,
                time.time() + 3000, waves=waves, together=waves is False, unrevised=unrevised, placed=placed, **more)
        return {"accepted": sorted(test["path"] for test in accepted),
                # A check without its name, which holds the design's identity and a number in the order of acceptance.
                "checks": {test["path"]: {key: value for key, value in test["check"].items() if key != "name"}
                           for test in accepted},
                "names": {test["path"]: test["names"] for test in accepted},
                "rejected": sorted(((item["path"], str(item["round"]), item["reasons"]) for item in rejected), key=repr),
                "failures": sorted(failures, key=repr), "unrevised": sorted(unrevised, key=repr), "placed": placed,
                "tree": designed(tree), "trials": trials, "probes": probes, "gated": gated,
                "baselines": sorted(path.name for path in directory.glob("baseline-*.json")),
                "told": {path.stem: json.loads(path.read_text()) for path in sorted(logs.glob("*.json"))},
                "reviews": [json.loads(path.read_text()) for path in sorted(logs.glob("reviews/*.json"))]}

    def both(self, arguments):
        """What the designs of ``arguments`` found, without waves and with them: (plain, waved)."""
        return tuple(self.design(waves=waves, **arguments) for waves in (False, True))

    def ends(self, found):
        """How every file of a design ended, and what is left of it: what two designs of one project must agree on."""
        return {key: found[key] for key in ("accepted", "checks", "names", "rejected", "failures", "unrevised", "tree")}

    def given(self, found):
        """What each session of a design was given, by leaf and round: its request and instructions, the designed
        files in its workspace, and what the program of the rules before a run said of its files there. Without
        ``session_seconds``, which is the time the design had left when the session started."""
        return {key: {**{name: entry[name] for name in ("prompt", "held", "program", "checked", "listed")},
                      "payload": {name: value for name, value in entry["payload"].items() if name != "session_seconds"}}
                for key, entry in found["told"].items()}


class Project(Designs):
    """Two leaves of one test runner's files, ``extra`` and ``more``, in one design."""
    FIXTURE = SUFFIX = GOOD = MOCK = WORDS = None  # the runner's project, its files, and what a trial is told of them

    def project(self, files=None):
        """The fixture's project with a second leaf whose source is constants (``more``: no knockout has anything
        to replace in either leaf, so a file that passes on the original and repeats is accepted), and the designer."""
        type(self).FIXTURE.setUp(self)
        self.base = self.root.parent
        committed(self.root, {"src/more.ts": "export const LIMITS = { ok: 200, missing: 404 };\n", **(files or {})})
        self.raw = {**self.raw,
                    "capabilities": [*self.raw["capabilities"],
                                     {"id": "more", "label": "More", "parent": "app", "paths": ["src/more.ts"]}],
                    "checks": [*self.raw["checks"], {"name": "more-weak", "capabilities": ["more"],
                                                     "argv": [sys.executable, "-B", "-c", "open('src/more.ts')"]}]}
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        (self.base / "designer.py").write_text(DESIGNER)
        self.serial = itertools.count(1)

    def text(self, leaf, passes=True, more=""):
        """A test file of ``leaf`` with one case; ``passes``: whether the stand-in for node passes it."""
        text = self.GOOD if leaf == "extra" else self.GOOD.replace("TABLE", "LIMITS").replace("extra.js", "more.js")
        return (text if passes else text.replace("expect(200).toBe(200)", "expect(200).toBe(404)")) + more

    def path(self, leaf, name, place=leaf_test_design.DESIGNED_TESTS):
        return place + leaf + "/" + name + self.SUFFIX


class Rounds(Project):
    """A round that is settled in two waves, and the round after it."""

    # One round; the designer of the leaf that is asked second ends first.

    def one_round(self):
        self.project()
        return {"order": ("more", "extra"), "files": {
            "extra": [{"table" + self.SUFFIX: self.text("extra"), "fails" + self.SUFFIX: self.text("extra", False),
                       "mocked" + self.SUFFIX: self.text("extra", more=self.MOCK)}],
            "more": [{"table" + self.SUFFIX: self.text("more"), "fails" + self.SUFFIX: self.text("more", False),
                      "test_table.py": "import more\n\n\ndef test_table():\n    assert more\n"}]}}

    def test_a_round_tries_the_files_of_the_leaf_that_ended_while_the_other_designer_still_writes(self):
        plain, waved = self.both(self.one_round())
        extra, more = (lambda name: self.path("extra", name)), (lambda name: self.path("more", name))
        # Without waves: one trial of the four files that passed the gates, when both designers have ended, and one
        # more of the accepted files together, since they ran beside files that were refused.
        self.assertEqual([(trial["file"], trial["label"], trial["tried"], trial["ended"]) for trial in plain["trials"]],
                         [("baseline-1.json", 1, [extra("fails"), extra("table"), more("fails"), more("table")],
                           ["extra-1", "more-1"]),
                          ("baseline-final-1.json", "final", [extra("table"), more("table")], ["extra-1", "more-1"])])
        # With waves: the files of the leaf whose designer ended are tried in a trial of their own while the other
        # designer still writes (that one ended because this trial had begun, and not because its time was over);
        # then the other leaf's files, beside the file accepted before them. No run of the accepted files together.
        self.assertEqual([(trial["file"], trial["label"], trial["tried"], trial["ended"], trial["tree"])
                          for trial in waved["trials"]],
                         [("baseline-1.json", 1, [more("fails"), more("table")], ["more-1"], [more("fails"), more("table")]),
                          ("baseline-1-w2.json", 1, [extra("fails"), extra("table")], ["extra-1", "more-1"],
                           [extra("fails"), extra("table"), more("table")])])
        self.assertIs(waved["told"]["extra-1"]["saw"], True)
        self.assertEqual((plain["baselines"], waved["baselines"]),
                         (["baseline-1.json", "baseline-final-1.json"], ["baseline-1-w2.json", "baseline-1.json"]))
        # A light file runs more often in a trial of a design with waves; every trial is told the files' runner.
        self.assertEqual([{trial["repetitions"] for trial in found["trials"]} for found in (plain, waved)],
                         [{POLICY["repetitions"]}, {leaf_test_design.TRIAL_REPETITIONS}])
        self.assertEqual({trial["words"] for trial in plain["trials"] + waved["trials"]}, {self.WORDS})
        # Every file ends as it ends without waves: accepted with the same check, or refused in the same round for
        # the same reasons; the same files are committed, and each session was given the same.
        self.assertEqual(self.ends(waved), self.ends(plain))
        self.assertEqual(self.given(waved), self.given(plain))
        self.assertEqual((plain["accepted"], plain["tree"], plain["failures"]),
                         ([extra("table"), more("table")], [extra("table"), more("table")], []))
        self.assertEqual([(path, number, reasons[0]) for path, number, reasons in plain["rejected"]],
                         [(extra("fails"), "1", "not_passing_on_original"), (extra("mocked"), "1", "forbidden_call"),
                          (more("fails"), "1", "not_passing_on_original"),
                          (leaf_test_design.DESIGNED_TESTS + "more/test_table.py", "1", "invalid_or_taken_path")])

    # Two rounds; in each the designer of ``extra`` ends first.

    def two_rounds(self):
        # ``extra`` ends its first round without a test (one file refused before it ran, one by its trial) and is
        # asked again; ``more`` has its test and one file its trial refused, which it is asked to correct.
        self.project()
        return {"order": ("extra", "more"), "rounds": 2, "files": {
            "extra": [{"fails" + self.SUFFIX: self.text("extra", False),
                       "mocked" + self.SUFFIX: self.text("extra", more=self.MOCK)}, {"fails" + self.SUFFIX: self.text("extra")}],
            "more": [{"table" + self.SUFFIX: self.text("more"), "fails" + self.SUFFIX: self.text("more", False),
                      "test_table.py": "import more\n\n\ndef test_table():\n    assert more\n"},
                     {"fails" + self.SUFFIX: self.text("more")}]}}

    def test_a_refusal_is_told_once_to_the_next_round_s_session_of_its_own_leaf(self):
        plain, waved = self.both(self.two_rounds())
        extra, more = (lambda name: self.path("extra", name)), (lambda name: self.path("more", name))
        # Each round of the design with waves is two trials, the second beside what the first accepted.
        self.assertEqual([(trial["file"], trial["tried"], trial["ended"], trial["tree"]) for trial in waved["trials"]],
                         [("baseline-1.json", [extra("fails")], ["extra-1"], [extra("fails")]),
                          ("baseline-1-w2.json", [more("fails"), more("table")], ["extra-1", "more-1"],
                           [more("fails"), more("table")]),
                          ("baseline-2.json", [extra("fails")], ["extra-1", "extra-2", "more-1"],
                           [extra("fails"), more("table")]),
                          ("baseline-2-w2.json", [more("fails")], ["extra-1", "extra-2", "more-1", "more-2"],
                           [extra("fails"), more("fails"), more("table")])])
        self.assertEqual([waved["told"][key]["saw"] for key in ("more-1", "more-2")], [True, True])
        self.assertEqual([(trial["file"], trial["tried"]) for trial in plain["trials"]],
                         [("baseline-1.json", [extra("fails"), more("fails"), more("table")]),
                          ("baseline-2.json", [extra("fails"), more("fails")]),
                          ("baseline-final-1.json", [extra("fails"), more("fails"), more("table")])])
        for found in (plain, waved):
            # The leaf of the first wave reads each of its two refusals once, and none of the other leaf's files.
            again = found["told"]["extra-2"]["payload"]
            self.assertEqual([(item.get("path"), item["reasons"][0]) for item in again["feedback"]],
                             [(extra("mocked"), "forbidden_call"), (extra("fails"), "not_passing_on_original")])
            self.assertEqual(again["earlier_files"], [extra("fails"), extra("mocked")])
            # The leaf of the second wave corrects the file its trial refused: that refusal once, and no other.
            rework = found["told"]["more-2"]["payload"]
            self.assertEqual((rework["wanted"], rework["earlier_files"],
                              [(item.get("path"), item["reasons"][0]) for item in rework["feedback"]]),
                             ("rework", [more("fails")], [(more("fails"), "not_passing_on_original")]))
        self.assertEqual(self.given(waved), self.given(plain))
        self.assertEqual(self.ends(waved), self.ends(plain))
        self.assertEqual((plain["accepted"], plain["failures"]), ([extra("fails"), more("fails"), more("table")], []))
        # The one refused file that no session was asked to correct is the one that is no file of the design's form.
        self.assertEqual([item["path"] for item in plain["unrevised"]],
                         [leaf_test_design.DESIGNED_TESTS + "more/test_table.py"])

    def rework(self):
        # ``extra`` has its test and one file its trial refused; ``more`` has its test and nothing else.
        self.project()
        return {"order": ("extra", "more"), "rounds": 2, "files": {
            "extra": [{"table" + self.SUFFIX: self.text("extra"), "fails" + self.SUFFIX: self.text("extra", False)},
                      {"fails" + self.SUFFIX: self.text("extra")}],
            "more": [{"table" + self.SUFFIX: self.text("more")}]}}

    def test_a_leaf_that_was_settled_in_a_round_s_first_wave_is_asked_to_correct_its_refused_file(self):
        # Before, the design with waves started no session in the second round: each settling of a round took a new
        # number for "when the last round refused its files" (``latest``), so a file that a wave before the round's
        # last one refused was none of the last round's (reworked), and its leaf, which lacks nothing else, was not
        # asked again. Its refused file was then one nobody was asked to correct. A round takes the number once.
        plain, waved = self.both(self.rework())
        extra, more = (lambda name: self.path("extra", name)), (lambda name: self.path("more", name))
        # Without waves the next round asks the leaf that has its test to correct the file its trial refused.
        self.assertEqual(sorted(plain["told"]), ["extra-1", "extra-2", "more-1"])
        again = plain["told"]["extra-2"]["payload"]
        self.assertEqual((again["wanted"], again["earlier_files"],
                          [(item.get("path"), item["reasons"][0]) for item in again["feedback"]]),
                         ("rework", [extra("fails")], [(extra("fails"), "not_passing_on_original")]))
        self.assertEqual((plain["accepted"], plain["unrevised"]), ([extra("fails"), extra("table"), more("table")], []))
        # With waves the leaf was settled in the round's first wave, and it is asked the same.
        self.assertEqual([(trial["file"], trial["tried"], trial["ended"]) for trial in waved["trials"][:2]],
                         [("baseline-1.json", [extra("fails"), extra("table")], ["extra-1"]),
                          ("baseline-1-w2.json", [more("table")], ["extra-1", "more-1"])])
        self.assertEqual(sorted(waved["told"]), ["extra-1", "extra-2", "more-1"])
        self.assertEqual(self.given(waved), self.given(plain))
        self.assertEqual(self.ends(waved), self.ends(plain))


class Decisions(Project):
    """What a design decides once, before its sessions or in a trial, and a round that is settled in two waves."""

    # What a design decides before its sessions: where a leaf's files stand or which command runs them (the run
    # before the sessions), and the exports a contract fixes.

    CONFIGURED = PLACE = SOURCE = None  # the project's own configuration of the runner, and what follows from it

    def decided(self):
        self.project(self.CONFIGURED)
        exported = {"extra": "TABLE", "more": "LIMITS"}
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": [
            {**node, **({"interface": [graph_contract.es_entry("src/%s.ts" % node["id"], exported[node["id"]], "constant")]}
                        if node["id"] in exported else {"surface": "internal"})}
            for node in self.raw["capabilities"]]})["manifest"]

        def text(leaf, passes=True):  # a file of the leaf where its files stand
            return self.text(leaf, passes).replace("../../../src/", self.SOURCE)
        return {"order": ("extra", "more"), "files": {
            "extra": [{"table" + self.SUFFIX: text("extra")}],
            # One file takes an export the contract does not fix, one fails on the original.
            "more": [{"table" + self.SUFFIX: text("more"), "fails" + self.SUFFIX: text("more", False),
                      "other" + self.SUFFIX: text("more").replace("{ LIMITS }", "{ LIMITS, HIDDEN }")}]}}

    def test_what_a_design_decides_before_its_sessions_holds_for_the_files_of_every_wave(self):
        plain, waved = self.both(self.decided())
        extra, more = (lambda name: self.path("extra", name, self.PLACE)), (lambda name: self.path("more", name, self.PLACE))
        exports = ["src/extra.ts:TABLE", "src/more.ts:LIMITS"]
        for found in (plain, waved):
            # One run before the sessions, for both leaves, however often the round is settled.
            self.assertEqual(found["probes"], [["extra", "more"]])
            # Every file that was read is held to the exports the contract fixes: one list, made once.
            self.assertEqual([(name, listed) for name, _, listed in found["gated"]],
                             [(name, exports) for name in (extra("table"), more("table"), more("fails"), more("other"))])
            self.assertEqual({which for _, which, _ in found["gated"]}, {0})
            self.decided_for(found)
            # Each session was told its leaf's directory and exports, and had the list and the program of the rules.
            for key, leaf in (("extra-1", "extra"), ("more-1", "more")):
                told = found["told"][key]
                payload = told["payload"]
                self.assertEqual((payload["directory"], payload["leaf_external_names"], told["listed"], told["program"]),
                                 (self.PLACE + leaf + "/", ["src/%s.ts:%s" % (leaf, "TABLE" if leaf == "extra" else "LIMITS")],
                                  "src/extra.ts:TABLE\nsrc/more.ts:LIMITS\n", False))
            # (The program takes a file by its name at the leaf's place; what a file may take of the project's
            # exports is the gate's alone to say.)
            self.assertEqual(found["told"]["more-1"]["checked"][:-1],
                             [more(name) + ": passes the rules before a run" for name in ("fails", "other", "table")])
        # The files of the second wave are gated, placed and named as in the design without waves.
        self.assertEqual([(trial["file"], trial["tried"], trial["ended"], trial["tree"]) for trial in waved["trials"]],
                         [("baseline-1.json", [extra("table")], ["extra-1"], [extra("table")]),
                          ("baseline-1-w2.json", [more("fails"), more("table")], ["extra-1", "more-1"],
                           [extra("table"), more("fails"), more("table")])])
        self.assertEqual(self.ends(waved), self.ends(plain))
        self.assertEqual(self.given(waved), self.given(plain))
        self.assertEqual((plain["accepted"], plain["failures"]), ([extra("table"), more("table")], []))
        self.assertEqual([(name, number, reasons[0]) for name, number, reasons in plain["rejected"]],
                         [(more("fails"), "1", "not_passing_on_original"), (more("other"), "1", "outside_external_contract")])
        self.assertEqual(plain["rejected"][1][2], ["outside_external_contract", "not in the external contract: src/more.ts:HIDDEN"])

    # A leaf whose files all lost their cases with the leaf knocked out (the module's docstring, 3).

    LATE = None  # a file of ``extra`` that calls the project where a knocked-out function costs it its cases, and the call

    def breaking(self):
        # The knockout of its leaf left no case of any file. The file of ``extra`` calls the project where that
        # costs a file its cases; the file of ``more`` calls nothing outside its test.
        self.project()
        return {"order": [("extra", "more"), ("extra",)], "rounds": 2, "pair": vitest.BROKEN, "files": {
            "extra": [{"table" + self.SUFFIX: self.LATE[0]}] * 2, "more": [{"table" + self.SUFFIX: self.text("more")}]}}

    def test_a_leaf_breaks_importing_by_its_own_files_whichever_files_share_its_trial(self):
        plain, waved = self.both(self.breaking())
        extra, more = self.path("extra", "table"), self.path("more", "table")
        late = ["import_only_knockout_failure", leaf_test_design.ES_LATE_NOTE % self.LATE[1]]
        broken = ["knockout_breaks_import", *leaf_test_design.ES_KNOCKOUT_NOTES["knockout_breaks_import"]]
        # Without waves the two leaves' files share the first round's trial; with waves each leaf's file has its own.
        self.assertEqual([(trial["file"], trial["tried"]) for trial in plain["trials"]],
                         [("baseline-1.json", [extra, more]), ("baseline-2.json", [extra])])
        self.assertEqual([(trial["file"], trial["tried"], trial["ended"]) for trial in waved["trials"]],
                         [("baseline-1.json", [extra], ["extra-1"]), ("baseline-1-w2.json", [more], ["extra-1", "more-1"]),
                          ("baseline-2.json", [extra], ["extra-1", "extra-2", "more-1"])])
        for found in (plain, waved):
            # The leaf whose file shows the call is told the call and asked again; its refusal is told once.
            self.assertEqual([(number, reasons[:2]) for name, number, reasons in found["rejected"] if name == extra],
                             [("1", late), ("2", late)])
            self.assertEqual([item["reasons"][:2] for item in found["told"]["extra-2"]["payload"]["feedback"]], [late])
            # The other leaf is one that breaks importing, also where the file with the call was tried beside its
            # file: it is given up, which is said once, and no later round asks for it.
            self.assertEqual([reasons for name, _, reasons in found["rejected"] if name == more], [broken])
            self.assertEqual(found["failures"], [{"round": 2, "capability": "more", "status": "knockout_breaks_import"}])
            self.assertEqual(sorted(found["told"]), ["extra-1", "extra-2", "more-1"])
        self.assertEqual(self.ends(waved), self.ends(plain))
        self.assertEqual(self.given(waved), self.given(plain))


class Vitest:
    """Leaves of vitest files: test_vitest_design's project and its stand-in for node with vitest."""
    FIXTURE, SUFFIX, GOOD = vitest.VitestDesignTests, ".test.ts", vitest.GOOD
    MOCK, WORDS = 'vi.mock("../../../src/extra.js");\n', ("node", "vitest")
    # The project's configuration collects the test files under src/ alone: a leaf's files stand beside its source.
    CONFIGURED, PLACE, SOURCE = {"vitest.include": "src/\n"}, "src/nanolize_contracts/", "../../"
    LATE = vitest.FILES["late"]["table.test.ts"], "TABLE.rows"

    def decided_for(self, found):
        self.assertEqual(found["placed"], {"extra": self.PLACE, "more": self.PLACE})
        self.assertEqual({name: (check["argv"][3], check["test_nodes"], check["inputs"])
                          for name, check in found["checks"].items()}, {name: (name, [name], [name]) for name in found["accepted"]})


class Jest:
    """Leaves of Jest files: test_jest_design's project and its stand-in for node with Jest."""
    FIXTURE, SUFFIX, GOOD = jest.JestDesignTests, ".test.js", jest.GOOD
    MOCK, WORDS = 'jest.mock("../../../src/extra.js");\n', ("node", "jest")
    # The project's configuration names its tests with testRegex: Jest refuses the other word of the form's command.
    CONFIGURED, PLACE, SOURCE = {"jest.regex": "testRegex\n"}, leaf_test_design.DESIGNED_TESTS, "../../../src/"
    LATE = jest.LOADS, 'require("../../../src/extra.js")()'

    def decided_for(self, found):
        # The command the run before the sessions settled is every session's and every accepted file's.
        self.assertEqual(found["placed"], {})
        for argv in [*(told["payload"]["test_environment"]["argv"] for told in found["told"].values()),
                     *(check["argv"] for check in found["checks"].values())]:
            self.assertEqual(("--testRegex" in argv, "--testMatch" in argv), (True, False))


class VitestWaveTests(Vitest, Rounds, unittest.TestCase):
    """Rounds of two leaves of vitest files."""


class JestWaveTests(Jest, Rounds, unittest.TestCase):
    """Rounds of two leaves of Jest files."""


class VitestDecisionTests(Vitest, Decisions, unittest.TestCase):
    """What is decided once, for two leaves of vitest files."""


class JestDecisionTests(Jest, Decisions, unittest.TestCase):
    """What is decided once, for two leaves of Jest files."""


# Files of the leaves beside a Python leaf: a vitest file that calls its leaf while it is loaded and whose test never
# enters it, a pytest file that calls its leaf, and one that does not.
OUTSIDE = ('import { describe, expect, test } from "vitest";\nimport { run } from "../../../src/core.js";\n\n'
           'const doubled = run(2);\n\ndescribe("table", () => {\n  test("holds", () => { expect(4).toBe(4); });\n});\n')
PY_TEST = "import gen\n\n\ndef test_gen():\n    assert gen.gen() == 1\n"
PY_WEAK = "import gen\n\n\ndef test_weak():\n    assert gen is not None\n"


class OwnCommandWaveTests(Designs, unittest.TestCase):
    """Leaves that are asked with a command of their own (design_tests' ``own``: vitest files) beside a leaf of the one
    command's pytest files, in one design: test_leaf_test_design_per_leaf's project, with three waves."""

    def beside(self):
        vitest.VitestDesignTests.setUp(self)
        self.base = self.root.parent
        committed(self.root, {"tool/gen.py": "def gen():\n    return 1\n", "tests/run_one.py": RUN_ONE})
        self.raw = {**self.raw,
                    "capabilities": [*self.raw["capabilities"],
                                     {"id": "tool", "label": "Tool", "parent": "app", "paths": ["tool/gen.py"]}],
                    "checks": [*self.raw["checks"], {"name": "tool-weak", "capabilities": ["tool"],
                                                     "argv": [sys.executable, "-B", "-c", "open('tool/gen.py')"]}]}
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        (self.base / "designer.py").write_text(DESIGNER)
        self.serial = itertools.count(1)
        self.pytest = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                       "env": {"PYTHONPATH": "tool"}}
        own = leaf_test_design._template(self.template)
        # The designer of the Python leaf ends first, then that of the leaf of constants, then that of the leaf
        # with a function, which the knockout of ES modules replaces.
        return {"order": ("tool", "extra", "core"), "targets": ("core", "extra", "tool"), "template": self.pytest,
                "reviewer": True, "gpu": False, "own": {"core": own, "extra": own},
                "files": {"core": [{"outside.test.ts": OUTSIDE}], "extra": [{"table.test.ts": vitest.GOOD}],
                          "tool": [{"test_gen.py": PY_TEST, "test_weak.py": PY_WEAK}]}}

    def reviewed(self, found):
        """What each review of a design was given, by the files it read."""
        return {tuple(sorted(test["path"] for test in review["payload"]["tests"])): {
            **review, "payload": {**review["payload"], "tests": sorted(review["payload"]["tests"], key=repr)}}
            for review in found["reviews"]}

    def test_each_file_is_told_and_reviewed_by_its_own_command_whatever_wave_tried_it(self):
        plain, waved = self.both(self.beside())
        folder = leaf_test_design.DESIGNED_TESTS
        core, extra = folder + "core/outside.test.ts", folder + "extra/table.test.ts"
        gen, weak = folder + "tool/test_gen.py", folder + "tool/test_weak.py"
        # With waves: three trials, each beside what the waves before it accepted.
        self.assertEqual([(trial["file"], trial["tried"], trial["ended"], trial["tree"]) for trial in waved["trials"]],
                         [("baseline-1.json", [gen, weak], ["tool-1"], [gen, weak]),
                          ("baseline-1-w2.json", [extra], ["extra-1", "tool-1"], [extra, gen]),
                          ("baseline-1-w3.json", [core], ["core-1", "extra-1", "tool-1"], [core, extra, gen])])
        self.assertEqual([waved["told"][key]["saw"] for key in ("extra-1", "core-1")], [True, True])
        self.assertEqual([(trial["file"], trial["tried"]) for trial in plain["trials"]],
                         [("baseline-1.json", [core, extra, gen, weak]), ("baseline-final-1.json", [extra, gen])])
        # The one command runs pytest files, so no trial is told another ecosystem: each file carries its own.
        self.assertEqual({trial["words"] for trial in plain["trials"] + waved["trials"]}, {(None, None)})
        for found in (plain, waved):
            self.assertEqual(found["accepted"], [extra, gen])
            reasons = {name: reasons for name, _, reasons in found["rejected"]}
            self.assertEqual(sorted(reasons), [core, weak])
            # The vitest file is told in the words of a vitest file, the pytest file in those of a pytest file.
            self.assertEqual(reasons[core][:2], ["no_behavioral_knockout_failure", leaf_test_design.ES_LOADED_NOTE % "run"])
            for words in ("test functions", "pytest"):
                self.assertNotIn(words, " ".join(reasons[core]))
            self.assertEqual(reasons[weak][0], "no_behavioral_knockout_failure")
            # And each accepted file is reviewed among the files of its command, with where they ran.
            self.assertEqual(sorted(([test["path"] for test in review["payload"]["tests"]],
                                     review["payload"]["test_environment"]["argv"]) for review in found["reviews"]),
                             sorted([([extra], self.template["argv"]), ([gen], self.pytest["argv"])]))
        self.assertEqual(self.ends(waved), self.ends(plain))
        self.assertEqual(self.given(waved), self.given(plain))
        self.assertEqual(self.reviewed(waved), self.reviewed(plain))


if __name__ == "__main__":
    unittest.main()
