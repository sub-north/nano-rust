# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Files the owner has carried into every candidate: unchanged, uncounted, never an author's to write."""
import json
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_parallel_mainline as parallel
from nanolize import capabilities, code_size, execution
from nanolize.job_tools import acceptance, joins, read_state
from nanolize.repository import collect_snapshot
from nanolize.strategies import advice

BINARY = b"%PDF-1.5\r%\xe2\xe3\xcf\xd3\r\n" + bytes(range(256)) * 400     # not text: no token count exists
TABLE = json.dumps({"rows": list(range(60000))}).encode()                    # text that dwarfs the code


def rule_before(contracts, carried, known=()):
    """knowledge.carried_contracts as it was while it built a pattern for each question it asked
    (re.search with the pattern's text, for every record and every spelling): what the rule is
    compared with, statement for statement."""
    from nanolize.knowledge import _FORMATS, _opaque
    carried = [path for path in carried if isinstance(path, str)]
    if not carried:
        return list(contracts)
    others = [path for path in known if path not in set(carried)]

    def named(text, path):
        return re.search(r"(?<![\w./-])" + re.escape(path) + r"(?![\w/-])", text) is not None

    def filename(text):
        return "/" in text or re.search(r"[^.]\.[A-Za-z][A-Za-z0-9_]*$", text) is not None

    def tails(path):
        parts = path.split("/")
        return [tail for tail in ("/".join(parts[start:]) for start in range(1, len(parts)))
                if filename(tail)
                and not any(other == tail or other.endswith("/" + tail) for other in others)
                and sum(1 for other in carried if other == tail or other.endswith("/" + tail)) == 1]

    names = {path: [spelling for spelling in (path, *tails(path)) if filename(spelling)] for path in carried}
    kept, dropped = [], {}
    for item in contracts:
        text = item["statement"] + " " + " ".join(value for values in (item.get("details") or {}).values()
                                                   for value in values if isinstance(value, str))
        about = [path for path, spellings in names.items() if any(named(text, spelling) for spelling in spellings)]
        elsewhere = any(named(text, other) for other in others) if about else False
        if len(about) != 1 or elsewhere or item["kind"] == "interface":
            kept.append(item)
        else:
            dropped.setdefault((about[0], tuple(sorted(set(item["capabilities"])))), []).append(item)
    for (path, capabilities), items in sorted(dropped.items()):
        suffix = "." + path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
        kept.append({"id": _opaque("c", "carried", path, *capabilities), "kind": "data", "status": "reviewed",
                     "evidence_ids": [], "details": {}, "capabilities": list(capabilities),
                     "statement": "Carried file " + path + " (" + _FORMATS.get(suffix, "data file") + "): it is in every "
                                  "candidate unchanged at this path. Use it; do not write it or restate its content. "
                                  + str(len(items)) + " record" + ("" if len(items) == 1 else "s")
                                  + " that described its content field by field " + ("is" if len(items) == 1 else "are")
                                  + " left out."})
    return kept


class CarryTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def add(self, **files):
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Resources")
        self.original_head = self.git("rev-parse", "HEAD")

    def test_a_carried_file_is_on_neither_side_of_the_size_comparison(self):
        self.add(**{"ext/logo.bin": BINARY, "data/table.json": TABLE})
        plain = code_size.measure_code_size(self.root)
        self.assertFalse(plain["complete"])  # the binary file cannot be measured
        self.assertEqual([(item["path"], item["reason"]) for item in code_size.carry_candidates(plain)],
                         [("data/table.json", "large_share"), ("ext/logo.bin", "unmeasured")])
        carried = code_size.measure_code_size(self.root, carried=["ext/logo.bin", "data/table.json"])
        self.assertTrue(carried["complete"])
        self.assertEqual(code_size.carried_files(carried), ["data/table.json", "ext/logo.bin"])
        self.assertLess(carried["total_tokens"], 1000)  # the code alone
        self.assertGreater(plain["total_tokens"], 100 * carried["total_tokens"])
        self.assertEqual(code_size.carry_candidates(carried), [])
        # The same measurement again, as the job re-checks its original; and a candidate that keeps the files unchanged.
        self.assertEqual(code_size.measure_code_size(self.root, carried=code_size.carried_files(carried)), carried)
        self.assertEqual(code_size.measure_code_size(self.root, original=carried)["total_tokens"], carried["total_tokens"])
        (self.root / "data" / "table.json").write_text('{"rows": [1, 2, 3]}')  # a changed copy is the candidate's own text
        changed = code_size.measure_code_size(self.root, original=carried)
        self.assertIn("data/table.json", changed["inventory"])

    def test_the_manifest_lists_what_is_carried_and_only_ordinary_files_that_are_no_tests(self):
        self.add(**{"ext/logo.bin": BINARY})
        plan = capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["ext/logo.bin"]})
        self.assertEqual((plan["manifest"]["carry"], plan["size_measurement"]["complete"]), (["ext/logo.bin"], True))
        self.assertNotIn("carry", capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["ext/logo.bin"]}
                                                                 )["manifest"].get("capabilities")[0])
        for carry, message in ((["ext/missing.bin"], "no ordinary file"), (["tests/test_core.py"], "test file"),
                               (["../outside"], "distinct relative"), (["ext/logo.bin", "ext/logo.bin"], "distinct relative"),
                               ("ext/logo.bin", "distinct relative")):
            with self.assertRaisesRegex(ValueError, message):
                capabilities.plan_capabilities(self.root, {**self.manifest, "carry": carry})

    def test_a_file_the_inventory_holds_as_production_source_is_carried_whatever_its_name(self):
        # Before: a script named like a test that no test runner collects is production source to the inventory,
        # so a capability owns it, and the carry rule refused it by its name: a capability that owns such a file
        # (react's scripts/ci/test_print_warnings.sh) could not be kept as the original's at all.
        self.add(**{"tools/test_print_warnings.py": b"import sys\n\n\ndef warnings():\n    return sys.warnoptions\n"})
        manifest = {**self.manifest, "capabilities": [
            *self.manifest["capabilities"],
            {"id": "tools", "label": "Tools", "parent": self.manifest["capabilities"][0]["id"],
             "paths": ["tools/test_print_warnings.py"]}]}
        plain = capabilities.plan_capabilities(self.root, manifest)
        self.assertIn("tools/test_print_warnings.py", plain["inventory"])  # production source, with an owner
        kept = {**manifest, "carry": ["tools/test_print_warnings.py"],
                "carried_capabilities": [{"capability": "tools", "reason": "needed_by_scope"}]}
        plan = capabilities.plan_capabilities(self.root, kept, locked=["tools"])
        self.assertEqual(plan["manifest"]["carry"], ["tools/test_print_warnings.py"])
        self.assertEqual(capabilities.wholly_carried(plan), {"tools"})
        # A file that is a test to the inventory too is refused as it was.
        with self.assertRaisesRegex(ValueError, "test file"):
            capabilities.plan_capabilities(self.root, {**manifest, "carry": ["tests/test_core.py"]})

    def test_only_a_file_of_the_reviewed_original_is_carried(self):
        # Before: carry was checked against what is on disk. An ignored build product, or a file
        # reached through a linked directory, was accepted although the review never saw it.
        self.add(**{"ext/logo.bin": BINARY, ".gitignore": b"build/\n"})
        (self.root / "build").mkdir()
        (self.root / "build" / "kernel.so").write_bytes(BINARY)
        (self.root / "linked").symlink_to("ext")
        outside = self.base / "outside.bin"
        outside.write_bytes(BINARY)
        (self.root / "alias.bin").symlink_to(outside)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Links")
        for name in ("build/kernel.so", "linked/logo.bin", "alias.bin"):
            with self.assertRaisesRegex(ValueError, "Manifest carry names no ordinary file"):
                capabilities.plan_capabilities(self.root, {**self.manifest, "carry": [name]})
        plan = capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["ext/logo.bin"]})
        self.assertEqual(code_size.carried_files(plan["size_measurement"]), ["ext/logo.bin"])

    def test_a_job_whose_original_cannot_be_measured_is_refused_when_submitted_and_names_the_files(self):
        # Before: such a job ran its authors and its comparisons and then ended failed, its size "unverified".
        self.add(**{"ext/logo.bin": BINARY})
        controller = self.controller()  # the review starts: its owner sees the plan and the warning
        self.assertFalse(controller.plan["size_measurement"]["complete"])
        with self.assertRaisesRegex(ValueError, r"cannot be measured.*: ext/logo\.bin\. Name them in carry"):
            controller.submit(self.selection(controller), "doomed")
        self.assertFalse((self.state / "jobs").exists() and any((self.state / "jobs").iterdir()))  # nothing was started

    def test_a_job_carries_the_files_into_what_it_delivers(self):
        self.add(**{"ext/logo.bin": BINARY, "data/table.json": TABLE})
        controller = self.controller(carry=["ext/logo.bin", "data/table.json"])
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        delivered = self.private(job, "worktree")
        self.assertEqual(((delivered / "ext/logo.bin").read_bytes(), (delivered / "data/table.json").read_bytes()), (BINARY, TABLE))
        size = json.loads(self.private(job, "verification.json").read_text())["actual_size"]
        self.assertTrue(size["complete"])
        self.assertLess(size["baseline_tokens"], 1000)  # the table and the logo are not in the baseline
        contract = json.loads(self.control(job, "contract.json").read_text())
        self.assertEqual(contract["carried_files"]["paths"], ["data/table.json", "ext/logo.bin"])
        self.assertEqual(result["result"]["budget_status"], "met")
        # The result says how much of the delivery nobody wrote and no size counts, and why each file is kept:
        # these two are the owner's own entries of the list, of which nothing says more.
        table = len(code_size._tokenizer().encode_ordinary(TABLE.decode()))
        self.assertEqual(result["result"]["carried_files"], {
            "files": 2, "bytes": len(BINARY) + len(TABLE), "by_reason": {"file_choice": {"files": 2, "tokens": table}}})
        # And both figures: the job's own, with the carried files on neither side, and the whole repository's,
        # with them on both. Before, the first stood alone and read as the second.
        own, whole = result["result"]["size"], result["result"]["repository_size"]
        self.assertEqual((whole["carried_files"], whole["counted_files"], whole["metric"]), (2, 1, "tokens"))  # the logo holds no tokens
        self.assertGreater(whole["carried_tokens"], 100 * own["baseline_tokens"])
        self.assertEqual((whole["baseline_tokens"] - own["baseline_tokens"], whole["total_tokens"] - own["total_tokens"]),
                         (whole["carried_tokens"], whole["carried_tokens"]))
        self.assertLess(own["retained_percent"], 50)
        self.assertGreater(whole["retained_percent"], 99)  # the table dwarfs the code: the repository hardly shrank
        self.assertEqual(whole["retained_percent"], 100 * whole["total_tokens"] / whole["baseline_tokens"])

    def test_the_knowledge_gives_a_carried_file_as_its_interface_path_and_format(self):
        # Change 6.1: no author writes a carried file, so its content is not restated record by record.
        from nanolize.knowledge import carried_contracts

        def record(identity, kind, statement, capabilities=("data",), **details):
            return {"id": identity, "kind": kind, "status": "observed", "capabilities": list(capabilities),
                    "statement": statement, "evidence_ids": [], "details": {key: list(value) for key, value in details.items()}}
        known = ["pkg/data/categories.json", "pkg/data/other.json", "pkg/tables.py", "pkg/core.py", "configs/base.yaml",
                 "configs/models/base.yaml"]
        contracts = [
            record("d1", "data", "Declarative metadata categories.json; JSON field-pattern counts: 1203 entries."),
            record("d2", "data", "Declarative metadata for pkg/data/categories.json: every entry has id, name and synset."),
            record("d3", "data", "Public resource data.", inputs=["resource_name=data/categories.json", "parameter_path=[0]"]),
            record("i1", "interface", "Original declaration/type inventory for pkg/tables.py. Exact declarations only:\n"
                                      "Signature: lookup(name)\n", ("core",)),
            record("b1", "behavior", "pkg/tables.py builds its lookup table once, at import.", ("core",)),
            record("o1", "data", "Declarative metadata other.json; 3 entries."),            # another file: untouched
            record("m1", "behavior", "pkg/core.py reads pkg/data/categories.json lazily.", ("core",)),  # names a file that is not carried
            record("y1", "data", "Model recipe base.yaml sets the learning rate."),         # two files end with it: untouched
            record("g1", "behavior", "Lookups are case-insensitive.", ("core",))]
        found = carried_contracts(contracts, ["pkg/data/categories.json", "pkg/tables.py"], known)
        kept = {item["id"]: item for item in found}
        self.assertEqual(sorted(set(kept) & {"d1", "d2", "d3", "i1", "b1", "o1", "m1", "y1", "g1"}), ["g1", "i1", "m1", "o1", "y1"])
        added = [item for item in found if item["id"].startswith("c-")]
        self.assertEqual([(item["kind"], item["capabilities"]) for item in added], [("data", ["data"]), ("data", ["core"])])
        self.assertEqual(added[0]["statement"],
                         "Carried file pkg/data/categories.json (JSON): it is in every candidate unchanged at this path. "
                         "Use it; do not write it or restate its content. 3 records that described its content field by "
                         "field are left out.")
        self.assertIn("Carried file pkg/tables.py (Python module)", added[1]["statement"])
        self.assertIn("1 record that described its content field by field is left out.", added[1]["statement"])
        # A carried file whose name is an ordinary word takes no record that merely uses the word.
        words = [record("w1", "behavior", "predict() returns integer labels sorted ascending.", ("core",)),
                 record("w2", "data", "Declarative metadata pkg/data/labels: one label per line.")]
        kept = {item["id"] for item in carried_contracts(words, ["pkg/data/labels"], ["pkg/data/labels", "pkg/core.py"])}
        self.assertIn("w1", kept)       # before: dropped, because the path ends with the word "labels"
        self.assertNotIn("w2", kept)    # the record that names the file by its path is the one reduced
        # A carried file whose whole path is a bare word, or reads as a version, is told apart from no
        # sentence: every record stays whole (it is still carried; only its records are not reduced).
        for bare in ("labels", "v1.0"):
            loose = [record("x1", "data", "The table has integer labels in format v1.0."),
                     record("x2", "data", "Declarative metadata " + bare + ": one entry per line.")]
            self.assertEqual({item["id"] for item in carried_contracts(loose, [bare], [bare, "pkg/core.py"])}, {"x1", "x2"})
        # Nothing is carried: every record is the author's as it was.
        self.assertEqual(carried_contracts(contracts, [], known), contracts)
        # A job that carries a file compiles its knowledge through the rule, into a package that validates.
        from unittest.mock import patch
        from nanolize import knowledge
        self.add(**{"data/table.json": TABLE})
        controller = self.controller(carry=["data/table.json"])
        job, config = self.direct_job(controller)
        with patch.object(knowledge, "carried_contracts", wraps=knowledge.carried_contracts) as rule:
            execution._pipeline(config)
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")
        self.assertTrue(rule.called)
        self.assertTrue(all(call.args[1] == ["data/table.json"] and "data/table.json" in call.args[2] for call in rule.call_args_list))

    def test_the_rule_gives_the_same_records_with_each_pattern_compiled_once(self):
        # A project that carried 224 files gave the rule 818 spellings to ask 2,060 records about, each
        # question with a pattern built for it: re keeps the last 512 patterns it compiled, so every question
        # compiled one, and one compilation of the knowledge took a minute and a half. The rule now compiles a
        # pattern once and asks it only of a text the spelling stands in. What it returns is what it returned.
        from unittest.mock import patch
        from nanolize.knowledge import carried_contracts

        def record(identity, kind, statement, capabilities=("data",), **details):
            return {"id": identity, "kind": kind, "status": "observed", "capabilities": list(capabilities),
                    "statement": statement, "evidence_ids": [], "details": {key: list(value) for key, value in details.items()}}

        def table(n):
            return "pkg/data/set%03d/table%03d.json" % (n, n)
        # 130 files that four spellings each name (the path and its three trailing parts), and files that fewer
        # name: two that end alike, one that a file of the original that is not carried ends with, one that
        # reads as no file name, and names with characters a pattern would read as its own.
        carried = [*(table(n) for n in range(130)), "pkg/a/shared.csv", "pkg/b/shared.csv", "docs/notes.txt", "LICENSE",
                   "pkg/da.ta/x[1]+(a).csv", "pkg/weights/model.v2.bin"]
        known = [*carried, "extra/docs/notes.txt", "configs/base.yaml", *("pkg/module%02d.py" % n for n in range(24))]
        sentences = (
            lambda n: record("r%d" % n, "data", "Declarative metadata " + table(n) + ": one entry for each row."),
            lambda n: record("r%d" % n, "data", "Declarative metadata table%03d.json; 12 entries." % n, ("core",)),
            lambda n: record("r%d" % n, "data", "Public resource data.",
                             inputs=["resource_name=set%03d/table%03d.json" % (n, n), "parameter_path=[0]"]),
            lambda n: record("r%d" % n, "data", "The copy xtable%03d.json is written beside it." % n),          # inside a word
            lambda n: record("r%d" % n, "data", "Read ./" + table(n) + " first."),                              # a longer path
            lambda n: record("r%d" % n, "data", "The lines of table%03d.jsonl are records." % n),               # another file
            lambda n: record("r%d" % n, "behavior", "Rows are read once from data/set%03d/table%03d.json." % (n, n),
                             ("data", "core")),
            lambda n: record("r%d" % n, "behavior", "pkg/module03.py reads " + table(n) + " lazily.", ("core",)),
            lambda n: record("r%d" % n, "data", table(n) + " and " + table(n + 1) + " are loaded together."),
            lambda n: record("r%d" % n, "interface", "Original declaration inventory for " + table(n) + ".", ("core",)),
            lambda n: record("r%d" % n, "data", "A file named table%03d.json-backup is ignored." % n))
        contracts = [sentences[index % len(sentences)](n) for index, n in enumerate(range(0, 129, 3))]
        contracts += [
            record("again", "data", "Every row of " + table(0) + " has an id."),              # a second record about one file
            record("s1", "data", "Declarative metadata shared.csv; two columns."),                    # two carried files end so
            record("s2", "data", "Declarative metadata a/shared.csv; two columns."),
            record("n1", "data", "Declarative metadata notes.txt: free text."),                       # a file that stays ends so
            record("n2", "data", "docs/notes.txt lists the releases.", outputs=["One line for each release."]),
            record("n3", "data", "extra/docs/notes.txt lists the plans."),
            record("l1", "data", "LICENSE applies to every file."),
            record("x1", "data", "The table x[1]+(a).csv has one row for each axis."),
            record("x2", "data", "The table x[1]+aa.csv has none."),
            record("w1", "data", "Weights are read from weights/model.v2.bin.", ("core",)),
            record("g1", "behavior", "Lookups are case-insensitive.", ("core",))]
        asked, compiled = set(), []
        real_search, real_compile = re.search, re.compile

        def question(pattern):
            return isinstance(pattern, str) and pattern.startswith(r"(?<![\w./-])")  # of a spelling, not of a file name's form

        def search(pattern, text, *more):
            asked.add(pattern)
            return real_search(pattern, text, *more)

        def compile_(pattern, *more):
            compiled.append(pattern)
            return real_compile(pattern, *more)
        with patch.object(re, "search", search):
            before = rule_before(contracts, carried, known)
        # More spellings than re keeps patterns: where the rule was slow.
        self.assertGreater(sum(map(question, asked)), 512)
        asked.clear()
        with patch.object(re, "search", search), patch.object(re, "compile", compile_):
            found = carried_contracts(contracts, carried, known)
        self.assertEqual(found, before)
        self.assertEqual(json.dumps(found), json.dumps(before))  # byte for byte, the order of every key included
        # The comparison is of something: records that stay whole, records that are left out, records made for them.
        whole = {item["id"] for item in found}
        self.assertEqual({"again", "s2", "n2", "x1", "w1", "r0", "r3", "r6", "r18"} & whole, set())
        self.assertLessEqual({"s1", "n1", "n3", "l1", "x2", "g1", "r9", "r12", "r15", "r21", "r24", "r27", "r30"}, whole)
        made = {item["statement"] for item in found if item["id"].startswith("c-")}
        self.assertIn("Carried file " + table(0) + " (JSON): it is in every candidate unchanged at this path. Use it; do not "
                      "write it or restate its content. 2 records that described its content field by field are left out.", made)
        self.assertTrue(any(text.startswith("Carried file pkg/da.ta/x[1]+(a).csv (CSV)") for text in made))
        # No question builds a pattern any more; a spelling that stands in a text has one, compiled once.
        self.assertFalse(any(map(question, asked)))
        compiled = [pattern for pattern in compiled if question(pattern)]
        self.assertTrue(compiled)
        self.assertEqual(len(compiled), len(set(compiled)))

    def test_a_record_about_a_carried_file_is_reduced_whatever_check_names_it(self):
        # A record that says what a benchmark prints names the file the benchmark reads. While a failed check
        # pointed its author to knowledge records, such a record stayed whole when a check named it. No
        # feedback points to a record any more, and the author reads what the program prints in the original's
        # source: the record is reduced like every other record about the carried file.
        from nanolize.knowledge import build_knowledge, carried_contracts, compile_knowledge
        output = ('Run for one repetition, the benchmark prints "Parsing data.toml 1 times:", a line of 54 hyphens, '
                  "a header row and a line of 11, 12 and 29 hyphens separated by single spaces.")

        def record(identity, kind, statement, **more):
            return {"id": identity, "kind": kind, "status": "reviewed", "capabilities": ["core"], "statement": statement,
                    "evidence_ids": [], "details": {}, **more}
        known = ["benchmark/data.toml", "benchmark/run.py", "core.py"]
        contracts = [record("named", "behavior", output),
                     record("content", "data", "Declarative metadata data.toml: a title, an owner table and two servers."),
                     record("note", "behavior", "benchmark/data.toml is read as UTF-8 text.")]
        found = carried_contracts(contracts, ["benchmark/data.toml"], known)
        self.assertFalse({"named", "content", "note"} & {item["id"] for item in found})
        self.assertIn("3 records that described its content field by field are left out.",
                      next(item["statement"] for item in found if item["id"].startswith("c-")))
        # Through a plan whose check names the record: the same.
        self.add(**{"benchmark/data.toml": b'title = "TOML Example"\n'})
        manifest = {**self.manifest, "carry": ["benchmark/data.toml"]}
        manifest["knowledge"] = build_knowledge(self.manifest, {"schema_version": 1, "contracts": contracts})
        manifest["checks"] = [{**check, "knowledge_ids": ["named"]} if check["name"] == "core-contract" else check
                              for check in manifest["checks"]]
        package = compile_knowledge(capabilities.plan_capabilities(self.root, manifest))
        statements = [item["statement"] for item in package["contracts"]]
        self.assertFalse({item["statement"] for item in contracts} & set(statements))
        self.assertTrue(any(text.startswith("Carried file benchmark/data.toml (TOML)") for text in statements))

    def everything(self, controller, key="everything"):
        """A job of the selection that keeps every capability (the fixture's default leaves ``extra`` out)."""
        with patch.object(controller, "_launch"):
            job = controller.submit({**self.selection(controller), "excluded": []}, key)
        return job, json.loads(self.private(job, "config.json").read_text())

    def unverified_extra(self, body="import extra"):
        """``extra`` gets a check that is no valid test of it (it passes whatever the capability's functions
        do), under a policy that lets such a job go on: a capability no check names at all is refused at Submit."""
        self.manifest = {**self.manifest, "checks": [*self.manifest["checks"], {
            "name": "extra-import", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", body]}]}
        return {"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "strict": False}

    def writes(self, *names):
        """An author that writes the files ``names`` of the fixture, each with what the original does."""
        bodies = {"core.py": fixture.GOOD, "extra.py": "def export(value):\n    return str(value)\n"}
        self.runner.write_text("from pathlib import Path\nimport sys\nroot = Path(sys.argv[1]); sys.stdin.read()\n" + "".join(
            f"(root / {name!r}).write_text({bodies[name]!r})\n" for name in names))

    def test_a_manifest_says_why_a_capability_is_carried_and_only_of_one_that_is(self):
        carried = {**self.manifest, "carry": ["extra.py"],
                   "carried_capabilities": [{"capability": "extra", "reason": "not_importable", "note": " needs the CUDA build "}]}
        plan = capabilities.plan_capabilities(self.root, carried, excluded=[])
        self.assertEqual(plan["manifest"]["carried_capabilities"],
                         [{"capability": "extra", "reason": "not_importable", "note": "needs the CUDA build"}])
        self.assertEqual(capabilities.untested_policy(plan["manifest"]), "keep")  # the default, stated nowhere
        self.assertNotIn("untested_capabilities", plan["manifest"])
        # For a receipt (with the owner's note) and for a delivery (without): what is carried for want of a
        # valid test is named apart from what its owner chose to keep.
        self.assertEqual(capabilities.carried_report(plan, notes=True), {
            "files": 1, "capabilities": plan["manifest"]["carried_capabilities"], "without_valid_test": ["extra"],
            "by_choice": [], "files_without_reason": 0})
        self.assertEqual(capabilities.carried_report(plan)["capabilities"], [{"capability": "extra", "reason": "not_importable"}])
        chosen = capabilities.plan_capabilities(self.root, {
            **carried, "carried_capabilities": [{"capability": "extra", "reason": "owner_choice"}],
            "untested_capabilities": "rewrite"}, excluded=[])
        self.assertEqual((capabilities.carried_report(chosen)["by_choice"], capabilities.carried_report(chosen)["without_valid_test"],
                          capabilities.untested_policy(chosen["manifest"])), (["extra"], [], "rewrite"))
        # A carried file that belongs to no declared capability is the owner's own choice of a file, as before.
        self.add(**{"data/table.json": TABLE})
        both = capabilities.plan_capabilities(self.root, {**carried, "carry": ["extra.py", "data/table.json"]}, excluded=[])
        self.assertEqual((capabilities.carried_report(both)["files"], capabilities.carried_report(both)["files_without_reason"]), (2, 1))
        self.assertIsNone(capabilities.carried_report(capabilities.plan_capabilities(self.root, self.manifest)))
        entry = {"capability": "extra", "reason": "no_valid_test"}
        for declared, carry, message in (
                ([entry], [], "is not carried: 1 of its files are not under carry \\(the first: extra.py\\)"),
                ([{"capability": "app", "reason": "no_valid_test"}], ["extra.py"], "owns no file"),
                ([{"capability": "absent", "reason": "no_valid_test"}], ["extra.py"], "at most once"),
                ([entry, entry], ["extra.py"], "at most once"),
                ([{"capability": "extra", "reason": "because"}], ["extra.py"], "reason is one of"),
                ([{"capability": "extra"}], ["extra.py"], "reason is one of"),
                ([{**entry, "note": "two\nlines"}], ["extra.py"], "note is one line"),
                ([{**entry, "files": ["extra.py"]}], ["extra.py"], "at most once"),
                # An id that is no name is refused like any other entry (before: TypeError, unhashable type).
                ([{**entry, "capability": ["extra"]}], ["extra.py"], "at most once"),
                ([{**entry, "capability": {"id": "extra"}}], ["extra.py"], "at most once"),
                ([{**entry, "capability": None}], ["extra.py"], "at most once"),
                ("extra", ["extra.py"], "must be a list")):
            with self.subTest(declared=declared), self.assertRaisesRegex(ValueError, message):
                capabilities.plan_capabilities(self.root, {**self.manifest, "carry": carry, "carried_capabilities": declared},
                                               excluded=[])
        with self.assertRaisesRegex(ValueError, "untested_capabilities is keep, rewrite or drop"):
            capabilities.plan_capabilities(self.root, {**self.manifest, "untested_capabilities": "skip"})

    def test_the_policy_for_what_cannot_be_verified_has_three_values_and_keeps_by_default(self):
        # The owner's decision: keep (the original's files stay), rewrite (as every job did before the policy),
        # drop (not in this edition), and keep where nothing is written. Before: drop where nothing was written;
        # and before that carry or rewrite, carry by default.
        self.assertEqual((capabilities.UNTESTED, capabilities.UNTESTED_DEFAULT), (("keep", "rewrite", "drop"), "keep"))
        self.assertEqual(capabilities.untested_policy({}), "keep")
        self.assertEqual(capabilities.untested_policy(None), "keep")
        for value in capabilities.UNTESTED:
            with self.subTest(value=value):
                plan = capabilities.plan_capabilities(self.root, {**self.manifest, "untested_capabilities": value})
                self.assertEqual((plan["manifest"]["untested_capabilities"], capabilities.untested_policy(plan["manifest"])),
                                 (value, value))
        # A record of the two days in which keep was spelled carry stays as it was written (a saved plan is
        # recomputed from its manifest and must equal what was saved) and is read as keep.
        before = capabilities.plan_capabilities(self.root, {**self.manifest, "untested_capabilities": "carry"})
        self.assertEqual((before["manifest"]["untested_capabilities"], capabilities.untested_policy(before["manifest"])),
                         ("carry", "keep"))
        self.assertEqual(capabilities.replan(before), {key: value for key, value in before.items()
                                                      if key != "operation_contract_digest"})

    def test_one_table_says_of_every_reason_its_group_and_whether_tests_are_still_designed(self):
        # What pages and results show apart is the group; what a job's test design asks is the second column.
        self.assertEqual(capabilities.REASONS, {
            "owner_choice": ("chosen", True), "kept_by_rule": ("chosen", True),
            # A capability the selected scope needs, which its host keeps as the original's: the owner's, no tests designed.
            "needed_by_scope": ("chosen", False),
            "not_importable": ("environment", False), "original_check_failed": ("environment", False),
            "no_case_on_original": ("environment", False), "skipped_for_missing_package": ("environment", False),
            "cause_not_readable": ("environment", False), "gpu_not_in_time": ("environment", False),
            "check_stopped": ("environment", False),
            "needs_gpu": ("hardware", False), "all_cases_skipped": ("hardware", False), "gpus_beyond_node": ("hardware", False),
            "compiled_code": ("no_valid_test", False), "no_valid_test": ("no_valid_test", False),
            "needed_by_kept": (None, False)})
        self.assertEqual(capabilities.CARRY_REASONS, tuple(capabilities.REASONS))
        self.assertEqual(set(capabilities.WITHOUT_TEST), set(capabilities.REASONS) - {"owner_choice", "kept_by_rule", "needed_by_scope"})
        # Only what follows the policy may be left out: what the environment is to blame for is kept.
        self.assertEqual(capabilities.DROP_REASONS, ("needs_gpu", "all_cases_skipped", "gpus_beyond_node", "compiled_code",
                                                     "no_valid_test"))
        for reason, (group, designs) in capabilities.REASONS.items():
            with self.subTest(reason=reason):
                self.assertEqual(capabilities.designs_tests(reason), designs)
                if reason != "needed_by_kept":
                    self.assertEqual(capabilities.reason_group(reason), group)
                    self.assertIn(group, capabilities.GROUPS)
        # A capability that stays because kept code needs it is in the group of why it could not be verified.
        self.assertEqual([capabilities.reason_group("needed_by_kept", cause) for cause in
                          (None, "needs_gpu", "original_check_failed", "no_valid_test", "owner_choice", "needed_by_kept")],
                         ["no_valid_test", "hardware", "environment", "no_valid_test", "no_valid_test", "no_valid_test"])
        self.assertIsNone(capabilities.reason_group("because"))
        self.assertFalse(capabilities.designs_tests("because"))
        # A manifest may carry with every reason of the table (a job writes the ones its freeze finds), and
        # says the cause only of a capability that kept code needs.
        for reason in capabilities.REASONS:
            with self.subTest(carried=reason):
                entry = {"capability": "extra", "reason": reason, **({"cause": "needs_gpu"} if reason == "needed_by_kept" else {})}
                plan = capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["extra.py"],
                                                                  "carried_capabilities": [entry]}, excluded=[])
                self.assertEqual(plan["manifest"]["carried_capabilities"], [entry])
                self.assertEqual(capabilities.carried_without_test(plan["manifest"]),
                                 set() if reason in ("owner_choice", "kept_by_rule", "needed_by_scope") else {"extra"})
                self.assertEqual(capabilities.carried_undesigned(plan["manifest"]),
                                 set() if reason in ("owner_choice", "kept_by_rule") else {"extra"})
        for entry in ({"capability": "extra", "reason": "no_valid_test", "cause": "needs_gpu"},
                      {"capability": "extra", "reason": "needed_by_kept", "cause": "owner_choice"},
                      {"capability": "extra", "reason": "needed_by_kept", "cause": "needed_by_kept"}):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, "cause belongs to the reason needed_by_kept"):
                capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["extra.py"],
                                                           "carried_capabilities": [entry]}, excluded=[])

    def test_a_capability_the_selected_scope_needs_is_kept_as_the_originals_and_named_for_the_scope(self):
        # A scope check or a trial says that the selection cannot stand without a capability it leaves out (kept code
        # uses it, or a kept check needs it present). Keeping it selected has it rewritten too; its host keeps it as
        # the original's instead, with a reason of its own: no existing one said that.
        entry = {"capability": "extra", "reason": "needed_by_scope", "note": "the core's checks import it"}
        plan = capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["extra.py"],
                                                          "carried_capabilities": [entry]}, excluded=[])
        self.assertEqual(plan["manifest"]["carried_capabilities"], [entry])
        self.assertIn("extra", capabilities.wholly_carried(plan))
        # Not carried for want of a valid test, and no test is designed for it: it is the owner's scope.
        self.assertEqual((capabilities.carried_without_test(plan["manifest"]), capabilities.carried_undesigned(plan["manifest"])),
                         (set(), {"extra"}))
        self.assertEqual((capabilities.designs_tests("needed_by_scope"), capabilities.reason_group("needed_by_scope")), (False, "chosen"))
        # A receipt names it apart from the paths its owner named and from what nothing could test.
        self.assertEqual(capabilities.carried_report(plan, notes=True), {
            "files": 1, "capabilities": [entry], "without_valid_test": [], "by_choice": [], "for_scope": ["extra"],
            "files_without_reason": 0})
        self.assertEqual(capabilities.file_reasons(plan), {"extra.py": "needed_by_scope"})
        # Where there is none, the receipt is what it was: no key of it.
        chosen = capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["extra.py"], "carried_capabilities": [
            {"capability": "extra", "reason": "owner_choice"}]}, excluded=[])
        self.assertNotIn("for_scope", capabilities.carried_report(chosen))
        # A reason the table has not is refused, and the sentence names the new one among the reasons.
        with self.assertRaisesRegex(ValueError, "reason is one of owner_choice, kept_by_rule, needed_by_scope, not_importable"):
            capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["extra.py"], "carried_capabilities": [
                {"capability": "extra", "reason": "needed_by_selection"}]}, excluded=[])
        # Its cause is needed_by_kept's alone, as before.
        with self.assertRaisesRegex(ValueError, "cause belongs to the reason needed_by_kept"):
            capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["extra.py"], "carried_capabilities": [
                {**entry, "cause": "needs_gpu"}]}, excluded=[])
        # The capabilities exempt from needing a check or a valid test of their own: wholly carried, with exactly this
        # reason, and selected. Not one by the owner's choice, not one whose files are not carried in this plan (an
        # author would write them), not one the selection leaves out.
        self.assertEqual(capabilities.carried_for_scope(plan), {"extra"})
        self.assertEqual(capabilities.carried_for_scope(chosen), set())
        self.assertEqual(capabilities.carried_for_scope({**plan, "manifest": {**plan["manifest"], "carry": []}}), set())
        self.assertEqual(capabilities.carried_for_scope({**plan, "selection": {**plan["selection"], "kept": ["app", "core"]}}), set())
        # A public view keeps the list, held to the capability ids it knows.
        from nanolize import public_view
        shown = public_view._carried_reasons({"selected": capabilities.carried_report(plan)}, {"extra", "core", "app"}, {"extra.py"})
        self.assertEqual(shown["selected"]["for_scope"], ["extra"])

    def test_a_manifest_names_what_its_host_left_out_because_it_cannot_be_verified_here(self):
        # With the policy drop a host leaves such a capability out of the selection before the review. Before,
        # nothing told it from a capability the user deselected.
        entry = {"capability": "extra", "reason": "all_cases_skipped", "note": " every case needs CUDA "}
        manifest = {**self.manifest, "dropped_capabilities": [entry]}
        plan = capabilities.plan_capabilities(self.root, manifest)  # the fixture's default selection leaves extra out
        self.assertNotIn("extra", plan["selection"]["kept"])
        self.assertEqual(plan["manifest"]["dropped_capabilities"],
                         [{"capability": "extra", "reason": "all_cases_skipped", "note": "every case needs CUDA"}])
        extra = next(node for node in plan["capabilities"] if node["id"] == "extra")
        listed = {"capability": "extra", "reason": "all_cases_skipped", "group": "hardware", "when": "before_submit",
                  "files": 1, "tokens": extra["own_tokens"]}
        self.assertEqual((plan["dropped_capabilities"], capabilities.dropped_report(plan)), ([listed], [listed]))
        self.assertEqual(capabilities.dropped_report(plan, notes=True), [{**listed, "note": "every case needs CUDA"}])
        self.assertEqual(capabilities.replan(plan), {key: value for key, value in plan.items()
                                                    if key != "operation_contract_digest"})  # a saved plan equals its recomputation
        # The selection is the user's: a capability the review ticks again is in this edition and is not listed.
        kept = capabilities.plan_capabilities(self.root, manifest, excluded=[])
        self.assertIn("extra", kept["selection"]["kept"])
        self.assertEqual(kept["dropped_capabilities"], [])
        # But not in silence: the manifest's entry and the selection disagree, and whoever shows the selection
        # is given the capabilities to say so (a review's receipt, a job's first events).
        self.assertEqual((capabilities.listed_but_selected(kept), capabilities.listed_but_selected(plan)), (["extra"], []))
        self.assertIn("lists 1 capability as not in this edition (dropped_capabilities) that this selection keeps: extra. "
                      "Listed as not in this edition but selected: it stays in the selection",
                      capabilities.listed_selected_said(["extra"]))
        self.assertIn("keeps: a, b, c, d, e and 2 more. Listed as not in this edition but selected: each stays",
                      capabilities.listed_selected_said(list("abcdefg")))
        # "All features" is every capability of this edition: neither preset selects a listed capability, for
        # the planner, the review's own selection and a Submit without a choice alike (the page leaves the same
        # ones unticked). Before, the preset "all" selected it on the server, and only the page left it out.
        self.assertEqual([capabilities.scope_preset_choices(plan["manifest"], preset)["excluded"] for preset in ("all", "core")],
                         [["extra"], ["extra"]])
        everything = capabilities.plan_capabilities(self.root, manifest, scope_preset="all")
        self.assertNotIn("extra", everything["selection"]["kept"])
        self.assertEqual(capabilities.dropped_report(everything), [listed])
        self.assertEqual(capabilities.scope_preset_choices(self.manifest, "all")["excluded"], [])  # a manifest that lists none
        # Unless a pin selects it, or a required capability needs it: then it stays, and is said.
        self.assertEqual(capabilities.scope_preset_choices(plan["manifest"], "all", ["extra"])["excluded"], [])
        pinned = capabilities.plan_capabilities(self.root, manifest, locked=["extra"], scope_preset="all")
        self.assertEqual(capabilities.listed_but_selected(pinned), ["extra"])
        needing = json.loads(json.dumps(manifest))
        next(node for node in needing["capabilities"] if node["id"] == "core")["depends_on"] = ["extra"]
        needed = capabilities.plan_capabilities(self.root, needing, scope_preset="all")
        self.assertEqual((capabilities.listed_but_selected(needed), capabilities.dropped_report(needed)), (["extra"], []))
        # Only what the capability alone owns is gone: a file that a selected capability owns too stays.
        self.add(**{"shared.py": b"TABLE = {}\n"})
        nodes = json.loads(json.dumps(self.manifest["capabilities"]))
        for node in nodes:
            if node["id"] in ("core", "extra"):
                node["paths"] = [*node["paths"], "shared.py"]
        shared = capabilities.plan_capabilities(self.root, {**manifest, "capabilities": nodes})
        self.assertEqual([(entry["files"], entry["tokens"]) for entry in shared["dropped_capabilities"]],
                         [(1, listed["tokens"])])
        # A plan of a manifest that names none has no such key, like every plan saved before.
        self.assertNotIn("dropped_capabilities", capabilities.plan_capabilities(self.root, self.manifest))
        self.assertEqual(capabilities.dropped_report(capabilities.plan_capabilities(self.root, self.manifest)), [])
        for declared, more, message in (
                ([{**entry, "reason": "not_importable"}], {}, "is kept, not dropped"),  # the environment's: always kept
                ([{**entry, "reason": "owner_choice"}], {}, "reason is one of"),
                ([{"capability": "extra"}], {}, "reason is one of"),
                ([{**entry, "capability": "core"}], {}, "is required: every selection keeps it"),
                ([{**entry, "capability": "absent"}], {}, "at most once"),
                ([entry, entry], {}, "at most once"),
                ([{**entry, "capability": ["extra"]}], {}, "at most once"),
                ([{**entry, "files": ["extra.py"]}], {}, "at most once"),
                ([{**entry, "note": "two\nlines"}], {}, "note is one line"),
                ("extra", {}, "must be a list"),
                ([entry], {"carry": ["extra.py"], "carried_capabilities": [{"capability": "extra", "reason": "needs_gpu"}]},
                 "carried_capabilities names too"),
                # A path its owner keeps is never left out, declared or not: the selection would take its carried
                # file out of the edition with the capability.
                ([entry], {"carry": ["extra.py"]}, "a file of which carry names \\(extra.py\\): a path under carry is never dropped")):
            with self.subTest(declared=declared), self.assertRaisesRegex(ValueError, message):
                capabilities.plan_capabilities(self.root, {**self.manifest, **more, "dropped_capabilities": declared})

    def test_a_capability_carried_for_want_of_a_test_is_delivered_as_the_originals_and_named_as_such(self):
        policy = self.unverified_extra()
        self.manifest = {**self.manifest, "carry": ["extra.py"],
                         "carried_capabilities": [{"capability": "extra", "reason": "needs_gpu", "note": "no card in the queue"}]}
        self.writes("core.py")
        controller = self.controller(check_validation=policy)
        job, config = self.everything(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual((self.private(job, "worktree") / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())
        said = [event for event in result["events"] if "untested_capabilities_carried" in (event.get("codes") or [])]
        self.assertEqual([event["codes"] for event in said], [["untested_capabilities_carried"]])
        self.assertEqual(said[0]["message"], "1 selected capability without a valid test is carried unchanged (extra): no "
                         "author writes it, and the delivery lists it as carried, not verified by a valid test.")
        delivered = result["result"]
        self.assertEqual(delivered["untested_capabilities"], {"policy": "keep", "carried": ["extra"], "rewritten": [],
                                                              "by_cause": {"hardware": ["extra"]}})  # by its declared reason
        extra = len(code_size._tokenizer().encode_ordinary((self.root / "extra.py").read_text()))
        self.assertEqual({key: value for key, value in delivered["carried_files"].items() if key not in ("bytes", "import_probe")}, {
            "files": 1, "capabilities": [{"capability": "extra", "reason": "needs_gpu"}],  # no note in a public record
            "without_valid_test": ["extra"], "by_choice": [], "files_without_reason": 0,
            "by_reason": {"needs_gpu": {"files": 1, "tokens": extra}}})
        # The carried module still imports beside what the author wrote: probed once, on the delivered candidate.
        from nanolize import check_trial
        self.assertEqual(delivered["carried_files"]["import_probe"], {
            "status": "passed", "modules": 1, "imported": 1, "not_imported": 0, "not_probed": 0, "guards": check_trial.GUARDS})
        self.assertEqual(json.loads(self.private(job, "carried-imports.json").read_text())["not_imported"], [])
        self.assertFalse([event for event in result["events"] if "carried_modules_not_importable" in (event.get("codes") or [])])

    def test_a_delivery_whose_only_remark_is_kept_code_succeeds(self):
        # The owner's decision: kept code is no gap, whatever it is kept for. Before, a carried capability
        # without a valid test left the obligation ledger incomplete, and every such delivery ended "with
        # gaps" and was not pushed, for code that is its owner's own original.
        installation = [
            {"name": "install-local-module", "argv": ["{python}", "-I", "-c",
             "import shutil,sysconfig; from pathlib import Path; "
             "shutil.copy2(Path('{repo}')/'core.py', Path(sysconfig.get_path('purelib'))/'core.py')"]},
            {"name": "exercise-installed-module", "argv": ["{python}", "-I", "-c",
             "import core; assert core.read({'x':False},'x',9) is False"],
             "runtime": {"python": True, "modules": ["core"], "allowed_roots": ["{environment}"]}}]
        policy = self.unverified_extra()  # extra's check passes whatever its functions do
        self.writes("core.py")
        for number, (reason, body) in enumerate((("needs_gpu", "import extra"), ("not_importable", "raise SystemExit(3)"))):
            with self.subTest(reason=reason):
                # The second: extra's own check fails on the original, in this test environment.
                checks = [check if check["name"] != "extra-import" else {**check, "argv": [sys.executable, "-B", "-c", body]}
                          for check in self.manifest["checks"]]
                self.manifest = {**self.manifest, "checks": checks, "carry": ["extra.py"],
                                 "carried_capabilities": [{"capability": "extra", "reason": reason}]}
                self.state = self.base / ("state-kept-%d" % number)
                controller = self.controller(check_validation=policy, installation_checks=installation)
                job, config = self.everything(controller)
                execution._pipeline(config)
                result = controller.status(job["job_id"])
                self.assertEqual(result["status"], "succeeded", self.explain(result))
                self.assertTrue(result["result"]["obligations_complete"])
                self.assertEqual(result["result"]["untested_capabilities"]["carried"], ["extra"])  # listed all the same
                verification = json.loads(self.private(job, "verification.json").read_text())
                ledger = verification["obligation_ledger"]
                states = {record["capability"]: (record["status"], record["required"]) for record in ledger["records"]}
                self.assertEqual((states["extra"], states["core"], states["app"]),
                                 (("carried", False), ("verified", True), ("verified", True)))
                self.assertEqual((ledger["summary"]["carried"], ledger["summary"]["complete"], verification["status"]),
                                 (1, True, "checks_passed"))
                if number:
                    # The check the original fails is a check of kept code alone: the comparison says of the
                    # capability that it is carried, not unverified, and the baseline is ready for what authors write.
                    from nanolize.job_tools import acceptance
                    plan = json.loads(self.private(job, "plan.json").read_text())
                    baseline = json.loads(self.private(job, "baseline-result.json").read_text())
                    self.assertEqual({item["id"]: item["status"] for item in verification["capability_results"]}["extra"], "carried")
                    self.assertEqual((baseline["verification_status"], acceptance.baseline_ready(plan, baseline)), ("unverified", True))
                    self.assertEqual(acceptance.kept_code(plan), {"extra"})
                    # The same check of a capability an author writes leaves the baseline unready, as before.
                    self.assertFalse(acceptance.baseline_ready({**plan, "manifest": {**plan["manifest"], "carry": []}}, baseline))

    def test_a_capability_whose_every_file_is_carried_is_carried_whether_or_not_the_manifest_says_why(self):
        # A manifest as every manifest before carried_capabilities was: carry names every file of extra, and
        # nothing says why. Before, the declaration decided, so the seal and the result said that extra was
        # "rewritten all the same", of a capability no author may write a file of.
        from nanolize.job_tools import freeze
        missing = {"leaf_coverage": {"missing": ["extra"]}}
        plan = capabilities.plan_capabilities(self.root, {**self.manifest, "carry": ["extra.py"]}, excluded=[])
        self.assertNotIn("carried_capabilities", plan["manifest"])
        self.assertEqual(freeze.untested_capabilities(plan, missing), {"policy": "keep", "carried": ["extra"], "rewritten": []})
        # A job says the same at its seal and in what it delivers.
        policy = self.unverified_extra()
        self.manifest = {**self.manifest, "carry": ["extra.py"]}
        self.writes("core.py")
        controller = self.controller(check_validation=policy)
        job, config = self.everything(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual([code for event in result["events"] for code in event.get("codes") or [] if code.startswith("untested_")],
                         ["untested_capabilities_carried"])
        self.assertEqual(result["result"]["untested_capabilities"], {"policy": "keep", "carried": ["extra"], "rewritten": []})
        # The reason stays the manifest's to give: without one the result counts the carried file and names no reason.
        carried = result["result"]["carried_files"]
        self.assertEqual((carried["files"], "capabilities" in carried, "without_valid_test" in carried), (1, False, False))
        # A capability of which an author still writes a file is rewritten, whatever else of it is carried.
        self.add(**{"more/part.py": b"PART = 1\n"})
        wider = json.loads(json.dumps({**self.manifest, "carry": []}))
        next(node for node in wider["capabilities"] if node["id"] == "extra")["paths"] = ["extra.py", "more"]
        plan = capabilities.plan_capabilities(self.root, {**wider, "carry": ["extra.py"]}, excluded=[])
        self.assertEqual(freeze.untested_capabilities(plan, missing), {"policy": "keep", "carried": [], "rewritten": ["extra"]})

    def test_a_carried_module_that_no_longer_imports_beside_the_rewritten_code_is_an_event_and_named_in_the_record(self):
        # The carried code is the original's and uses a name of a capability that an author rewrote. No check
        # of the job runs the two together (the carried capability has no valid test): before, nothing said it.
        (self.root / "core.py").write_text((self.root / "core.py").read_text() + "\ndef helper():\n    return 1\n")
        self.add(**{"extra.py": b"from core import helper\n\ndef export(value):\n    return str(value)\n"})
        policy = self.unverified_extra("pass")
        self.manifest = {**self.manifest, "carry": ["extra.py"],
                         "carried_capabilities": [{"capability": "extra", "reason": "no_valid_test"}]}
        self.writes("core.py")  # the author's core.py has read and no helper
        controller = self.controller(check_validation=policy)
        job, config = self.everything(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        probe = result["result"]["carried_files"]["import_probe"]
        self.assertEqual({key: probe[key] for key in ("status", "modules", "imported", "not_imported", "capabilities")},
                         {"status": "failed", "modules": 1, "imported": 0, "not_imported": 1, "capabilities": ["extra"]})
        self.assertIn("not a name that is still there and behaves differently", probe["guards"])
        said = [event["message"] for event in result["events"] if event.get("codes") == ["carried_modules_not_importable"]]
        self.assertEqual(len(said), 1, result["events"])
        self.assertTrue(said[0].startswith("1 carried module does not import in the delivered candidate (of extra): it imports "
                                           "in the original, here, with the same interpreter and environment, so "), said[0])
        self.assertNotIn("helper", said[0])  # the record names the module and what its import said; the event counts
        kept = json.loads(self.private(job, "carried-imports.json").read_text())["not_imported"]
        self.assertEqual([(entry["module"], entry["capability"], entry["error"]) for entry in kept], [("extra", "extra", "ImportError")])
        self.assertIn("helper", kept[0]["message"])
        # The same is read from the source, without importing anything: the result names the kept file, the
        # rewritten file and the name, and one event says it. (That it is a gap of the delivery by itself is
        # shown where nothing else is one: test_a_join_that_stays_broken_is_a_gap_of_a_fixed_jobs_delivery...)
        read = result["result"]["carried_joins"]
        self.assertEqual({key: read[key] for key in ("checked_files", "imports", "missing", "missing_total", "repaired", "status")},
                         {"checked_files": 1, "imports": 1, "missing_total": 1, "repaired": 0, "status": "failed",
                          "missing": [{"carried_file": "extra.py", "imports_from": "core.py", "name": "helper"}]})
        self.assertIn("byte-identical; names checked", read["guards"])
        said = [event["message"] for event in result["events"] if event.get("codes") == ["carried_joins_checked"]]
        self.assertEqual(len(said), 1, result["events"])
        self.assertTrue(said[0].startswith("The names that 1 kept Python file import from rewritten modules were read in "
                                           "the delivered candidate's source (nothing was imported or run). Of the 1 that "
                                           "could be decided, 1 is missing, so the kept code that imports it fails where "
                                           "it is imported"), said[0])

    def test_a_carried_module_that_never_imported_on_the_original_is_not_held_against_the_rewritten_code(self):
        # The case carrying is for: extra is carried BECAUSE it does not import here (its module needs a
        # distribution this machine has not). Before, the probe imported it in the candidate and nowhere else,
        # so every such job said "failed" and that the rewritten code no longer has a name the carried code
        # uses: also of the unchanged original tree, in which nothing was rewritten.
        from nanolize import check_trial
        self.add(**{"extra.py": b"import a_distribution_this_machine_has_not\n\ndef export(value):\n    return str(value)\n"})
        policy = self.unverified_extra("pass")
        self.manifest = {**self.manifest, "carry": ["extra.py"],
                         "carried_capabilities": [{"capability": "extra", "reason": "not_importable"}]}
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=[])
        found = check_trial.carried_imports(plan, self.root, repository=self.root)  # the "candidate" is the original
        self.assertEqual({key: found[key] for key in ("status", "modules", "imported", "not_imported", "not_compared", "not_probed")},
                         {"status": "passed", "modules": 1, "imported": 0, "not_imported": [], "not_compared": [], "not_probed": 0})
        self.assertEqual([(entry["module"], entry["capability"], entry["missing"], entry["original"]["missing"])
                          for entry in found["not_imported_on_original"]],
                         [("extra", "extra", "a_distribution_this_machine_has_not", "a_distribution_this_machine_has_not")])
        # A job: no event blames the rewrite, the result counts the module apart, the record names it.
        self.writes("core.py")
        controller = self.controller(check_validation=policy)
        job, config = self.everything(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertFalse([event for event in result["events"] if "carried_modules_not_importable" in (event.get("codes") or [])])
        self.assertEqual(result["result"]["carried_files"]["import_probe"], {
            "status": "passed", "modules": 1, "imported": 0, "not_imported": 0, "not_imported_on_original": 1,
            "not_probed": 0, "guards": check_trial.GUARDS})
        kept = json.loads(self.private(job, "carried-imports.json").read_text())
        self.assertEqual((kept["not_imported"], [entry["module"] for entry in kept["not_imported_on_original"]]), ([], ["extra"]))
        # Its joins are read all the same: it takes no name from the rewritten code, and the result says so.
        read = result["result"]["carried_joins"]
        self.assertEqual((read["checked_files"], read["imports"], read["missing"], read["status"]), (1, 0, [], "passed"))

    def test_a_kept_module_that_does_not_import_here_is_still_held_against_the_rewritten_code_by_its_names(self):
        # The owner's case: a backend for hardware this machine has not. Its vendor package is absent, so the
        # import probe sets the module aside on both sides and says nothing of the candidate. What the module
        # takes from the rewritten code is read from its source: the missing name is found, and is a gap.
        (self.root / "core.py").write_text((self.root / "core.py").read_text() + "\ndef helper():\n    return 1\n")
        self.add(**{"extra.py": b"import a_distribution_this_machine_has_not\nfrom core import helper\n\n"
                                b"def export(value):\n    return str(value)\n"})
        policy = self.unverified_extra("pass")
        self.manifest = {**self.manifest, "carry": ["extra.py"],
                         "carried_capabilities": [{"capability": "extra", "reason": "not_importable"}]}
        self.writes("core.py")  # the author's core.py has read and no helper
        controller = self.controller(check_validation=policy)
        job, config = self.everything(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        probe = result["result"]["carried_files"]["import_probe"]
        self.assertEqual((probe["status"], probe["not_imported"], probe["not_imported_on_original"]), ("passed", 0, 1))
        read = result["result"]["carried_joins"]
        self.assertEqual((read["status"], read["missing"]),
                         ("failed", [{"carried_file": "extra.py", "imports_from": "core.py", "name": "helper"}]))
        self.assertEqual(len([event for event in result["events"] if event.get("codes") == ["carried_joins_checked"]]), 1)

    def joined(self, has):
        """A fixed job of a mixed leaf, delivered: ``extra`` has a file an author writes (with a real check) and a
        backend the job keeps, which imports ``helper`` from core; ``has``: whether the author's core.py has it.
        Installation checks pass and a remote is authorized, so that nothing else is a gap. Returns the job's
        status record and the refs the remote holds."""
        import subprocess
        from test_execution_installation import ExecutionInstallationTests
        remote = self.base / "remote.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
        self.git("remote", "add", "nanolize", str(remote))
        helper, extra = "\ndef helper():\n    return 1\n", "def export(value):\n    return str(value)\n"
        (self.root / "core.py").write_text((self.root / "core.py").read_text() + helper)
        self.add(**{"extra.py": extra.encode(), "backend.py": b"from core import helper\n\ndef go():\n    return helper()\n",
                    "native/op.c": b"int op(void) { return 1; }\n",
                    "setup.py": b"from setuptools import Extension, setup\nsetup(ext_modules=[Extension('op', ['native/op.c'], "
                                b"extra_compile_args=['-O3', '-DFAST'])])\n"})
        manifest = json.loads(json.dumps(self.manifest))
        next(node for node in manifest["capabilities"] if node["id"] == "extra")["paths"] = ["extra.py", "backend.py", "native"]
        next(node for node in manifest["capabilities"] if node["id"] == "core")["paths"] = ["core.py", "setup.py"]
        manifest["checks"] = [*manifest["checks"], {"name": "extra-export", "capabilities": ["extra"], "argv": [
            sys.executable, "-B", "-c", "import extra; assert extra.export(3) == '3'"]}]
        manifest["carry"] = ["backend.py", "native/op.c"]
        self.manifest = manifest
        body = fixture.GOOD + (helper if has else "")
        self.runner.write_text("from pathlib import Path\nimport sys\nroot = Path(sys.argv[1]); sys.stdin.read()\n"
                               f"(root / 'core.py').write_text({body!r})\n(root / 'extra.py').write_text({extra!r})\n"
                               "(root / 'setup.py').write_text(\"from setuptools import Extension, setup\\n"
                               "setup(ext_modules=[Extension('op', ['native/op.c'], extra_compile_args=['-O2'])])\\n\")\n")
        controller = self.controller(publish_remote="nanolize",
                                     installation_checks=ExecutionInstallationTests.installation_checks(self))
        job, config = self.everything(controller)
        execution._pipeline(config)
        refs = subprocess.check_output(["git", "--git-dir", str(remote), "for-each-ref", "--format=%(refname)"], text=True).splitlines()
        return controller.status(job["job_id"]), refs

    def test_a_join_that_stays_broken_is_a_gap_of_a_fixed_jobs_delivery_and_nothing_is_pushed(self):
        # Review finding 1. A fixed job decides its status from what its pipeline observed: the checks, the
        # installation and the rest all passed, so a delivery whose kept backend cannot be imported ended
        # succeeded and was pushed, while its own event said "the delivery says so as a gap".
        result, refs = self.joined(has=False)
        delivered = result["result"]
        self.assertEqual((result["status"], delivered["publication_status"], refs),
                         ("completed_with_gaps", "blocked_verification_gaps", []), self.explain(result))
        self.assertTrue(delivered["summary"].endswith("One of the gaps: names that kept files import from rewritten code are "
                                                      "missing in the delivered code: 1 (in 1 kept file)."), delivered["summary"])
        self.assertEqual((delivered["carried_joins"]["status"], delivered["carried_joins"]["missing"]),
                         ("failed", [{"carried_file": "backend.py", "imports_from": "core.py", "name": "helper"}]))
        said, = [event["message"] for event in result["events"] if event.get("codes") == ["carried_joins_checked"]]
        self.assertIn("Of the 1 that could be decided, 1 is missing", said)
        self.assertIn("the delivery says so as a gap", said)
        # What a job that keeps a source a compiler reads says of the build definitions (review finding 6: no
        # job test read it): the original's setup.py sets -O3 and a define, the author's -O2.
        options = delivered["carried_joins"]["compile_options"]
        self.assertEqual((options["status"], options["only_in_original"], options["only_in_delivery"]),
                         ("differ", ["-DFAST", "-O3"], ["-O2"]))
        self.assertIn("The compile options in the build definitions differ from the original's (2 only in the original, 1 only "
                      "in the delivery)", said)

    def test_a_fixed_job_whose_joins_hold_succeeds_and_is_pushed(self):
        # The control: the same job with the name in place has nothing else against it.
        result, refs = self.joined(has=True)
        self.assertEqual((result["status"], result["result"]["publication_status"], len(refs)),
                         ("succeeded", "published", 1), self.explain(result))
        read = result["result"]["carried_joins"]
        self.assertEqual((read["status"], read["imports"], read["undecided"], read["missing"]), ("passed", 1, 0, []))

    def test_a_fixed_jobs_delivery_carries_what_the_stop_rule_suggests(self):
        # Review finding 6: the call that puts the stop rule's suggestions into a fixed job's result was pinned
        # by no test (the rule's own tests called it themselves). What the rule finds is given here; the
        # delivery is the job's own.
        from nanolize.job_tools import suggest
        entry = {"capability": "core", "paths": ["core.py"], "why": "performance_still_failed", "criteria": ["perf-1"]}
        self.writes("core.py")
        controller = self.controller()
        job, config = self.direct_job(controller)
        with patch.object(suggest, "performance", return_value=[entry]):
            execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["result"]["carry_suggestions"], [entry], self.explain(result))
        said, = [event["message"] for event in result["events"] if event.get("codes") == ["carry_suggested"]]
        self.assertIn("add to the entry line: carry=core.py.", said)

    def many_carried(self):
        """The original with a carried capability ``pkg`` of a package and 30 modules (31 modules of one
        interpreter and environment), of which ``pkg.m25`` uses a name of core.py: (its plan, a candidate's
        tree made of the original's files)."""
        import shutil
        (self.root / "core.py").write_text((self.root / "core.py").read_text() + "\ndef helper():\n    return 1\n")
        names = ["pkg/m%02d.py" % index for index in range(30)]
        self.add(**{"pkg/__init__.py": b"", **{name: b"X = 1\n" for name in names}, "pkg/m25.py": b"from core import helper\n"})
        manifest = json.loads(json.dumps(self.manifest))
        manifest["capabilities"].append({"id": "pkg", "label": "Pkg", "parent": "app", "paths": ["pkg"]})
        manifest.update(carry=sorted([*names, "pkg/__init__.py"]),
                        carried_capabilities=[{"capability": "pkg", "reason": "no_valid_test"}])
        candidate = self.base / "candidate"
        shutil.copytree(self.root, candidate, ignore=shutil.ignore_patterns(".git"))
        return capabilities.plan_capabilities(self.root, manifest, excluded=[]), candidate

    def test_every_carried_module_is_probed_and_a_probe_of_some_is_no_pass(self):
        # Before: a probe imported the first 20 modules of each interpreter and environment and said passed.
        # Of 31 carried modules the 25th was broken: status passed, not_probed 11, no event.
        from nanolize import check_trial
        plan, candidate = self.many_carried()
        whole = check_trial.carried_imports(plan, candidate)
        self.assertEqual({key: whole[key] for key in ("status", "modules", "imported", "not_imported", "not_probed")},
                         {"status": "passed", "modules": 31, "imported": 31, "not_imported": [], "not_probed": 0})
        (candidate / "core.py").write_text(fixture.GOOD)  # as an author wrote it: no helper
        broken = check_trial.carried_imports(plan, candidate, repository=self.root)
        self.assertEqual({key: broken[key] for key in ("status", "modules", "imported", "not_probed")},
                         {"status": "failed", "modules": 31, "imported": 30, "not_probed": 0})
        self.assertEqual([(entry["module"], entry["capability"], entry["error"]) for entry in broken["not_imported"]],
                         [("pkg.m25", "pkg", "ImportError")])
        # Without the original to hold it against, a module that does not import is neither a failure nor a pass.
        alone = check_trial.carried_imports(plan, candidate)
        self.assertEqual((alone["status"], alone["not_imported"], [entry["module"] for entry in alone["not_compared"]]),
                         ("partial", [], ["pkg.m25"]))
        # A probe that does not get to its answer leaves its modules not probed, and that is partial: here a
        # module of the first 20 ends its interpreter, and the other 11 import.
        (candidate / "core.py").write_bytes((self.root / "core.py").read_bytes())
        (candidate / "pkg" / "m05.py").write_text("import os\nos._exit(3)\n")
        partial = check_trial.carried_imports(plan, candidate)
        self.assertEqual({key: partial[key] for key in ("status", "modules", "imported", "not_imported", "not_probed")},
                         {"status": "partial", "modules": 31, "imported": 11, "not_imported": [], "not_probed": 20})
        # When the time is over before a probe began, nothing was tried.
        late = check_trial.carried_imports(plan, candidate, seconds=0)
        self.assertEqual((late["status"], late["imported"], late["not_probed"]), ("not_tried", 0, 31))

    def test_with_the_policy_rewrite_a_capability_found_untested_is_rewritten_and_the_job_says_so_loudly(self):
        # Before the policy: a capability no check verifies was rewritten like any other, and only a gap of the
        # delivery said that something was unverified. In one job 6 of 8 capabilities were rewritten so. A
        # job now keeps or leaves out such a capability before its seal (tests/test_untested_settle.py), and
        # rewrites it only where its owner asks for that.
        validation = self.unverified_extra()
        self.writes("core.py", "extra.py")
        for policy, words in (("rewrite", "The manifest asks for that (untested_capabilities: rewrite)."),):
            with self.subTest(policy=policy):
                self.manifest = {**{key: value for key, value in self.manifest.items() if key != "untested_capabilities"},
                                 **({"untested_capabilities": policy} if policy else {})}
                self.state = self.base / ("state-" + str(policy))
                controller = self.controller(check_validation=validation)
                job, config = self.everything(controller)
                execution._pipeline(config)
                result = controller.status(job["job_id"])
                self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
                said = [event for event in result["events"] if "untested_capabilities_rewritten" in (event.get("codes") or [])]
                self.assertEqual(len(said), 1, result["events"])
                self.assertTrue(said[0]["message"].startswith(
                    "1 selected capability without a valid test is rewritten all the same (extra): no check of this job "
                    "fails when what an author writes for it is wrong, and the delivery lists it as rewritten without a "
                    "valid test. " + words), said[0]["message"])
                self.assertEqual(result["result"]["untested_capabilities"],
                                 {"policy": policy, "carried": [], "rewritten": ["extra"]})
        # A job whose every selected capability has a check says nothing, and its result has no such entry.
        self.state = self.base / "state-covered"
        self.write_runner()
        controller = self.controller(check_validation=validation)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertNotIn("untested_capabilities", result["result"])
        self.assertNotIn("repository_size", result["result"])  # nothing is carried: the job's figure is the repository's
        self.assertFalse([event for event in result["events"] if "untested" in str(event.get("codes"))])

    def test_a_delivery_says_in_counts_what_the_trial_before_the_review_found(self):
        # The trial's record names modules, checks and what tests printed; a delivery's result is public. Before,
        # the result said nothing of the trial, and only the review's receipt, which no report keeps, did.
        from nanolize import check_trial
        folder = self.state / "trials" / "t1"  # the controller's state: where a trial with state_root keeps its record
        folder.mkdir(parents=True)
        summary = {"items": 9, "passed": 5, "failed": 3, "not_tried": 1, "modules_not_imported": [{"module": "pkg.cuda"}],
                   "modules_not_imported_count": 2, "missing_modules": ["torch"],
                   "checks_failed_for_missing_module": ["gpu-suite"], "checks_failed_for_missing_module_count": 1,
                   "skipped_cases": {"cases": 27, "checks": 5, "reasons": [{"reason": "CUDA is not available", "cases": 27}]}}

        def record(**more):
            return {"operation": "check_trial", "trial_id": "t1", "created_at": "2026-11-25T10:00:00+00:00",
                    "status": "partial", "repository": str(self.root.resolve()), "git_head": self.original_head,
                    "where": {"kind": "slurm"}, "summary": summary, "items": [{"name": "gpu-suite", "output_tail": ["secret"]}],
                    "gpu_less_batch": {"status": "refused", "message": "this partition takes jobs that ask for GPUs only"},
                    **more}
        controller = self.controller(check_validation=False)
        reviewed = controller.plan["manifest_sha256"]
        (folder / "trial.json").write_text(json.dumps(record(manifest_sha256=reviewed)))
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["result"]["trial"], {
            "status": "partial", "where": "slurm", "items": 9, "passed": 5, "failed": 3, "not_tried": 1,
            "modules_not_imported": 2, "checks_failed_for_missing_module": 1, "skipped_cases": 27, "gpu_less_batch": "refused"})
        for word in ("torch", "pkg.cuda", "gpu-suite", "CUDA", "GPUs only", "secret"):  # counts, and no name or reason
            self.assertNotIn(word, json.dumps(result["result"]))
        # A trial that was skipped says so; an older record without the count is counted by its list; a trial of
        # another commit is no trial of this job.
        found = check_trial.latest(self.state, self.root.resolve(), self.original_head)
        skipped = check_trial.counts({**found, "status": "skipped", "gpu_less_batch": None, "summary": {
            "items": 4, "passed": 0, "failed": 0, "not_tried": 4, "checks_failed_for_missing_module": ["a", "b"]}})
        self.assertEqual(skipped, {"status": "skipped", "where": "slurm", "items": 4, "passed": 0, "failed": 0, "not_tried": 4,
                                   "modules_not_imported": 0, "checks_failed_for_missing_module": 2, "skipped_cases": 0})
        self.assertIsNotNone(check_trial.latest(self.state, self.root.resolve(), self.original_head, reviewed))
        # Nor is a trial of the same commit under another manifest (the manifest was changed after the trial, so
        # the trial tried another plan): before, its counts stood in the job's result as the job's own.
        # Nor is a trial that was made after the job was submitted (another review of the same commit and manifest
        # in the same state tried again while the job ran), or one whose time cannot be read: before, the newest
        # record of the commit was taken whenever it was made.
        self.assertIsNone(check_trial.latest(self.state, self.root.resolve(), self.original_head, reviewed,
                                             before="2026-11-25T09:59:59.500000+00:00"))
        self.assertIsNotNone(check_trial.latest(self.state, self.root.resolve(), self.original_head, reviewed,
                                                before="2026-11-25T10:00:00.250000+00:00"))
        for number, other in enumerate(({"git_head": "0" * 40, "manifest_sha256": reviewed}, {"manifest_sha256": "1" * 64}, {},
                                        {"manifest_sha256": reviewed, "created_at": "2999-01-01T00:00:00+00:00"},
                                        {"manifest_sha256": reviewed, "created_at": "yesterday"},
                                        {"manifest_sha256": reviewed, "created_at": "2026-11-25T10:00:00"})):
            with self.subTest(other=other):
                self.state = self.base / ("state-other-%d" % number)
                (self.state / "trials" / "t1").mkdir(parents=True)
                (self.state / "trials" / "t1" / "trial.json").write_text(json.dumps(record(**other)))
                controller = self.controller(check_validation=False)
                job, config = self.direct_job(controller)
                execution._pipeline(config)
                self.assertNotIn("trial", controller.status(job["job_id"])["result"])

    def test_a_reviews_receipt_names_what_is_carried_and_why(self):
        from nanolize import execution_server
        manifest = self.base / "manifest.json"
        manifest.write_text(json.dumps({**self.manifest, "carry": ["extra.py"], "carried_capabilities": [
            {"capability": "extra", "reason": "compiled_code", "note": "a kernel no knockout reaches"}]}))
        receipt = execution_server.start_execution_review(
            self.root, manifest, self.state, runner_argv=[sys.executable, "-B", str(self.runner), "{worktree}", "{job_dir}"],
            allow_execution=True, strategy="fixed", public=False, check_validation=False, check_executor={"kind": "local"},
            scope_preset="all")  # the preset a review opens with by default leaves extra out, and its carried file with it
        self.addCleanup(execution_server.stop_execution_review, self.state, receipt["review_id"])
        self.assertEqual({key: receipt["carried"][key] for key in (
            "files", "capabilities", "without_valid_test", "by_choice", "files_without_reason")}, {
            "files": 1, "capabilities": [{"capability": "extra", "reason": "compiled_code", "note": "a kernel no knockout reaches"}],
            "without_valid_test": ["extra"], "by_choice": [], "files_without_reason": 0})

    def test_a_listed_capability_is_left_out_by_the_server_too_and_one_that_stays_selected_is_said(self):
        # The page of a review opens with the capabilities the manifest lists as not in this edition unticked.
        # The server's own selection (the review's plan, a Submit without a choice: what an unattended host
        # sends with the preset "all") selected them, so a job designed tests for what its host had left out.
        from nanolize import execution_server
        entry = {"capability": "extra", "reason": "needs_gpu", "note": "no GPU here"}
        # extra has a check of its own, so that a selection that keeps it is one a job may be started with.
        own = {"name": "extra-own", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", "import extra"]}
        self.manifest = {**self.manifest, "checks": [*self.manifest["checks"], own], "dropped_capabilities": [entry]}
        controller = self.controller(check_validation=False, scope_preset="all")
        self.assertNotIn("extra", controller.plan["selection"]["kept"])
        for choice in ({}, {"scope_preset": "all"}, {"scope_preset": "core"}):
            self.assertEqual(execution_server._owner_selection(controller, choice)["excluded"], ["extra"], choice)
        # A pin selects it again, as a tick on the page does.
        pinned = execution_server._owner_selection(controller, {"scope_preset": "all", "locked": ["extra"]})
        self.assertEqual((pinned["locked"], pinned["excluded"]), (["extra"], []))
        # A job whose selection keeps a listed capability says so in its first events; one that leaves it out
        # says nothing.
        said = lambda job: [event["message"] for event in job["events"] if "dropped_capability_selected" in event.get("codes", [])]
        with patch.object(controller, "_launch"):
            kept = controller.submit(pinned, "pinned")
            left = controller.submit(execution_server._owner_selection(controller, {}), "left")
        [message] = said(kept)
        self.assertIn("keeps: extra. Listed as not in this edition but selected: it stays in the selection", message)
        self.assertEqual(said(left), [])
        # The receipt of a review: what its own selection leaves out is listed (before, a review opened with
        # "all" listed nothing, because its plan kept the capability), and a listed capability that its
        # selection keeps all the same (a required capability depends on it) is named apart.
        runner = [sys.executable, "-B", str(self.runner), "{worktree}", "{job_dir}"]

        def receipt(manifest, name):
            path = self.base / name
            path.write_text(json.dumps(manifest))
            started = execution_server.start_execution_review(
                self.root, path, self.state, runner_argv=runner, allow_execution=True, strategy="fixed", public=False,
                check_validation=False, check_executor={"kind": "local"}, scope_preset="all")
            self.addCleanup(execution_server.stop_execution_review, self.state, started["review_id"])
            return started
        opened = receipt(self.manifest, "listed.json")
        self.assertEqual(([item["capability"] for item in opened["dropped"]], "dropped_but_selected" in opened),
                         (["extra"], False))
        needing = json.loads(json.dumps(self.manifest))
        next(node for node in needing["capabilities"] if node["id"] == "core")["depends_on"] = ["extra"]
        needed = receipt(needing, "needed.json")
        self.assertEqual((needed["dropped_but_selected"], "dropped" in needed), (["extra"], False))

    def test_a_capability_is_wholly_carried_when_every_file_of_it_that_holds_anything_is(self):
        # A rule that keeps the files that hold kernels leaves the empty __init__.py beside them where it is: it
        # holds nothing for an author to write. Before, one such file made the capability "not carried", so the
        # manifest could not say why it is kept and the seal said that it was rewritten.
        from nanolize.job_tools import freeze
        self.add(**{"more/__init__.py": b"", "more/part.py": b"PART = 1\n"})
        wider = json.loads(json.dumps(self.manifest))
        next(node for node in wider["capabilities"] if node["id"] == "extra")["paths"] = ["extra.py", "more"]
        declared = [{"capability": "extra", "reason": "kept_by_rule"}]
        plan = capabilities.plan_capabilities(self.root, {**wider, "carry": ["extra.py", "more/part.py"],
                                                          "carried_capabilities": declared}, excluded=[])
        self.assertEqual((plan["manifest"]["carried_capabilities"], capabilities.wholly_carried(plan)), (declared, {"extra"}))
        self.assertEqual(capabilities.carried_report(plan)["by_rule"], ["extra"])
        undeclared = capabilities.plan_capabilities(self.root, {**wider, "carry": ["extra.py", "more/part.py"]}, excluded=[])
        self.assertEqual(freeze.untested_capabilities(undeclared, {"leaf_coverage": {"missing": ["extra"]}}),
                         {"policy": "keep", "carried": ["extra"], "rewritten": []})
        # A knockout takes such a capability out by its kept files, like one whose every file is carried (before,
        # by the empty file alone, of which nothing can be taken).
        from nanolize import leaf_test_validity
        self.assertEqual({name for name, owners in leaf_test_validity._owners(plan).items() if "extra" in owners},
                         {"extra.py", "more/__init__.py", "more/part.py"})
        # A file that holds something is an author's to write: the capability is not carried, and the file is named.
        self.assertEqual(capabilities.left_to_write(["extra.py", "more/__init__.py", "more/part.py"], ["extra.py"],
                                                    plan["inventory"]), ["more/part.py"])
        with self.assertRaisesRegex(ValueError, r"is not carried: 1 of its files are not under carry \(the first: more/part.py\)"):
            capabilities.plan_capabilities(self.root, {**wider, "carry": ["extra.py"], "carried_capabilities": declared},
                                           excluded=[])
        # And a capability of which nothing is carried is not carried, though nothing of it is left to write.
        hollow = json.loads(json.dumps(self.manifest))
        next(node for node in hollow["capabilities"] if node["id"] == "extra")["paths"] = ["more/__init__.py"]
        hollow["capabilities"].append({"id": "rest", "label": "Rest", "parent": "app", "paths": ["extra.py", "more/part.py"]})
        with self.assertRaisesRegex(ValueError, "names extra, which has no file under carry"):
            capabilities.plan_capabilities(self.root, {**hollow, "carry": ["extra.py"], "carried_capabilities": declared},
                                           excluded=[])
        self.assertEqual(capabilities.wholly_carried(capabilities.plan_capabilities(
            self.root, {**hollow, "carry": ["extra.py"]}, excluded=[])), set())

    def test_a_carried_file_of_a_capability_the_selection_leaves_out_is_not_carried(self):
        # Before: the verifier put every file of the manifest's carry into every candidate, also the kernel
        # files of a backend its user had deselected, and the delivery held them.
        self.add(**{"data/table.json": TABLE})
        manifest = {**self.manifest, "carry": ["extra.py", "data/table.json"],
                    "carried_capabilities": [{"capability": "extra", "reason": "kept_by_rule"}]}
        whole = capabilities.plan_capabilities(self.root, manifest, excluded=[])
        without = capabilities.plan_capabilities(self.root, manifest, excluded=["extra"])
        self.assertNotIn("carry_left_out", whole["selection"])
        self.assertEqual(capabilities.carried_paths(whole), ["data/table.json", "extra.py"])
        self.assertEqual((without["selection"]["carry_left_out"], capabilities.carried_paths(without),
                          capabilities.carried_paths(without, measured=True)), (["extra.py"], ["data/table.json"], ["data/table.json"]))
        # The manifest stays as it was reviewed: a selection is bound to its digest, and a plan is recomputed from it.
        self.assertEqual((without["manifest"], without["manifest_sha256"]), (whole["manifest"], whole["manifest_sha256"]))
        self.assertEqual(capabilities.replan(without), {key: value for key, value in without.items()
                                                        if key != "operation_contract_digest"})
        # What is carried and why is said of the selection: the file that belongs to no capability stays.
        self.assertEqual(capabilities.carried_report(without), {
            "files": 1, "capabilities": [], "without_valid_test": [], "by_choice": [], "files_without_reason": 1,
            "left_out": {"files": 1, "capabilities": ["extra"]}})
        self.assertEqual((capabilities.carried_report(whole)["by_rule"], capabilities.wholly_carried(whole),
                          capabilities.wholly_carried(without)), (["extra"], {"extra"}, set()))
        # A finding in the file stops a reader of the whole selection, and none of the selection without it.
        finding = {"path": "extra.py", "kind": "source"}
        # Kept with its capability, it says which capability to leave out; a carried file no capability holds
        # is in every candidate ("carried").
        self.assertEqual((capabilities.selection_use(whole)(finding), capabilities.selection_use(without)(finding)),
                         (("carried_with", ["extra"]), None))
        # No author is told of it, and the tree that shows what the selection alone can do leaves it out.
        from nanolize import rewrite, scope_baseline
        self.assertEqual((rewrite._carried_names(whole), rewrite._carried_names(without)), (({"extra.py": ["export"]}, 0), ({}, 0)))
        self.assertEqual((sorted(scope_baseline.removed_source(whole)), scope_baseline.removed_source(without)),
                         ([], {"extra.py": ["extra"]}))
        # It is lent to no author call, and the names of the rewritten code are not held against it.
        from nanolize import carried_joins, source_reference
        call, sealed = {"capabilities": ["extra"], "dependencies": [], "ancestors": []}, {"frozen_test_modules": []}
        self.assertEqual((source_reference.carried(whole, call, sealed=sealed), source_reference.carried(without, call, sealed=sealed)),
                         (["extra.py"], []))
        self.assertEqual((carried_joins.kept(whole), carried_joins.kept(without)),
                         ({"data/table.json", "extra.py"}, {"data/table.json"}))

    def test_why_a_file_is_kept_is_said_file_by_file_also_where_its_capability_is_kept_in_part(self):
        # Review findings 3 and 6. The manifest recorded a reason for a wholly kept capability alone, so of a
        # capability with one file left to write every kept file read as "listed by its path: a data table, a
        # resource, or a path you named", for files the rule had kept and nobody had named; and a data table a
        # conversion carries unasked read the same way.
        self.add(**{"data/table.json": b'{"rows": [1, 2, 3]}\n', "more/part.py": b"PART = 1\n", "more/kernel.py": b"KERNEL = 2\n"})
        wider = json.loads(json.dumps(self.manifest))
        next(node for node in wider["capabilities"] if node["id"] == "extra")["paths"] = ["extra.py", "more"]
        manifest = {**wider, "carry": ["data/table.json", "extra.py", "more/kernel.py"],
                    "carry_reasons": {"more/kernel.py": "kept_by_rule", "extra.py": "owner_choice", "data/table.json": "data_table"}}
        plan = capabilities.plan_capabilities(self.root, manifest, excluded=[])
        self.assertEqual(plan["manifest"]["carry_reasons"], {
            "data/table.json": "data_table", "extra.py": "owner_choice", "more/kernel.py": "kept_by_rule"})
        count = lambda name: len(code_size._tokenizer().encode_ordinary((self.root / name).read_text()))  # noqa: E731
        said = capabilities.carried_report(plan, root=self.root)
        # An author writes more/part.py, so the capability is not kept as a whole and declares nothing; what is
        # kept of it is still the rule's and the owner's.
        self.assertEqual((said["capabilities"], capabilities.wholly_carried(plan), said["by_rule"], said["by_choice"],
                          said["files_without_reason"]), ([], set(), ["extra"], ["extra"], 0))
        self.assertEqual(said["by_reason"], {"data_table": {"files": 1, "tokens": count("data/table.json")},
                                             "kept_by_rule": {"files": 1, "tokens": count("more/kernel.py")},
                                             "owner_choice": {"files": 1, "tokens": count("extra.py")}})
        # A declared capability's reason is its files' reason, whatever the list says of one of them.
        whole = capabilities.plan_capabilities(self.root, {
            **manifest, "carry": [*manifest["carry"], "more/part.py"],
            "carried_capabilities": [{"capability": "extra", "reason": "needs_gpu"}]}, excluded=[])
        self.assertEqual(capabilities.file_reasons(whole), {"data/table.json": "data_table", "extra.py": "needs_gpu",
                                                            "more/kernel.py": "needs_gpu", "more/part.py": "needs_gpu"})
        # The page's data names each carried file with its own reason, as a conversion's report does.
        self.assertEqual(capabilities.carried_overview(plan, self.root)["files"], [
            {"path": "data/table.json", "tokens": count("data/table.json"), "reason": "data_table"},
            {"path": "extra.py", "tokens": count("extra.py"), "reason": "owner_choice"},
            {"path": "more/kernel.py", "tokens": count("more/kernel.py"), "reason": "kept_by_rule"}])
        for reasons, message in (({"core.py": "kept_by_rule"}, "carried files \\(paths of carry\\)"),
                                 ({"extra.py": "because"}, "one reason each, of owner_choice, kept_by_rule, .*data_table"),
                                 (["extra.py"], "one reason each")):
            with self.subTest(reasons=reasons), self.assertRaisesRegex(ValueError, message):
                capabilities.plan_capabilities(self.root, {**manifest, "carry_reasons": reasons}, excluded=[])
        # A manifest without the field is what it was: its carried files are its owner's own entries.
        self.assertEqual(capabilities.carried_report(capabilities.plan_capabilities(
            self.root, {**wider, "carry": ["extra.py"]}, excluded=[]), root=self.root)["by_reason"],
            {"file_choice": {"files": 1, "tokens": count("extra.py")}})
        # A delivery's result says the same: the reasons by file, and the capabilities that hold a file the rule
        # kept or the owner named.
        from nanolize.job_tools import deliver
        result = {}
        deliver._carried(plan, result)
        self.assertEqual({key: result["carried_files"][key] for key in ("files", "by_reason", "by_rule", "by_choice")},
                         {"files": 3, "by_reason": said["by_reason"], "by_rule": ["extra"], "by_choice": ["extra"]})

    def test_what_a_job_keeps_of_a_capability_it_cannot_declare_says_the_jobs_reason(self):
        # Re-review finding 5. A job that keeps, at the end of its freeze, a capability that shares a file with
        # code an author writes cannot declare it (a declaration needs every file under carry). Its kept files
        # had neither a declared capability nor a reason of their own, so they read file_choice ("a path you
        # named") for the job's own decision, and the report listed nothing as kept for want of a test.
        from nanolize import untested
        from nanolize.job_tools import deliver
        self.add(**{"shared.py": b"def norm(key):\n    return key\n", "more/needed.py": b"NEEDED = 1\n"})
        manifest = json.loads(json.dumps(self.manifest))
        for node in manifest["capabilities"]:
            if node["id"] in ("core", "extra"):
                node["paths"] = [*node["paths"], "shared.py"]
        manifest["capabilities"].append({"id": "more", "label": "More", "parent": "app", "paths": ["more"]})
        record = {"schema_version": 1, "policy": "keep", "dropped": [], "carried": [
            {"capability": "extra", "reason": "no_valid_test", "group": "no_valid_test", "files": ["extra.py"], "shared": ["shared.py"]},
            {"capability": "more", "reason": "needed_by_kept", "cause": "needs_gpu", "group": "hardware", "files": ["more/needed.py"]}]}
        settled, excluded = untested.apply(record, manifest, [])
        self.assertEqual((settled["carry"], settled["carry_reasons"], settled["carry_causes"]),
                         (["extra.py", "more/needed.py"], {"extra.py": "no_valid_test", "more/needed.py": "needed_by_kept"},
                          {"more/needed.py": "needs_gpu"}))
        self.assertEqual([entry["capability"] for entry in settled["carried_capabilities"]], ["more"])  # extra cannot be
        plan = capabilities.plan_capabilities(self.root, settled, excluded=excluded)
        count = lambda name: len(code_size._tokenizer().encode_ordinary((self.root / name).read_text()))  # noqa: E731
        said = capabilities.carried_report(plan, root=self.root)
        self.assertEqual((capabilities.file_reasons(plan), said["without_valid_test"], said["by_choice"], said["files_without_reason"]),
                         ({"extra.py": "no_valid_test", "more/needed.py": "needed_by_kept"}, ["extra", "more"], [], 0))
        self.assertEqual(said["by_reason"], {"needed_by_kept": {"files": 1, "tokens": count("more/needed.py")},
                                             "no_valid_test": {"files": 1, "tokens": count("extra.py")}})
        # The page's data and a delivery's result say the same, the cause beside what stays because kept code needs it.
        self.assertEqual(capabilities.carried_overview(plan, self.root)["files"], [
            {"path": "extra.py", "tokens": count("extra.py"), "reason": "no_valid_test"},
            {"path": "more/needed.py", "tokens": count("more/needed.py"), "reason": "needed_by_kept", "cause": "needs_gpu"}])
        result = {}
        deliver._carried(plan, result)
        self.assertEqual((result["carried_files"]["without_valid_test"], result["carried_files"]["by_reason"]),
                         (["extra", "more"], said["by_reason"]))
        # file_choice stays what it was: a file the owner's own list names that no declared capability holds. And
        # a file that already has a reason keeps it: the job gives one to the files it adds.
        own = capabilities.plan_capabilities(self.root, {**manifest, "carry": ["extra.py"]}, excluded=[])
        self.assertEqual(capabilities.file_reasons(own), {"extra.py": "file_choice"})
        named = untested.apply(record, {**manifest, "carry": ["extra.py"], "carry_reasons": {"extra.py": "owner_choice"}}, [])[0]
        self.assertEqual(named["carry_reasons"], {"extra.py": "owner_choice", "more/needed.py": "needed_by_kept"})
        for causes, message in (({"extra.py": "needs_gpu"}, "whose reason is needed_by_kept its cause"),
                                ({"more/needed.py": "owner_choice"}, "its cause, one of"), (["more/needed.py"], "its cause")):
            with self.subTest(causes=causes), self.assertRaisesRegex(ValueError, message):
                capabilities.plan_capabilities(self.root, {**settled, "carry_causes": causes}, excluded=[])

    def test_a_plan_saved_before_carried_files_followed_the_selection_keeps_its_meaning(self):
        # Review finding 1: a job frozen by an earlier version saved a plan for a manifest that carries a file
        # of a capability its selection leaves out (what every conversion writes for a data table of an
        # optional capability). The plan named no left-out file, so it no longer equalled its recomputation,
        # and the job could seal no contract, compare no candidate and export no bundle after the upgrade.
        from nanolize import knowledge, rewrite, scope_baseline
        manifest = {**self.manifest, "carry": ["extra.py"]}
        now = capabilities.plan_capabilities(self.root, manifest, excluded=["extra"])
        self.assertEqual((now["selection"]["carry_left_out"], capabilities.carry_follows_selection(now)), (["extra.py"], True))
        # The plan as main (cbf27b83) wrote it: no such key, in the selection or in a step.
        saved = json.loads(json.dumps({key: value for key, value in now.items() if key != "operation_contract_digest"}))
        for part in (saved["selection"], *saved["steps"]):
            part.pop("carry_left_out")
        self.assertFalse(capabilities.carry_follows_selection(saved))
        # It is recomputed as it was saved, by each reader that holds a saved plan to its recomputation.
        self.assertEqual(capabilities.replan(saved), saved)
        knowledge._validated_plan(saved)
        self.assertEqual(rewrite.contract(saved)["carried_files"]["paths"], ["extra.py"])
        # And it keeps the meaning it had for its job: the file is in every candidate, whatever is selected.
        self.assertEqual((capabilities.carried_paths(saved), capabilities.selection_use(saved)({"path": "extra.py"}),
                          scope_baseline.removed_source(saved), capabilities.carried_report(saved)),
                         (["extra.py"], ("carried", []), {},
                          {"files": 1, "capabilities": [], "without_valid_test": [], "by_choice": [], "files_without_reason": 1}))
        # A later plan of that job (a contract, the plan with the designed tests) is made the same way; a job
        # that is frozen now is not.
        config = {"selection": {"retain_percent": 50, "locked": [], "excluded": ["extra"]}, "size_target_policy": "advisory"}
        again = execution._replan(config, self.root, manifest, like=saved)
        self.assertEqual({key: value for key, value in again.items() if key != "operation_contract_digest"}, saved)
        self.assertEqual(execution._replan(config, self.root, manifest)["selection"]["carry_left_out"], ["extra.py"])
        self.assertEqual(execution._replan(config, self.root, manifest, like=now)["selection"]["carry_left_out"], ["extra.py"])
        # A plan that has nothing to leave out says nothing either way, and is taken as made now.
        whole = capabilities.plan_capabilities(self.root, manifest, excluded=[])
        self.assertEqual(("carry_left_out" in whole["selection"], capabilities.carry_follows_selection(whole)), (False, True))

    def test_a_kept_file_that_is_no_source_leaves_with_the_capability_whose_paths_hold_it(self):
        # Review finding 7. A capability owns production source by its suffix. An OpenCL kernel, a Cython file
        # or a data file in its directory is owned by none, so it went nowhere when its capability did: the
        # kernel file of a backend that was left out was in every candidate and counted as kept, while the
        # receipt said the backend had gone.
        self.add(**{"ocl/host.py": b"HOST = 1\n", "ocl/kernel.cl": b"__kernel void k(__global float *x) { x[0] = 1.0f; }\n",
                    "ocl/params.json": b'{"rows": [1, 2, 3]}\n', "data/table.json": b'{"rows": [4, 5, 6]}\n'})
        manifest = json.loads(json.dumps(self.manifest))
        manifest["capabilities"].append({"id": "ocl", "label": "OpenCL backend", "parent": "app", "paths": ["ocl"]})
        manifest["carry"] = ["data/table.json", "ocl/host.py", "ocl/kernel.cl", "ocl/params.json"]
        whole = capabilities.plan_capabilities(self.root, manifest, excluded=[])
        self.assertEqual(next(node["files"] for node in whole["capabilities"] if node["id"] == "ocl"), ["ocl/host.py"])
        self.assertEqual((capabilities.carried_paths(whole), "carry_left_out" in whole["selection"]), (manifest["carry"], False))
        without = capabilities.plan_capabilities(self.root, manifest, excluded=["ocl"])
        # The table lies under no capability's paths: it stays whatever is selected.
        self.assertEqual((without["selection"]["carry_left_out"], capabilities.carried_paths(without)),
                         (["ocl/host.py", "ocl/kernel.cl", "ocl/params.json"], ["data/table.json"]))
        said = capabilities.carried_report(without, root=self.root)
        self.assertEqual((said["files"], said["left_out"]["files"], said["left_out"]["capabilities"]), (1, 3, ["ocl"]))
        self.assertEqual(capabilities.replan(without), {key: value for key, value in without.items()
                                                        if key != "operation_contract_digest"})
        # A plan saved before is read as it was saved, with these files in every candidate.
        saved = json.loads(json.dumps({key: value for key, value in without.items() if key != "operation_contract_digest"}))
        for part in (saved["selection"], *saved["steps"]):
            part.pop("carry_left_out")
        self.assertEqual((capabilities.carry_follows_selection(saved), capabilities.carried_paths(saved), capabilities.replan(saved)),
                         (False, manifest["carry"], saved))

    def test_a_job_does_not_deliver_the_carried_files_of_what_its_selection_leaves_out(self):
        self.add(**{"data/table.json": TABLE, "native/slow.pyx": b"def run():\n    return 1\n"})
        self.manifest = {**self.manifest, "carry": ["extra.py", "data/table.json"],
                         "carried_capabilities": [{"capability": "extra", "reason": "kept_by_rule"}]}
        controller = self.controller()
        job, config = self.direct_job(controller)  # the fixture's selection leaves extra out
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        delivered = self.private(job, "worktree")
        self.assertEqual(((delivered / "data/table.json").read_bytes(), (delivered / "extra.py").exists()), (TABLE, False))
        self.assertEqual(json.loads(self.control(job, "contract.json").read_text())["carried_files"]["paths"], ["data/table.json"])
        # The result counts what the delivery holds, and says that the manifest named one file more.
        whole, table = result["result"]["repository_size"], code_size._tokenizer().encode_ordinary(TABLE.decode())
        # (How many tokens the file that left holds is said where the original can still be read: a review's
        # receipt, a job that keeps its own copy of the original. This job rewrites in place.)
        self.assertEqual(result["result"]["carried_files"], {
            "files": 1, "bytes": len(TABLE), "by_reason": {"file_choice": {"files": 1, "tokens": len(table)}},
            "left_out": {"files": 1, "capabilities": ["extra"]}})
        # The job's own baseline is the whole measured original, which is what a receipt's figures go by.
        self.assertEqual(result["result"]["size"]["baseline_tokens"], controller.plan["source_budget"]["baseline_tokens"])
        self.assertEqual((whole["carried_files"], whole["counted_files"], whole["carried_tokens"]), (1, 1, len(table)))
        # And what else of the edition could have been kept is named with the path to give, in the result and in
        # one event: before, a run that rewrote compiled code (or failed on it) ended without a word of it.
        self.assertEqual([{key: item[key] for key in ("paths", "files", "kind", "by_rule", "capabilities")}
                          for item in result["result"]["carry_candidates"]],
                         [{"paths": ["native"], "files": 1, "kind": "compiled", "by_rule": False, "capabilities": []}])
        self.assertIn("under no declared input of a recipe", result["result"]["carry_candidates"][0]["hint"])
        said = [event["message"] for event in result["events"] if "carry_candidates" in (event.get("codes") or [])]
        self.assertEqual(len(said), 1, said)
        self.assertIn("could have been kept as the original's and was not: 1 group (1 file, ", said[0])
        self.assertIn("tokens; compiled 1). The result's carry_candidates names each", said[0])

    def test_a_reviews_receipt_says_how_much_is_carried_and_how_far_the_repository_can_shrink(self):
        # Before: a receipt counted the carried files. A capability kept as the original's read as one of no
        # tokens, and nothing said that the repository cannot go below what is kept.
        from nanolize import execution_server
        self.add(**{"data/table.json": b'{"rows": [1, 2, 3]}\n'})
        manifest = self.base / "manifest.json"
        manifest.write_text(json.dumps({**self.manifest, "carry": ["extra.py", "data/table.json"], "carried_capabilities": [
            {"capability": "extra", "reason": "kept_by_rule", "note": "numba.cuda.jit x3"}]}))
        receipt = execution_server.start_execution_review(
            self.root, manifest, self.state, runner_argv=[sys.executable, "-B", str(self.runner), "{worktree}", "{job_dir}"],
            allow_execution=True, strategy="fixed", public=False, check_validation=False, check_executor={"kind": "local"},
            scope_preset="all")
        self.addCleanup(execution_server.stop_execution_review, self.state, receipt["review_id"])
        count = lambda name: len(code_size._tokenizer().encode_ordinary((self.root / name).read_text()))  # noqa: E731
        extra, table = count("extra.py"), count("data/table.json")
        plan = capabilities.plan_capabilities(self.root, json.loads(manifest.read_text()), excluded=[])
        measured = plan["size_measurement"]

        def delivered(plan, written):
            """What a delivery of ``plan`` whose candidate holds ``written`` measured tokens reports for the
            whole repository (its result's repository_size.retained_percent), by the delivery's own code."""
            from nanolize.job_tools import deliver
            result = {"size": {"metric": "tokens", "baseline_tokens": plan["source_budget"]["baseline_tokens"],
                               "total_tokens": written}}
            deliver._carried(plan, result)
            return round(result["repository_size"]["retained_percent"], 2)
        self.assertEqual(receipt["carried"], {
            "files": 2, "capabilities": [{"capability": "extra", "reason": "kept_by_rule", "note": "numba.cuda.jit x3"}],
            "without_valid_test": [], "by_choice": [], "by_rule": ["extra"], "files_without_reason": 1,
            "tokens": extra + table, "counted_files": 2,
            # Of the production source: the table is no source, so it is in neither part of this share.
            "share_of_source": round(100 * extra / (measured["source_tokens"] + extra), 2),
            "by_reason": {"file_choice": {"files": 1, "tokens": table}, "kept_by_rule": {"files": 1, "tokens": extra}},
            # What is kept stays whatever is rewritten, and the job's own figure does not show it. Review
            # finding 2: both are what a delivery reports, of nothing written and of a candidate exactly at
            # the job's target. Before, they stood on the selection's tokens and on a target of their own (the
            # configuration whole, the percent of the selected source): 86% where the delivery then said 60%.
            "repository_floor_percent": delivered(plan, 0),
            "repository_percent_at_target": delivered(plan, plan["source_budget"]["target_tokens"])})
        self.assertEqual(receipt["carried"]["repository_floor_percent"],
                         round(100 * (extra + table) / (measured["total_tokens"] + extra + table), 2))
        self.assertGreater(receipt["carried"]["repository_floor_percent"], 5)
        self.assertGreater(receipt["carried"]["repository_percent_at_target"], receipt["carried"]["repository_floor_percent"])
        # The page's data says the same of the selection it opens with (without the owner's note: a page may be
        # shared), and what a page needs to count any other selection: each carried file's tokens and each reason.
        self.manifest = json.loads(manifest.read_text())
        shown = execution_server._review_plan(self.controller(scope_preset="all"))["carried_files"]
        self.assertEqual((shown["files"], shown["by_file"], shown["reasons"]),
                         (2, {"data/table.json": table, "extra.py": extra}, {"extra": "kept_by_rule"}))
        self.assertEqual(shown["selected"], {**receipt["carried"], "capabilities": [{"capability": "extra", "reason": "kept_by_rule"}]})
        # A review that opens without extra says that its file went with it, and counts the table alone.
        core = execution_server._review_plan(self.controller())["carried_files"]["selected"]
        self.assertEqual((core["files"], core["tokens"], core["by_reason"]),
                         (1, table, {"file_choice": {"files": 1, "tokens": table}}))
        # Its two figures are again the delivery's, for a selection that leaves something out; what the kept
        # file that left holds is a figure of its own, in neither side of them.
        without = capabilities.plan_capabilities(self.root, json.loads(manifest.read_text()))
        self.assertEqual(without["selection"]["removed"], ["extra"])
        self.assertEqual((core["repository_floor_percent"], core["repository_percent_at_target"], core["left_out"]),
                         (delivered(without, 0), delivered(without, without["source_budget"]["target_tokens"]),
                          {"files": 1, "capabilities": ["extra"], "tokens": extra}))

    def test_a_review_lists_what_else_could_be_kept_before_the_submit(self):
        # The owner's plan: also where no carry= was written, what carry=auto would keep and the other compiled
        # code are listed before the Submit, with the text to type. Before, a conversion's report and a
        # delivery's result named them and a review that started did not: its receipt had no such list and its
        # page no such row.
        from nanolize import execution_server, keep_rule
        self.add(**{"native/slow.pyx": b"def run():\n    return 1\n"})
        manifest = self.base / "manifest.json"
        manifest.write_text(json.dumps(self.manifest))

        def start():
            receipt = execution_server.start_execution_review(
                self.root, manifest, self.state, runner_argv=[sys.executable, "-B", str(self.runner), "{worktree}", "{job_dir}"],
                allow_execution=True, strategy="fixed", public=False, check_validation=False, check_executor={"kind": "local"})
            self.addCleanup(execution_server.stop_execution_review, self.state, receipt["review_id"])
            return receipt
        receipt = start()
        self.assertEqual([(item["paths"], item["files"], item["kind"], item["by_rule"], item["capabilities"])
                          for item in receipt["carry_candidates"]], [(["native"], 1, "compiled", False, [])])
        self.assertIn("under no declared input of a recipe", receipt["carry_candidates"][0]["hint"])
        self.assertNotIn("carry_candidates_unavailable", receipt)
        # The page is given the same list in the plan it shows, through the view's whitelist: the service was
        # started with it and reads no tree again.
        shown = execution_server._review_plan(self.controller(), could_keep=receipt["carry_candidates"])
        self.assertEqual(shown["carry_candidates"], receipt["carry_candidates"])
        page = (execution_server._directory(self.state, receipt["review_id"]) / "review.html").read_text()
        self.assertIn('"carry_candidates"', page)
        self.assertNotIn("carry_candidates", execution_server._review_plan(self.controller()))
        # A tree that is not read within the rule's time, or not at all, refuses no review: it starts with an
        # empty list and says why.
        with patch.object(keep_rule, "candidates", return_value=([], keep_rule.TIME_LIMIT)):
            late = start()
        self.assertEqual((late["carry_candidates"], late["carry_candidates_unavailable"], bool(late["review_id"])),
                         ([], "time_limit", True))
        self.assertNotIn('"carry_candidates"', (execution_server._directory(self.state, late["review_id"]) / "review.html").read_text())

    def test_a_delivery_whose_candidates_could_not_be_listed_says_so(self):
        # Review finding 17: past the rule's time a delivery wrote no carry_candidates and no word that the list
        # was missing, which reads as "no candidate".
        from nanolize import keep_rule
        from nanolize.job_tools import deliver
        late, unread = {}, {}
        with patch.object(keep_rule, "candidates", return_value=([], keep_rule.TIME_LIMIT)):
            deliver._carry_candidates({}, self.base, {}, late)
        deliver._carry_candidates({}, self.base, {}, unread)  # a plan nothing can be read of
        self.assertEqual((late, unread), ({"carry_candidates_unavailable": "time_limit"},
                                          {"carry_candidates_unavailable": "not_read"}))

    def test_a_draft_at_a_carried_path_is_refused(self):
        self.add(**{"data/table.json": TABLE})
        self.runner.write_text(
            "from pathlib import Path\nimport sys\nroot, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n)); feedback = control / 'feedback.json'\n"
            "if feedback.exists(): (control / ('seen-' + str(n) + '.json')).write_bytes(feedback.read_bytes())\n"
            f"(root / 'core.py').write_text({fixture.GOOD!r})\n(root / 'extra.py').unlink(missing_ok=True)\n"
            "if n == 1:\n    (root / 'data').mkdir(); (root / 'data' / 'table.json').write_text('{}')\n"
            "else:\n    import shutil; shutil.rmtree(root / 'data', ignore_errors=True)\n")
        controller = self.controller(carry=["data/table.json"])
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        seen = json.loads(self.control(job, "seen-2.json").read_text())["rejected_output"]
        # Said as what it is: a kept file, which no author writes. Before, the refusal spoke of the verifier's
        # tests, oracle fixtures and check inputs, and its author had written none.
        self.assertEqual(seen["categories"], {"kept_file": ["data/table.json"]})
        self.assertIn("files at paths the job keeps as the original's (kept files: every candidate holds the "
                      "original's bytes there, and no author writes them); delete your file at each such path, and "
                      "change your own code where it has to fit the kept file: data/table.json", seen["message"])
        self.assertNotIn("verifier-owned tests or inputs", seen["message"])
        self.assertEqual((self.private(job, "worktree") / "data/table.json").read_bytes(), TABLE)


HELPER = "\n\ndef helper():\n    return 1\n"
# An author that writes core.py without the helper the kept backend imports, and with it once it is told that the
# name is missing (REPAIRS: whether it then provides it; what a draft has it keeps). Each call keeps its feedback.
JOINER = """from pathlib import Path
import json, sys
root, control = map(Path, sys.argv[1:3]); sys.stdin.read()
counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n))
path = control / 'feedback.json'
feedback = json.loads(path.read_text()) if path.exists() else {}
(control / ('seen-' + str(n) + '.json')).write_text(json.dumps(feedback))
scope, core = (feedback.get('scope_brief') or {}).get('scope'), root / 'core.py'
has = core.exists() and 'def helper' in core.read_text()
core.write_text(GOOD_BODY + (HELPER_BODY if has or (REPAIRS and 'carried_joins' in feedback) else ''))
(root / 'extra.py').write_text(EXTRA_BODY)
if scope: (root / (scope.replace('-', '_') + '.py')).write_text('SCOPE = ' + repr(scope) + '\\n')
""".replace("GOOD_BODY", repr(parallel.GOOD)).replace("EXTRA_BODY", repr(parallel.EXTRA)).replace("HELPER_BODY", repr(HELPER))


class KeptJoinsJobTests(parallel.Job, unittest.TestCase):
    """A controller job that keeps a file of the original beside the code its authors write: the names the kept
    file imports from that code are read from every candidate, the author of the rewritten file is called for a
    missing one, and what stays missing is a gap of the delivery."""

    S1, S2 = ((("run_agent", "implement", "scope-%d" % number)) for number in (1, 2))

    def kept(self, repairs, after=((), (1,)), **options):
        """The job, frozen: core has a helper that a backend of extra imports, the job keeps the backend as the
        original's, and core is the first of two scopes (``after``: of other scopes, parallel.scoped;
        ``options``: the job's own, as parallel.Job.begin takes them)."""
        (self.root / "core.py").write_text((self.root / "core.py").read_text() + HELPER)
        (self.root / "backend.py").write_text("from core import helper\n\n\ndef go():\n    return helper()\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A backend that uses a helper of core")
        self.original_head = self.git("rev-parse", "HEAD")
        next(node for node in self.manifest["capabilities"] if node["id"] == "extra")["paths"] = ["extra.py", "backend.py"]
        self.manifest["carry"] = ["backend.py"]
        shape = parallel.scoped(*after)
        shape[0]["files"].append("core.py")
        shape[1]["files"].extend(["extra.py", "backend.py"])
        self.begin(shape, **options)
        self.runner.write_text(JOINER.replace("REPAIRS", repr(repairs)))

    def seen(self, number):
        return json.loads((self.job_dir / "authoring/.nanolize-rewrite" / ("seen-%d.json" % number)).read_text())

    def public(self):
        return json.loads((self.job_dir / "public.json").read_text())

    def test_a_name_a_kept_file_imports_and_the_candidate_lacks_goes_to_the_author_of_the_rewritten_file(self):
        self.kept(repairs=True)
        taken = self.walk()
        # The first scope's candidate lacks the helper: its author is called again before the next scope is
        # written, told which name which kept file imports, and provides it.
        self.assertEqual(taken[:6], [self.S1, "save_candidate", self.S1, "save_candidate", self.S2, "save_candidate"])
        self.assertEqual(taken[-1], "deliver")
        self.assertNotIn("carried_joins", self.seen(1))
        told = self.seen(2)["carried_joins"]
        self.assertEqual(told["missing"], [{"carried_file": "backend.py", "module": "core", "names": ["helper"],
                                           "capabilities": ["core"]}])
        self.assertIn("A kept file is never changed, so provide each name in this call", told["note"])
        self.assertNotIn("carried_joins", self.seen(3))  # repaired: the next scope's author hears nothing of it
        state = read_state(self.config)
        # The call left on record what it was told: the names, and for its scope the digest of them.
        self.assertEqual(json.loads((self.job_dir / joins.RECORD).read_text())["seen"], [["backend.py", "core", "helper"]])
        self.assertEqual(len(joins.called(state, "scope-1")), 1)
        self.assertEqual((joins.standing(state), joins.gap(state), advice._joins_call(state)), ({}, None, None))
        public = self.public()
        # The fixture's delivery has its usual gap (no installation check) and none for the joins.
        self.assertEqual(public["result"]["acceptance"]["gaps"], ["installation_not_passed"], public.get("result"))
        read = public["result"]["carried_joins"]
        self.assertEqual({key: read[key] for key in ("checked_files", "imports", "missing", "missing_total", "repaired", "status")},
                         {"checked_files": 1, "imports": 1, "missing": [], "missing_total": 0, "repaired": 1, "status": "passed"})
        said = [event["message"] for event in public["events"] if event.get("codes") == ["carried_joins_checked"]]
        self.assertEqual(len(said), 1)
        self.assertIn("none is missing, 1 that an earlier candidate lacked was repaired", said[0])

    def test_what_stays_missing_after_the_call_is_a_gap_of_the_delivery_and_no_second_call_is_made_for_it(self):
        self.kept(repairs=False)
        taken = self.walk()
        # One call for the same missing names: the author left them missing, the job goes on and delivers.
        self.assertEqual(taken[:6], [self.S1, "save_candidate", self.S1, "save_candidate", self.S2, "save_candidate"])
        self.assertEqual((taken.count(self.S1), taken[-1]), (2, "deliver"))
        self.assertIn("carried_joins", self.seen(2))
        state = read_state(self.config)
        digest, = joins.called(state, "scope-1")
        self.assertEqual((joins.standing(state), advice._joins_call(state)), ({"scope-1": digest}, None))
        detail = {"missing": 1, "carried_files": 1, "scopes": ["scope-1"], "calls": {"used": 1, "max": joins.JOIN_CALLS}}
        self.assertEqual(joins.gap(state), detail)
        public = self.public()
        self.assertEqual((public["status"], public["result"]["acceptance"]["gaps"]),
                         ("completed_with_gaps", ["installation_not_passed", "carried_joins_broken"]), public.get("result"))
        read = public["result"]["carried_joins"]
        self.assertEqual((read["status"], read["repaired"], read["missing"]),
                         ("failed", 0, [{"carried_file": "backend.py", "imports_from": "core.py", "name": "helper"}]))
        # The acceptance report names the gap: no failure (no check observed it), and nothing left to close it.
        from nanolize.job_tools import invoke
        report = invoke(self.config, "evaluate_acceptance", {})
        self.assertIn("carried_joins_broken", report["gaps"])
        self.assertEqual(report["details"]["carried_joins_broken"], {"failed": False, **detail, "closable": False})

    def test_a_scope_that_is_not_written_yet_lacks_nothing(self):
        # The kept backend's import of core is missing from every candidate before core's scope is written; here
        # core is the second scope. Nothing is told, recorded or repaired for it until its turn has come.
        (self.root / "core.py").write_text((self.root / "core.py").read_text() + HELPER)
        (self.root / "backend.py").write_text("from core import helper\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A backend that uses a helper of core")
        self.original_head = self.git("rev-parse", "HEAD")
        next(node for node in self.manifest["capabilities"] if node["id"] == "extra")["paths"] = ["extra.py", "backend.py"]
        self.manifest["carry"] = ["backend.py"]
        shape = parallel.scoped((), (1,))
        shape[0]["capabilities"], shape[1]["capabilities"] = ["extra"], ["core"]
        shape[0]["files"].extend(["extra.py", "backend.py"])
        shape[1]["files"].append("core.py")
        self.begin(shape)
        # The first scope's author writes extra.py alone: core.py is the second scope's.
        self.runner.write_text(JOINER.replace("REPAIRS", "True").replace(
            "core.write_text(", "if scope == 'scope-2': core.write_text("))
        self.assertEqual(self.walk_one()["outcome"], "completed")
        self.assertEqual(self.walk_one().get("carried_joins"), None)  # the save: core's module is not there, and not missed
        state = read_state(self.config)
        self.assertEqual((joins.standing(state), joins.gap(state)), ({}, None))
        self.assertEqual(parallel.short(advice.step(state)), ("run_agent", "implement", "scope-2"))

    def test_in_the_modes_default_the_attempts_are_held_against_the_groups_still_to_be_written(self):
        # The mode as its owner switches it on writes groups, not layers: a chain of four scopes, two authors at
        # a time, is two groups, and core's scope is in the first. Its candidate lacks the helper with one group
        # left to write, and of the owner's three author calls two are left: one for the name, one for the group.
        # Before, no job with a kept file had the mode's default together with an attempt limit, and nothing
        # noticed a limit held against the layers still to be written (two, a scope each), which makes no call
        # for the name before the second group is written.
        self.kept(repairs=True, after=((), (1,), (2,), (3,)), max_attempts=3,
                  policy={"parallel": {"enabled": True, "widen": False, "max_agents": 2}})
        first, second = (("split", ["scope-%d" % number, "scope-%d" % (number + 1)]) for number in (1, 3))
        self.assertEqual(parallel.short(self.step()), first)
        self.assertEqual(self.walk_one()["outcome"], "done")
        state = read_state(self.config)
        self.assertEqual(list(joins.standing(state)), ["scope-1"])
        self.assertEqual(advice._joins_call(state), parallel.Step(
            "run_agent", {"role": "implement", "scope": "scope-1"}, caller=parallel.fixed.CALLER))
        # With a limit of two the one call that is left is the second group's, as it would be the next layer's.
        self.assertIsNone(advice._joins_call(read_state({**self.config, "max_attempts": 2})))
        taken = self.walk()
        self.assertEqual(taken[:4], [self.S1, "save_candidate", second, "compare_behavior"])
        self.assertEqual(taken[-1], "deliver")
        self.assertEqual(self.seen(1)["carried_joins"]["missing"], [
            {"carried_file": "backend.py", "module": "core", "names": ["helper"], "capabilities": ["core"]}])
        state = read_state(self.config)
        self.assertEqual((joins.standing(state), joins.gap(state), state.progress["author_attempts"]), ({}, None, 3))
        self.assertEqual(self.public()["result"]["carried_joins"]["repaired"], 1)


class CheckDirectoriesTests(unittest.TestCase):
    """The manifest declares directories outside the repository for its checks: assets they read
    (model weights) and caches they write (a compile cache), each side into a directory of its own.

    Field report: GPU checks could not write their model cache in the sandbox and were taken out of
    it; weights and generated checkpoints could be named to checks by absolute paths only."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller

    def places(self):
        outside = Path(self.base).resolve() / "outside"
        weights, kernels = outside / "weights", outside / "kernels"
        for directory in (weights, kernels):
            directory.mkdir(parents=True)
        return weights, kernels

    def test_declared_directories_are_part_of_the_manifest_and_of_every_check_as_it_runs(self):
        from nanolize import capability_verification
        weights, kernels = self.places()
        plain = capabilities.plan_capabilities(self.root, self.manifest)
        plan = capabilities.plan_capabilities(self.root, {**self.manifest, "asset_directories": [str(weights)],
                                                          "cache_directories": [str(kernels)]})
        self.assertEqual((plan["manifest"]["asset_directories"], plan["manifest"]["cache_directories"]),
                         ([str(weights)], [str(kernels)]))
        self.assertNotEqual(plan["manifest_sha256"], plain["manifest_sha256"])
        self.assertFalse([key for key in capabilities.CHECK_DIRECTORIES if key in plain["manifest"]])
        checks = capability_verification._all_checks(plan)
        self.assertTrue(checks)
        self.assertEqual({(tuple(check["assets"]), tuple(check["caches"])) for check in checks},
                         {((str(weights),), (str(kernels),))})  # before: no such fields
        # A baseline records its checks as they ran, and one captured with another list is none for this
        # plan (capability_verification compares exactly these): the list is an input like any other.
        other = capabilities.plan_capabilities(self.root, {**self.manifest, "asset_directories": [str(weights)]})
        self.assertNotEqual(capability_verification._all_checks(other), checks)
        self.assertNotEqual(capability_verification._all_checks(plain), checks)
        self.assertFalse([check for check in capability_verification._all_checks(plain) if "assets" in check or "caches" in check])
        # The paths are the owner's machine's: no public view of the plan names them.
        from nanolize import public_view
        shown = json.dumps(public_view._public_plan(plan))
        self.assertFalse([name for name in (str(weights), str(kernels), "asset_directories", "cache_directories") if name in shown])

    def test_delivery_checks_and_installation_steps_inherit_the_declared_directories(self):
        # Before: only the manifest's own checks carried the lists. In the sandbox an owner's delivery check could
        # not write the compile cache that the behavior checks beside it wrote, and an installation step neither.
        from nanolize import capability_verification, check_sandbox, workflow
        weights, kernels = self.places()
        manifest = {"asset_directories": [str(weights)], "cache_directories": [str(kernels)]}
        check = {"name": "smoke", "argv": ["python", "-c", "pass"], "timeout": 30}
        inherit = capability_verification.with_directories
        self.assertEqual(inherit(manifest, check), {"assets": [str(weights)], "caches": [str(kernels)], **check})
        named = {**check, "caches": ["/elsewhere"]}  # what a check names itself stays
        self.assertEqual(inherit(manifest, named), {"assets": [str(weights)], **named})
        self.assertIs(inherit({}, check), check)
        self.assertIs(inherit(None, check), check)
        if check_sandbox.program() is None:
            self.skipTest("no sandbox on this machine: nothing stands in a directory's place")
        (weights / "model.bin").write_text("weights")
        body = (f"import pathlib; assert pathlib.Path({str(weights / 'model.bin')!r}).read_text() == 'weights'; "
                f"pathlib.Path({str(kernels / 'built.bin')!r}).write_text('compiled')")
        delivery = [{"name": "uses-both", "argv": [sys.executable, "-B", "-c", body]}]
        record = self.base / "delivery.json"
        self.assertFalse(execution._checks_phase(self.root, delivery, {}, record, on_node=True))  # as it was, without the lists
        self.assertTrue(execution._checks_phase(self.root, delivery, {}, record, on_node=True, manifest=manifest))
        # It wrote a directory of its own in the cache directory's place: nothing of it is another side's to read.
        self.assertEqual(list(kernels.iterdir()), [])
        steps = [{"name": "builds", "argv": ["{python}", "-c", body], "timeout": 60}]
        plain = workflow.check_installation(self.root, steps, allow_execution=True)
        given = workflow.check_installation(self.root, steps, allow_execution=True, manifest=manifest)
        self.assertEqual((plain["status"], given["status"]), ("failed", "passed"), given["results"])
        self.assertEqual(given["checks"], plain["checks"])  # the record names the steps as their owner declared them
        self.assertEqual(list(kernels.iterdir()), [])
        # So far outside a job. In a job's worker the manifest's directories are told to every check, and a
        # delivery check runs in the candidate's block: it writes the candidate's side of the cache directory,
        # which is kept, a later check of that candidate finds it, and the original's side is not written. The
        # lists passed beside change nothing there. (The sentence first written for this said "an empty
        # directory of its own, not kept" of every delivery check: true above, false in a job.)
        from nanolize import check_executor
        job = "a" * 32
        config = {"job_id": job, "job_dir": str(self.base / "job"), "manifest": {**manifest, "checks": []}}
        (self.base / "job").mkdir()
        finds = [{"name": "finds-it", "argv": [sys.executable, "-B", "-c",
                                               f"import pathlib, sys; sys.exit(0 if pathlib.Path({str(kernels / 'built.bin')!r}).is_file() else 7)"]}]
        for given in (manifest, None):
            with self.subTest(given=given is not None):
                with check_executor.active(config), check_sandbox.declaring(config), check_sandbox.sided("candidate", key="c0ffee"):
                    self.assertTrue(execution._checks_phase(self.root, delivery, {}, record, on_node=True, manifest=given))
                    self.assertTrue(execution._checks_phase(self.root, finds, {}, record, on_node=True, manifest=given))
                self.assertEqual(sorted(str(found.relative_to(kernels)) for found in kernels.rglob("*") if found.is_file()),
                                 [".nanolize-checks/" + job + "/candidate-c0ffee/built.bin"])

    def test_the_projects_benchmark_commands_are_part_of_the_manifest_and_no_check_of_it(self):
        # The manifest declares the project's own benchmark command as a performance claim (performance_commands):
        # kept normalized, in the manifest's digest, never among the checks, and in no public view.
        from nanolize import capability_verification, performance_commands, public_view
        (self.root / "speed.py").write_text("print('speed: 1.0 tokens/s')\n")
        claim = {"id": "text-speed", "measures": "Tokens per second of the text benchmark.",
                 "argv": ["python", "speed.py", "--weights", "/data/private/weights"], "scripts": ["speed.py"],
                 "numbers": [{"name": "tokens_per_second", "regex": "speed: ([0-9.]+) tokens/s", "direction": "higher"}]}
        plain = capabilities.plan_capabilities(self.root, self.manifest)
        plan = capabilities.plan_capabilities(self.root, {**self.manifest, "performance_commands": [claim]})
        self.assertNotIn("performance_commands", plain["manifest"])  # before: the field was refused
        self.assertEqual(plan["manifest"]["performance_commands"], [{**claim, "repeats": 3, "gpus": 1, "timeout": 600}])
        self.assertEqual(performance_commands.declared(plan["manifest"]), plan["manifest"]["performance_commands"])
        self.assertNotEqual(plan["manifest_sha256"], plain["manifest_sha256"])
        self.assertEqual(capability_verification._all_checks(plan), capability_verification._all_checks(plain))
        shown = json.dumps(public_view._public_plan(plan))
        self.assertFalse([name for name in ("performance_commands", "/data/private/weights", "tokens_per_second", "text-speed",
                                            "Tokens per second") if name in shown])
        # A claim that is none is refused when the manifest is planned, and so is a script the original has not.
        for change, message in (({"scripts": ["missing.py"]}, "scripts names no ordinary file of the original: missing.py"),
                                ({"numbers": []}, "at least one number or a memory figure"),
                                ({"argv": "python speed.py"}, "argv must be a nonempty list")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Manifest performance_commands text-speed: .*"
                                                                     + message):
                capabilities.plan_capabilities(self.root, {**self.manifest, "performance_commands": [{**claim, **change}]})

    def test_a_declared_directory_is_absolute_there_its_own_real_path_and_outside_the_repository(self):
        weights, kernels = self.places()
        (weights.parent / "linked").symlink_to(weights)
        many = [str(weights.parent / ("d%d" % index)) for index in range(capabilities.MAX_CHECK_DIRECTORIES + 1)]
        for field in capabilities.CHECK_DIRECTORIES:
            for value, message in (
                    ("weights", "must list at most 16 distinct absolute"), (["weights"], "must list at most 16 distinct absolute"),
                    ([str(weights) + "/"], "must list at most"), ([str(weights.parent / "x" / ".." / "weights")], "must list at most"),
                    (["/"], "must list at most"), ([str(weights), str(weights)], "must list at most"), (many, "must list at most"),
                    ([str(weights.parent / "missing")], "names no directory that is there"),
                    ([str(weights.parent / "linked")], "its own real path"),
                    ([str(self.root / "tests")], "inside the repository or around it"),
                    ([str(self.root.resolve().parent)], "inside the repository or around it")):
                with self.subTest(field=field, value=str(value)[-40:]), self.assertRaisesRegex(ValueError, "Manifest " + field + ".*" + message):
                    capabilities.plan_capabilities(self.root, {**self.manifest, field: value})
        # Neither list names a directory that holds one of the other: a mount over a mount.
        (weights / "compiled").mkdir()
        with self.assertRaisesRegex(ValueError, "of which one holds the other"):
            capabilities.plan_capabilities(self.root, {**self.manifest, "asset_directories": [str(weights)],
                                                       "cache_directories": [str(weights / "compiled")]})
        with self.assertRaisesRegex(ValueError, "of which one holds the other"):
            capabilities.plan_capabilities(self.root, {**self.manifest, "cache_directories": [str(kernels), str(kernels.parent)]})

    def test_a_job_takes_no_declared_directory_in_or_around_its_state(self):
        self.write_runner()
        weights, kernels = self.places()
        self.state.mkdir(parents=True, exist_ok=True)
        inside = Path(self.state).resolve() / "kernels"
        inside.mkdir()
        for field, name in (("cache_directories", inside), ("asset_directories", inside),
                            ("cache_directories", Path(self.state).resolve())):
            self.manifest = {**self.manifest, field: [str(name)]}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Manifest " + field + " names a directory inside "
                                                                               "the execution state or around it"):
                self.controller()
            self.manifest = {key: value for key, value in self.manifest.items() if key != field}
        self.manifest = {**self.manifest, "asset_directories": [str(weights)], "cache_directories": [str(kernels)]}
        self.assertEqual(self.controller().plan["manifest"]["cache_directories"], [str(kernels)])


if __name__ == "__main__":
    unittest.main()
