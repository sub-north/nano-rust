# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public previews publish a field whitelist, never the original HTML or outputs."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize.public_view import render_public_preview
from nanolize.viewer import write_capability_view

ROOT = Path(__file__).resolve().parents[1]
EXPIRY = "2030-01-02T03:04:05+00:00"
PRIVATE_ROOT = "/lustre/private-user/private-repo"
SECRET = "private-command-input-and-output-unique-marker"


def private_plan():
    nodes = [
        {
            "id": "app",
            "label": "Text inference",
            "parent": None,
            "required": True,
            "description": "A complete text generation workflow.",
            "paths": [],
            "depends_on": [],
            "evidence": [
                "README.md",
                PRIVATE_ROOT + "/README.md",
                "../../private",
                "https://private.example/key",
            ],
            "files": [],
            "own_lines": 0,
            "depth": 0,
            "credentials": SECRET,
        },
        {
            "id": "core",
            "label": "Generate text",
            "parent": "app",
            "required": True,
            "description": "Return text from a prompt.",
            "paths": ["src/core.py"],
            "depends_on": [],
            "evidence": ["examples/demo.py", "C:\\Users\\private\\file.py"],
            "files": ["src/core.py"],
            "own_lines": 40,
            "depth": 1,
        },
        {
            "id": "extra",
            "label": "Prefix cache",
            "parent": "app",
            "required": False,
            "description": "Reuse common prefixes.",
            "paths": ["src/cache.py"],
            "depends_on": ["core"],
            "files": ["src/cache.py"],
            "own_lines": 40,
            "depth": 1,
        },
    ]
    checks = [
        {"name": "Core contract", "capabilities": ["core"], "role": "original"},
        {"name": "Optional cache", "capabilities": ["extra"], "role": "adapted"},
        {"name": "Combined contract", "capabilities": ["core", "extra"], "role": "contract"},
    ]
    for check in checks:
        check.update(
            {
                "argv": [PRIVATE_ROOT + "/python", "-c", SECRET],
                "stdin": SECRET,
                "inputs": [PRIVATE_ROOT + "/test.py"],
                "env": {"TOKEN": SECRET},
                "stdout": SECRET,
                "stderr": SECRET,
                "timeout": 30,
            }
        )
    selected = {
        "kept": ["app", "core"],
        "removed": ["extra"],
        "retained_files": ["src/core.py", "src/unmapped.py"],
        "source_lines": 60,
        "source_files": 2,
        "retained_percent": 60,
        "step": 1,
        "reason": PRIVATE_ROOT + " " + SECRET,
    }
    first = {
        "kept": ["app", "core", "extra"],
        "removed": [],
        "removed_now": [],
        "retained_files": ["src/core.py", "src/cache.py", "src/unmapped.py"],
        "source_lines": 100,
        "source_files": 3,
        "retained_percent": 100,
        "reason": SECRET,
    }
    return {
        "schema_version": 1,
        "operation": "capability_plan",
        "status": "rewrite_planned",
        "mode": "rewrite",
        "scope_policy": "explicit",
        "name": "Nano inference",
        "goal": "Keep text generation.",
        "root": PRIVATE_ROOT,
        "git_head": "a" * 40,
        "complete": True,
        "manifest_sha256": "b" * 64,
        "capabilities": nodes,
        "inventory": {
            path: {
                "lines": lines,
                "sha256": "a" * 64,
                "private_metadata": {"root": PRIVATE_ROOT, "secret": SECRET},
            }
            for path, lines in [("src/core.py", 40), ("src/cache.py", 40), ("src/unmapped.py", 20)]
        },
        "manifest": {
            "schema_version": 1,
            "name": "Nano inference",
            "goal": "Keep text generation.",
            "capabilities": nodes,
            "checks": checks,
            "credentials": SECRET,
        },
        "baseline": {"source_files": 3, "source_lines": 100, "path": PRIVATE_ROOT},
        "protected_files": ["src/unmapped.py"],
        "retain_percent": 50,
        "locked": [],
        "excluded": ["extra"],
        "steps": [first, {**selected, "removed_now": ["extra"]}],
        "selection": selected,
        "minimum": {
            "source_lines": 60,
            "retained_percent": 60,
            "kept": ["app", "core"],
            "secret": SECRET,
        },
        "checks": {"retained": checks[:1], "retired": checks[1:2], "needs_adaptation": checks[2:]},
        "unverified_capabilities": [],
        "warnings": [SECRET],
        "limitations": [PRIVATE_ROOT],
        "credentials": SECRET,
    }


def private_verification():
    return {
        "status": "checks_passed",
        "plan": {"root": PRIVATE_ROOT, "stdout": SECRET},
        "root": PRIVATE_ROOT,
        "credentials": {"api_key": SECRET},
        "tests": {
            "original_total": 1,
            "retained": 1,
            "retired": 1,
            "needs_adaptation": 1,
            "passed": 1,
            "failed": 0,
            "not_run": 0,
            "private_stdout": SECRET,
        },
        "checks": [
            {
                "name": "Core contract",
                "status": "passed",
                "scope": "retained",
                "role": "original",
                "capabilities": ["core"],
                "argv": [SECRET],
                "previous": {"stdout": SECRET},
                "current": {"stderr": SECRET},
                "stdin": SECRET,
                "inputs": [PRIVATE_ROOT],
                "env": {"KEY": SECRET},
            }
        ],
        "capability_results": [
            {
                "id": "core",
                "status": "passed",
                "checks": ["Core contract"],
                "traceback": SECRET,
                "path": PRIVATE_ROOT,
            }
        ],
        "actual_size": {
            "source_lines": 60,
            "source_files": 2,
            "retained_percent": 60,
            "baseline_source_lines": 100,
            "target_percent": 50,
            "target_source_lines": 50,
            "estimated_source_lines": 60,
            "complete": True,
            "target_met": False,
            "added_files": [PRIVATE_ROOT + "/new.py"],
            "raw_stdout": SECRET,
        },
        "budget_status": "unmet",
        "issues": [SECRET],
        "tracebacks": [PRIVATE_ROOT],
        "warnings": [SECRET],
        "limitations": [PRIVATE_ROOT],
    }


def accepted_comparison():
    """What makes the fixture's verification the record of a comparison on which a job accepts its
    candidate (rewrite_stages.checks_accepted), as a view that states behavior acceptance has to
    be: the plan the comparison was made for, with its selection and the one check it ran, and
    that check's runs on the original and on the candidate. What is private beside them is
    dropped like everything else."""
    check = private_verification()["checks"][0]
    return {"plan": {"root": PRIVATE_ROOT, "stdout": SECRET, "selection": {"kept": ["app", "core"]},
                     "manifest": {"checks": [{"name": "Core contract", "capabilities": ["core"], "argv": [SECRET]}]}},
            "checks": [{**check, "baseline": {"status": "passed", "exit_code": 0, "stdout": SECRET},
                        "current": {"status": "passed", "exit_code": 0, "stderr": SECRET}}]}


def performance_summary():
    """result["performance"] of a delivered job with performance acceptance on, as its delivery
    writes it (performance_evidence.public): numbers and enums."""
    return {"status": "failed", "tolerance_percent": 20, "repetitions": 5, "benchmarks": 9, "criteria": 7,
            "passed": 5, "slower": 2, "error": 0, "timed_out": 0, "inconclusive": 0, "widened": 1,
            "largest_slower_percent": 43.0, "place": "slurm", "by_processor_time": 1,
            "capabilities": {"core": {"criteria": 2, "passed": 1, "slower": 1, "inconclusive": 0}},
            "not_criteria": {"total": 2, "by_reason": {"slowdown_not_detected": 1, "too_noisy": 1}},
            "leaves": {"measured": 4, "without_criteria": 2}, "repairs": {"used": 2, "max": 2},
            "rolled_back_optimizations": 0}


# What only the owner's record of a comparison holds: files, functions, the designers' sentences, samples, the node.
PERFORMANCE_PRIVATE = ("nanolize_contracts", "bench_parse", "count_writes", "test_one_write_per_record",
                       "SENTENCE-OF-THE-DESIGNER", "0.017125", "PRIVATE-CPU", "RecursionError")


def performance_record():
    """The owner's private record of one comparison (attempts/<n>/performance.json and the
    ``performance`` artifact), in the form performance.compare writes it."""
    contracts = "tests/nanolize_contracts/"
    return {"schema_version": 1, "operation": "performance_comparison", "status": "failed",
            "tolerance_percent": 20, "repetitions": 5, "contract_sha256": "c" * 64,
            "original_git_head": "a" * 40, "candidate_git_head": "b" * 40,
            "place": {"kind": "slurm", "node": {"machine": "x86_64", "system": "Linux", "python": "3.11.9", "cpu": "PRIVATE-CPU"}},
            "benchmarks": [
                {"id": "perf-1", "kind": "time", "capability": "core", "criterion": True, "status": "slower",
                 "file": contracts + "core/bench_parse.py", "function": "bench_parse_large",
                 "measures": "Parsing a large table, SENTENCE-OF-THE-DESIGNER.", "ratio": 1.43, "slower_percent": 43.0,
                 "noise_percent": 3.4, "allowed_percent": 20, "widened": False, "rounds": 5, "confirmed": True, "calls": 12,
                 # The seconds of equal code varied more than the tolerance there: the processor time decided.
                 "clock": "processor", "clocks": {"wall": {"ratio": 1.61, "noise_percent": 31.0},
                                                  "processor": {"ratio": 1.43, "noise_percent": 3.4}},
                 "seconds": {"original": 0.0173, "original_again": 0.0175, "candidate": 0.0247},
                 "samples": {"original": [0.017125], "original_again": [0.017525], "candidate": [0.024725]}},
                {"id": "perf-2", "kind": "time", "capability": "core", "criterion": False, "reason": "slowdown_not_detected",
                 "status": "measured", "file": contracts + "core/bench_parse.py", "function": "bench_parse_small",
                 "measures": "Parsing a small table, SENTENCE-OF-THE-DESIGNER.", "ratio": 1.02, "slower_percent": 2.0,
                 "clock": "wall"},
                {"id": "perf-3", "kind": "count", "capability": "extra", "criterion": True, "status": "slower",
                 "reason": "bound_exceeded", "file": contracts + "extra/count_writes.py",
                 "function": "test_one_write_per_record", "measures": "One write for a record, SENTENCE-OF-THE-DESIGNER."},
                {"id": "perf-4", "kind": "time", "capability": "core", "criterion": True, "status": "error",
                 "error_type": "RecursionError", "file": contracts + "core/bench_parse.py", "function": "bench_parse_deep",
                 "measures": "Parsing a nested table, SENTENCE-OF-THE-DESIGNER."}],
            "summary": {"benchmarks": 4, "criteria": 3, "passed": 0, "slower": 2, "error": 1, "timed_out": 0,
                        "inconclusive": 0, "not_criteria": 1, "widened": 0, "largest_slower_percent": 43.0},
            "duration_seconds": 233.1}


def rewrite_progress(**extra):
    """result["rewrite_progress"] as every job has it (rewrite_stages.public_progress), plus ``extra``."""
    return {"priority": "functionality_first", "author_attempts": 4, "repair_attempts": 1, "optimization_attempts": 0,
            "restorations": 0, "rejected_attempts": 0, "failed_optimizations": 0, "max_optimization_attempts": 2,
            "stop_reason": None, "accepted_candidate_available": True, "behavior_acceptance": "passed",
            "size_acceptance": "unmet", **extra}


def embedded_payload(document):
    if isinstance(document, bytes):
        document = document.decode("utf-8")
    match = re.search(
        r'<script id="nanolize-data" type="application/json">(.*?)</script>', document, re.S
    )
    return json.loads(match.group(1))


class PublicViewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = self.root / "view.html"

    def generate(self, plan=None, verification=None):
        write_capability_view(private_plan() if plan is None else plan, self.path, verification)

    def test_whitelist_drops_private_metadata_recursively_and_preserves_export_hash(self):
        original = private_plan()
        self.generate(original, private_verification())
        before = self.path.read_bytes()
        result = render_public_preview(self.path, EXPIRY)
        self.assertIsInstance(result, bytes)
        self.assertNotIn(PRIVATE_ROOT.encode(), result)
        self.assertNotIn(SECRET.encode(), result)
        self.assertNotIn(b"C:\\\\Users", result)
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(list(self.root.iterdir()), [self.path])
        data = embedded_payload(result)
        self.assertEqual(data["plan"]["manifest_sha256"], original["manifest_sha256"])
        self.assertNotIn("root", data["plan"])
        self.assertNotIn("plan", data["verification"])
        self.assertEqual(data["plan"]["capabilities"][0]["evidence"], ["README.md"])
        self.assertEqual(data["plan"]["capabilities"][1]["evidence"], ["examples/demo.py"])
        for check in data["plan"]["manifest"]["checks"]:
            self.assertEqual(set(check), {"name", "capabilities", "role"})
        self.assertEqual(
            set(data["verification"]["checks"][0]),
            {"name", "status", "scope", "role", "capabilities"},
        )
        self.assertEqual(data["verification"]["actual_size"]["source_lines"], 60)
        self.assertNotIn("added_files", data["verification"]["actual_size"])
        self.assertEqual(data["plan"]["checks"]["needs_adaptation"][0]["name"], "Combined contract")

    def test_original_html_and_scripts_are_discarded(self):
        self.generate()
        with self.path.open("a") as handle:
            handle.write(
                '<script>globalThis.OUTSIDE_EXECUTION=true;fetch("https://private.example/")</script>'
                '<img src="https://private.example/pixel" onerror="OUTSIDE_EXECUTION=true">'
            )
        document = render_public_preview(self.path, EXPIRY).decode()
        self.assertNotIn("OUTSIDE_EXECUTION", document)
        self.assertNotIn("private.example", document)
        self.assertEqual(document.count("<script"), 4)
        self.assertNotRegex(document, r"<(script|link)[^>]+(?:src|href)=")

    def test_published_labels_and_descriptions_are_not_guessed_or_redacted(self):
        plan = private_plan()
        label = "</script><script>globalThis.PUBLISHED_LABEL=true</script> 分类 ~/models"
        plan["name"] = label
        plan["capabilities"][1]["label"] = label
        plan["capabilities"][1]["description"] = "Run ~/models deliberately published text."
        self.generate(plan)
        document = render_public_preview(self.path, EXPIRY)
        data = embedded_payload(document)
        self.assertEqual(data["plan"]["name"], label)
        self.assertEqual(data["plan"]["capabilities"][1]["label"], label)
        self.assertEqual(
            data["plan"]["capabilities"][1]["description"],
            "Run ~/models deliberately published text.",
        )
        self.assertNotIn(b"</script><script>globalThis.PUBLISHED_LABEL", document)

    def test_local_paths_in_published_text_are_redacted(self):
        plan = private_plan()
        plan["goal"] = "Shrink /data/home/someone/repo and keep /tmp/cache."
        plan["capabilities"][1]["features"] = [{"label": "Load", "description": "Reads C:\\Users\\me\\x.py"}]
        self.generate(plan)
        document = render_public_preview(self.path, EXPIRY)
        data = embedded_payload(document)
        self.assertNotRegex(document.decode(), r"/data/home|Users")
        self.assertEqual(data["plan"]["goal"], "Shrink <path> and keep /tmp/cache.")
        self.assertEqual(data["plan"]["capabilities"][1]["features"][0]["description"], "Reads <path>")

    def test_a_local_path_after_a_typographic_quotation_mark_is_redacted_too(self):
        # Review: “/data/home/someone/repo” and ‘C:\Users\me\x.py’ stayed in the published page, though the same
        # paths in ASCII quotes were redacted. What is redacted runs on through the closing mark.
        plan = private_plan()
        plan["goal"] = "Shrink “/data/home/someone/repo” and keep “/tmp/cache”."
        plan["capabilities"][1]["features"] = [{"label": "Load", "description": "Reads ‘C:\\Users\\me\\x.py’ first"}]
        self.generate(plan)
        document = render_public_preview(self.path, EXPIRY)
        data = embedded_payload(document)
        self.assertNotRegex(document.decode(), r"/data/home|Users")
        self.assertEqual(data["plan"]["goal"], "Shrink “<path> and keep “/tmp/cache”.")
        self.assertEqual(data["plan"]["capabilities"][1]["features"][0]["description"], "Reads ‘<path> first")

    def test_public_preview_uses_the_same_page_assets_as_the_local_view(self):
        # The public page once lacked planner-theme.css; both pages now come from viewer.render_page.
        self.generate()
        theme = (ROOT / "src" / "nanolize" / "assets" / "planner-theme.css").read_text()
        local, public = self.path.read_text(), render_public_preview(self.path, EXPIRY).decode()
        style = lambda page: re.search(r"<style>(.*?)</style>", page, re.S).group(1)
        self.assertIn(theme, style(public))
        self.assertTrue(style(public).startswith(style(local)), "the public page only appends its banner style")
        scripts = lambda page: re.findall(r"<script>(.*?)</script>", page, re.S)
        self.assertEqual(scripts(public), scripts(local))

    def test_public_banner_and_expiry_are_visible_and_normalized_to_utc(self):
        self.generate()
        document = render_public_preview(self.path, "2030-01-02T12:04:05+09:00").decode()
        self.assertIn("TEMPORARY · PUBLIC", document)
        self.assertNotIn("LOCAL · OFFLINE", document)
        self.assertIn('data-nanolize-public="true"', document)
        self.assertIn('data-expires-at="2030-01-02T03:04:05+00:00"', document)
        self.assertIn("2030-01-02 03:04:05 UTC", document)
        self.assertIn("Anyone with this link", document)

    def test_invalid_expiry_is_rejected(self):
        self.generate()
        for expiry in [
            "2030-01-02",
            "2030-01-02T03:04:05",
            "</time><script>alert(1)</script>",
            None,
        ]:
            with self.subTest(expiry=expiry), self.assertRaises(ValueError):
                render_public_preview(self.path, expiry)

    def test_plain_files_and_arbitrary_json_scripts_are_rejected(self):
        samples = [
            "secret file",
            '<script id="nanolize-data" type="application/json">{}</script>',
            '<div id="capability-tree"></div><section id="automatic-sizing"></section>'
            '<script id="nanolize-data" type="text/javascript">{}</script>',
            # The budget slider page was replaced by automatic sizing; it is no longer a generated view.
            '<div id="capability-tree"></div><input id="budget-slider">'
            '<script id="nanolize-data" type="application/json">{"plan": {}}</script>',
        ]
        for sample in samples:
            self.path.write_text(sample)
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                render_public_preview(self.path, EXPIRY)

    def test_duplicate_data_script_and_duplicate_json_keys_are_rejected(self):
        self.generate()
        original = self.path.read_text()
        self.path.write_text(original + '<script id="nanolize-data" type="application/json">{}</script>')
        with self.assertRaises(ValueError):
            render_public_preview(self.path, EXPIRY)
        self.path.write_text(original.replace('"plan": {', '"plan": {}, "plan": {', 1))
        with self.assertRaises(ValueError):
            render_public_preview(self.path, EXPIRY)

    def test_bad_schema_and_graph_references_fail_closed(self):
        for mutation in [
            lambda plan: plan.update(schema_version=True),
            lambda plan: plan.update(operation="verify_repository"),
            lambda plan: plan.update(manifest_sha256="not-an-original-hash"),
            lambda plan: plan["capabilities"][1].update(depends_on=["missing"]),
            lambda plan: plan["capabilities"][0].update(parent="core"),
            lambda plan: plan["inventory"].update({PRIVATE_ROOT + "/secret.py": {"lines": 1}}),
        ]:
            with self.subTest(mutation=mutation):
                plan = private_plan()
                mutation(plan)
                target = self.root / ("case" + str(len(list(self.root.iterdir()))) + ".html")
                write_capability_view(private_plan(), target)
                document = target.read_text()
                document = re.sub(
                    r'(<script id="nanolize-data" type="application/json">).*?(</script>)',
                    lambda match: (
                        match.group(1)
                        + json.dumps({"plan": plan, "verification": None})
                        + match.group(2)
                    ),
                    document,
                    flags=re.S,
                )
                target.write_text(document)
                with self.assertRaises(ValueError):
                    render_public_preview(target, EXPIRY)

    def test_file_size_is_bounded_and_nonregular_inputs_do_not_block(self):
        self.generate()
        with patch("nanolize.public_view.MAX_HTML_BYTES", 32), self.assertRaises(ValueError):
            render_public_preview(self.path, EXPIRY)
        with self.assertRaises(ValueError):
            render_public_preview(self.root, EXPIRY)
        if hasattr(os, "mkfifo"):
            fifo = self.root / "pipe.html"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                render_public_preview(fifo, EXPIRY)

    def carried_plan(self):
        from nanolize.capabilities import plan_capabilities
        repository = self.root / "repository"
        repository.mkdir()
        (repository / "core.py").write_text("def value():\n    return 7\n")
        (repository / "other.py").write_text("def other():\n    return 8\n")
        (repository / "table.py").write_text("ROWS = [\n" + "".join("    %d,\n" % row for row in range(400)) + "]\n")
        (repository / "data.json").write_text(json.dumps({"rows": list(range(50))}))
        return plan_capabilities(repository, {
            "schema_version": 1, "name": "Carried table", "goal": "Keep the value",
            "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py", "table.py"]},
                             {"id": "other", "label": "Other", "paths": ["other.py"]}],
            "checks": [], "carry": ["table.py", "data.json"]})

    def test_a_carried_source_file_is_published_as_carried_and_the_view_passes_again(self):
        # Before (two runs): "Complete code token measurement omits source files", so the review
        # service could not start for any job whose manifest carries a source file.
        from nanolize import public_view
        plan = self.carried_plan()
        self.assertEqual(plan["size_measurement"]["excluded_files"]["table.py"]["category"], "carried")
        self.assertIn("table.py", plan["inventory"])
        self.generate(plan)
        published = embedded_payload(render_public_preview(self.path, EXPIRY))["plan"]
        measured = plan["size_measurement"]["excluded_files"]
        self.assertEqual(published["size_measurement"]["excluded_files"],
                         {name: {"category": "carried", "sha256": measured[name]["sha256"], "bytes": measured[name]["bytes"]}
                          for name in ("data.json", "table.py")})
        self.assertEqual(published["manifest"]["carry"], ["data.json", "table.py"])  # what the owner chose, beside it
        self.assertEqual(sorted(published["size_measurement"]["inventory"]), ["core.py", "other.py"])
        self.assertTrue(published["size_measurement"]["complete"])
        self.assertEqual(public_view._public_plan(published), published)
        # The pages' data says how much is carried. A view made from the plan alone knows the files and bytes.
        size = sum(measured[name]["bytes"] for name in ("data.json", "table.py"))
        self.assertEqual(published["carried_files"], {"files": 2, "bytes": size})

    def test_the_view_says_how_many_tokens_the_carried_files_leave_uncounted(self):
        # Carried by default, a data table is no longer the owner's deliberate choice: the review and public
        # pages' data says how many files are carried and how many tokens the size comparison leaves out.
        from nanolize import code_size, public_view
        from nanolize.capabilities import plan_capabilities
        plan = self.carried_plan()
        repository = self.root / "repository"
        uncarried = plan_capabilities(repository, {**plan["manifest"], "carry": []})["size_measurement"]
        expected = sum(uncarried["inventory"][name]["tokens"] for name in ("data.json", "table.py"))
        counted = code_size.carried_tokens(repository, plan["size_measurement"])
        self.assertEqual(counted, {"tokens": expected, "files": 2})
        self.assertEqual(plan["size_measurement"]["total_tokens"] + expected, uncarried["total_tokens"])
        public = public_view._public_plan(plan, counted)
        size = sum(entry["bytes"] for entry in plan["size_measurement"]["excluded_files"].values()
                   if entry["category"] == "carried")
        self.assertEqual(public["carried_files"], {"files": 2, "bytes": size, "tokens": expected, "counted_files": 2})
        self.assertEqual(public_view._public_plan(public), public)  # a published view passes again unchanged
        self.assertNotIn("carried_files", public_view._public_plan(
            plan_capabilities(repository, {**plan["manifest"], "carry": []})))
        # A carried file that is not text, is gone or was changed counts nothing; the others still do.
        (repository / "data.json").write_bytes(b"\x00\xff binary")
        (repository / "table.py").write_text("ROWS = []\n")
        self.assertEqual(code_size.carried_tokens(repository, plan["size_measurement"]), {"tokens": 0, "files": 0})
        self.assertIsNone(code_size.carried_tokens(repository, uncarried))
        # Numbers of other files, or more counted files than are carried, are not published.
        self.assertEqual(public_view._public_plan({**public, "carried_files": {**public["carried_files"], "files": 3}})
                         ["carried_files"], {"files": 2, "bytes": size})
        with self.assertRaisesRegex(ValueError, "more files than are carried"):
            public_view._public_plan(plan, {"tokens": 5, "files": 3})

    def test_the_view_says_why_files_are_kept_what_else_could_be_and_what_the_edition_leaves_out(self):
        # Before: a view dropped all of it. A review page that was published again (the gateway of a public
        # review, a snapshot) knew a kept file only as one that costs nothing, and named no candidate to keep
        # and no capability that its host had left out because nothing here can verify it.
        from nanolize import capabilities, code_size, public_view
        from nanolize.capabilities import plan_capabilities
        repository, base = self.root / "repository", self.carried_plan()["manifest"]
        plan = plan_capabilities(repository, {**base, "carry": ["table.py", "data.json", "other.py"], "carried_capabilities": [
            {"capability": "other", "reason": "kept_by_rule", "note": "numba.cuda.jit, the owner's words"}]}, excluded=[])
        overview = capabilities.carried_overview(plan, repository)
        candidates = [{"paths": ["native", "ext/fast.c"], "files": 3, "tokens": 120, "kind": "compiled", "by_rule": False,
                       "capabilities": ["core"], "hint": "compiled code under no declared input of a recipe"}]
        public = public_view._public_plan({**plan, "carried_files": overview, "carry_candidates": candidates},
                                          code_size.carried_tokens(repository, plan["size_measurement"]))
        kept = public["carried_files"]
        self.assertEqual((kept["selected"], kept["by_file"], kept["reasons"]),
                         (overview["selected"], overview["by_file"], {"other": "kept_by_rule"}))
        self.assertEqual((kept["selected"]["by_rule"], sorted(kept["selected"]["by_reason"]), sorted(kept["by_file"])),
                         (["other"], ["file_choice", "kept_by_rule"], ["data.json", "other.py", "table.py"]))
        self.assertEqual(public["carry_candidates"], candidates)
        self.assertNotIn("the owner's words", json.dumps(public))  # a note is its owner's, and a page may be shared
        # Each carried file with the reason it has by itself (review finding 3: a file the rule kept in a
        # capability that is kept in part), as the page reads a conversion's report; of the view's files only.
        files = [{"path": "table.py", "tokens": overview["by_file"]["table.py"], "reason": "data_table"},
                 {"path": "other.py", "reason": "kept_by_rule"}, {"path": "data.json"}]
        named = public_view._public_plan({**plan, "carried": {"files": [*files, {"path": "core.py", "reason": "kept_by_rule"}]}})
        self.assertEqual((named["carried"], public_view._public_plan(named)["carried"]), ({"files": files}, {"files": files}))
        with self.assertRaisesRegex(ValueError, "Invalid code"):
            public_view._public_plan({**plan, "carried": {"files": [{"path": "table.py", "reason": "Kept, I say"}]}})
        self.assertEqual(public_view._public_plan(public), public)  # published again, the view says the same
        self.generate(public)
        self.assertEqual(embedded_payload(render_public_preview(self.path, EXPIRY))["plan"]["carried_files"], kept)
        # Only what the view can hold to its own lists: a file it carries, a path of the repository, a
        # capability of the plan, a code. A local path in a hint is taken out like in every text of a view.
        for changed, message in (
                ({"carried_files": {**overview, "by_file": {"core.py": 5}}}, "a file the view does not carry"),
                ({"carried_files": {**overview, "reasons": {"absent": "kept_by_rule"}}}, "Invalid capability references"),
                ({"carried_files": {**overview, "reasons": {"other": "Because I said so"}}}, "Invalid code"),
                ({"carry_candidates": [{**candidates[0], "paths": ["/home/someone/native"]}]}, "none of the repository"),
                ({"carry_candidates": [{**candidates[0], "paths": ["../outside"]}]}, "none of the repository"),
                ({"carry_candidates": [{**candidates[0], "capabilities": ["absent"]}]}, "Invalid capability references"),
                ({"carry_candidates": [{**candidates[0], "kind": "Compiled code"}]}, "Invalid code")):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, message):
                public_view._public_plan({**plan, "carried_files": overview, **changed})
        hinted = public_view._public_plan({**plan, "carry_candidates": [
            {**candidates[0], "hint": "read /home/someone/checkout/native/fast.c"}]})["carry_candidates"][0]["hint"]
        self.assertEqual(hinted, "read <path>")
        # The plain paths an earlier report listed are no groups, and the page leaves them out too.
        self.assertNotIn("carry_candidates", public_view._public_plan({**plan, "carry_candidates": ["table.py"]}))
        # What a host left out before the review because nothing here can verify it: from the manifest (its
        # capability and reason, never its note), or as a receipt counts it, with its files and tokens.
        without = plan_capabilities(repository, {**base, "dropped_capabilities": [
            {"capability": "other", "reason": "needs_gpu", "note": "its tests ask for a card, the host's words"}]},
            excluded=["other"])
        bare = {key: value for key, value in without.items() if key != "dropped_capabilities"}
        self.assertEqual(public_view._public_plan(bare)["dropped_capabilities"], [{"capability": "other", "reason": "needs_gpu"}])
        counted = public_view._public_plan({**without, "dropped_capabilities": capabilities.dropped_report(without, notes=True)})
        self.assertEqual(public_view._public_plan(without)["dropped_capabilities"], counted["dropped_capabilities"])
        self.assertEqual(counted["dropped_capabilities"], [{
            "capability": "other", "reason": "needs_gpu", "group": "hardware", "when": "before_submit", "files": 1,
            "tokens": without["size_measurement"]["inventory"]["other.py"]["tokens"]}])
        self.assertNotIn("the host's words", json.dumps(counted))
        self.assertEqual(public_view._public_plan(counted), counted)
        self.assertNotIn("dropped_capabilities", public_view._public_plan(plan))
        # A review opened with every feature keeps a capability its host listed, so the plan counts none as
        # left out. The view names it all the same (its capability and reason), after the ones the plan
        # counts: a page opens with it unticked, and which of them are out is the page's selection's to say.
        ticked = plan_capabilities(repository, {**base, "dropped_capabilities": [
            {"capability": "other", "reason": "needs_gpu", "note": "the host's words"}]}, excluded=[])
        self.assertEqual((ticked["dropped_capabilities"], public_view._public_plan(ticked)["dropped_capabilities"]),
                         ([], [{"capability": "other", "reason": "needs_gpu"}]))
        self.assertEqual(public_view._public_plan(public_view._public_plan(ticked))["dropped_capabilities"],
                         [{"capability": "other", "reason": "needs_gpu"}])

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to run the page's script")
    def test_the_review_page_draws_what_a_review_publishes_of_kept_files_candidates_and_what_is_not_in_the_edition(self):
        # The page's rows were written against keys read in another package's working tree. This shows the page
        # the plan a review really publishes (the plan, capabilities.carried_overview, the candidates, the
        # manifest's dropped capabilities) of a review opened with every feature, and reads what it draws.
        from nanolize import capabilities, code_size, public_view
        from nanolize.capabilities import plan_capabilities
        repository, base = self.root / "repository", self.carried_plan()["manifest"]
        (repository / "gpu.py").write_text("def on_card():\n    return 9\n")
        plan = plan_capabilities(repository, {
            **base, "capabilities": [*base["capabilities"], {"id": "gpu", "label": "On a card", "paths": ["gpu.py"]}],
            "carry": ["table.py", "data.json", "other.py"],
            "carried_capabilities": [{"capability": "other", "reason": "kept_by_rule", "note": "the owner's words"}],
            "dropped_capabilities": [{"capability": "gpu", "reason": "needs_gpu", "note": "the host's words"}]}, excluded=[])
        candidates = [{"paths": ["native", "ext/fast.c"], "files": 3, "tokens": 120, "kind": "compiled", "by_rule": False,
                       "capabilities": ["core"], "hint": "compiled code under no declared input of a recipe"}]
        public = public_view._public_plan({**plan, "carried_files": capabilities.carried_overview(plan, repository),
                                           "carry_candidates": candidates},
                                          code_size.carried_tokens(repository, plan["size_measurement"]))
        script = """
const {openPage} = require(process.argv[1] + "/tests/viewer_page_harness.cjs");
const page = openPage(JSON.parse(require("fs").readFileSync(0, "utf8")));
const section = page.element("kept-original");
console.log(JSON.stringify({hidden: section.hidden,
  rows: section.querySelectorAll("li").map(item => [item.dataset.row, ...item.children.map(child => child.textContent)]),
  ticked: Object.fromEntries(["core", "other", "gpu"].map(id => [id, page.card(id).querySelector(".node-check").checked])),
  cards: Object.fromEntries(["core", "other", "gpu"].map(id => [id, page.card(id).querySelector(".node-footer").textContent])),
  label: page.text("scope-selection-label")}));
"""
        drawn = json.loads(subprocess.check_output(["node", "-e", script, str(ROOT)],
                                                   input=json.dumps({"plan": public, "verification": None}), text=True))
        self.assertFalse(drawn["hidden"])
        rows = drawn["rows"]
        self.assertEqual([row[0] for row in rows], ["kept", "kept", "kept", "candidate", "whole", "dropped"])
        # The groups by their reasons, as the view's ``reasons`` and ``by_file`` let the page say them.
        self.assertRegex(rows[0][2], r"^device kernel code · 1 file · [\d,]+ tokens · [\d.]+% of the source$")
        self.assertEqual(rows[0][3], "Reason: device kernel code that carry=auto found · Other")
        self.assertRegex(rows[1][2], r"^single files · 2 files · [\d,]+ tokens · [\d.]+% of the source$")
        self.assertRegex(rows[2][2], r"^all of it · 3 files · [\d,]+ tokens · [\d.]+% of the source$")
        self.assertEqual(rows[3][2:], ["compiled code without device source · native, ext/fast.c · 3 files · 120 tokens",
                                       "To keep it, write carry=native,ext/fast.c · compiled code under no declared input of a recipe"])
        self.assertEqual(rows[4][1], "Whole repository (of this selection)")
        self.assertRegex(rows[4][2], r"^can shrink to [\d.]+% at most$")
        self.assertEqual(rows[5][1:3], ["Not in this edition", "On a card · 1 file · %s tokens"
                                        % plan["size_measurement"]["inventory"]["gpu.py"]["tokens"]])
        self.assertIn("it needs a GPU that cannot be had", rows[5][3])
        self.assertNotIn("the host's words", json.dumps(drawn))
        # The review was opened with every feature, and the page opens with the listed capability unticked.
        self.assertEqual((plan["selection"]["kept"], drawn["ticked"], drawn["label"]),
                         (["core", "gpu", "other"], {"core": True, "other": True, "gpu": False}, "All features"))
        self.assertTrue(drawn["cards"]["gpu"].startswith("Not in this edition"))
        # (A capability with nothing left to rewrite says in its state that it is kept as the original's.)
        self.assertEqual(drawn["cards"]["other"], "Kept1 file kept as the original’s")

    def test_the_review_is_given_what_became_of_each_test_of_a_check_that_was_not_kept_as_written(self):
        from nanolize import public_view
        from nanolize.capabilities import plan_capabilities
        repository = self.root / "repository"
        repository.mkdir()
        (repository / "core.py").write_text("def value():\n    return 7\n")
        file = "tests/test_core.py"
        plan = plan_capabilities(repository, {
            "schema_version": 1, "name": "Value", "goal": "Keep the value",
            "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}],
            "checks": [{"name": "recovered-core", "argv": ["python", "-m", "pytest", "tests/test_nanolize_recovered_core.py"],
                        "capabilities": ["core"]}],
            "original_checks": [{
                "name": "core tests", "files": [file], "left_out": "split", "names": ["core._cache"],
                "check": {"name": "core tests", "argv": ["python", "-m", "pytest", file], "capabilities": ["core"]},
                "tests": [{"id": file + "::test_value", "coupled": False, "disposition": "recovered", "check": "recovered-core"},
                          {"id": file + "::test_again", "coupled": False, "disposition": "recovered", "check": "recovered-core"},
                          {"id": file + "::test_cache", "coupled": True, "disposition": "internal", "reason": "a cache"}]}]})
        public = public_view._public_plan(plan)
        self.assertEqual(public["original_checks"], [{"check": "original-check-1", "capabilities": ["core"], "left_out": "split",
                                                      "tests": 3, "functions": [0, 1, 2]}])
        self.assertEqual(public["original_tests"], ["criterion", "criterion", "set_aside"])
        # The check that runs the criteria, by what the page needs of it: no name.
        self.assertEqual((public["original_runs"], public["original_runners"]),
                         ([0, 0, None], [{"capabilities": ["core"], "recovered": False}]))
        self.assertFalse(any(word in json.dumps(public["original_checks"]) for word in ("core tests", "test_value", "_cache")))
        self.assertEqual(public_view._public_plan(public), public)  # a published view passes again unchanged
        with self.assertRaises(ValueError):
            public_view._public_plan({**public, "original_tests": ["criterion"]})
        with self.assertRaises(ValueError):
            public_view._public_plan({**public, "original_runners": [{"capabilities": ["nowhere"], "recovered": False}]})

    def test_a_published_check_says_when_it_is_pinned(self):
        # The browser's planner reads the published plan: without the mark it counted a pinned check as coverage.
        from nanolize import public_view
        checks = [{"name": "kept", "capabilities": ["core"], "role": "contract", "pinned": True, "argv": ["x"]},
                  {"name": "plain", "capabilities": ["core"], "pinned": False}]
        self.assertEqual(public_view._public_checks(checks, {"core"}),
                         [{"name": "kept", "capabilities": ["core"], "role": "contract", "pinned": True},
                          {"name": "plain", "capabilities": ["core"], "role": "original"}])

    def test_a_published_check_says_when_it_runs_recovered_tests_and_leaves_with_a_capability_it_declares(self):
        # The browser's planner reads the published plan, and has to place such a check as the plan does:
        # retired, not in need of an adaptation, where the selection leaves one of its capabilities out.
        from nanolize import public_view
        recovered = "tests/test_nanolize_recovered_test_a.py"
        checks = [{"name": "recovered-test_a", "capabilities": ["core", "extra"], "role": "contract", "argv": ["x"],
                   "test_nodes": [recovered]},
                  {"name": "designed", "capabilities": ["core"], "role": "contract",
                   "test_nodes": ["tests/nanolize_contracts/core/test_a.py"]},
                  {"name": "owners", "capabilities": ["core", "extra"]}]
        published = public_view._public_checks(checks, {"core", "extra"})
        self.assertEqual(published, [
            {"name": "recovered-test_a", "capabilities": ["core", "extra"], "role": "contract", "recovered": True},
            {"name": "designed", "capabilities": ["core"], "role": "contract"},
            {"name": "owners", "capabilities": ["core", "extra"], "role": "original"}])
        # Published again (a page made from a published plan), the mark stays.
        self.assertEqual(public_view._public_checks(published, {"core", "extra"}), published)
        scope = public_view._scope(published, {"core"})
        self.assertEqual({group: [check["name"] for check in found] for group, found in scope.items()},
                         {"retained": ["designed"], "retired": ["recovered-test_a"], "needs_adaptation": ["owners"]})

    def test_only_what_the_manifest_carries_is_carried_and_nothing_else_is_missing(self):
        from nanolize.public_view import _public_measurement, _public_plan
        plan = self.carried_plan()
        inventory, size, carry = plan["inventory"], plan["size_measurement"], plan["manifest"]["carry"]
        carried = size["excluded_files"]["table.py"]

        def refused(message, carry=carry, **changes):
            with self.subTest(message=message, changes=sorted(changes)), self.assertRaisesRegex(ValueError, message):
                _public_measurement({**size, **changes}, inventory, carry)

        def excluded(**entries):
            return {"excluded_files": {**size["excluded_files"], **entries}}

        refused("carry", excluded_files={})
        refused("carry", **excluded(**{"table.py": {**carried, "category": "documentation"}}))
        refused("differs from source mapping", **excluded(**{"table.py": {**carried, "sha256": "0" * 64}}))
        refused("Invalid", excluded_files=["table.py"])
        refused("Invalid", carry="table.py")
        refused("Invalid", carry=["../table.py", "data.json"])
        # Review: a measured source file moved among the carried ones, with the totals lowered to match, was
        # accepted as a complete measurement; so was a carried name that is a file of nothing.
        other = size["inventory"]["other.py"]
        moved = {"inventory": {name: entry for name, entry in size["inventory"].items() if name != "other.py"},
                 "source_tokens": size["source_tokens"] - other["tokens"], "total_tokens": size["total_tokens"] - other["tokens"],
                 **excluded(**{"other.py": {"category": "carried", "sha256": other["sha256"], "bytes": other["bytes"]}})}
        refused("carry", **moved)
        refused("carry", **excluded(**{"ghost/secret_name.bin": {"category": "carried", "sha256": "a" * 64, "bytes": 5}}))
        refused("carry", carry=[*carry, "other.py"])
        refused("both measured and carried", carry=[*carry, "core.py"], **excluded(**{"core.py": {
            "category": "carried", "sha256": size["inventory"]["core.py"]["sha256"], "bytes": 1}}))
        with self.assertRaisesRegex(ValueError, "carry"):
            _public_plan({**plan, "size_measurement": {**size, **moved}})
        with self.assertRaisesRegex(ValueError, "carry"):
            _public_plan({**plan, "manifest": {**plan["manifest"], "carry": ["table.py"]}})
        # Other exclusions (tests, documentation) stay private, and an entry says no more than hash and size.
        public = _public_measurement(excluded(**{"notes.md": {"category": "documentation", "sha256": "1" * 64, "bytes": 3},
                                                 "table.py": {**carried, "note": "/home/alice/x"}}) | {
            key: value for key, value in size.items() if key != "excluded_files"}, inventory, carry)
        self.assertEqual({name: sorted(entry) for name, entry in public["excluded_files"].items()},
                         {"data.json": ["bytes", "category", "sha256"], "table.py": ["bytes", "category", "sha256"]})

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to check the public graph")
    def test_a_carried_file_costs_nothing_in_the_page_that_shows_the_plan(self):
        # Review: no page asset read the carried files, so a capability that maps one showed no token count.
        plan = self.carried_plan()
        self.generate(plan)
        published = embedded_payload(render_public_preview(self.path, EXPIRY))["plan"]
        script = """
const fs = require('node:fs'), path = require('node:path'), assets = process.argv[1];
const plan = JSON.parse(fs.readFileSync(0, 'utf8'));
const graph = require(path.join(assets, 'progressive-graph.js')), {buildNodes} = require(path.join(assets, 'function-tree.js'));
const understanding = require(path.join(assets, 'understanding-graph.js'));
const index = graph.createIndex(buildNodes(plan.capabilities)), kept = new Set(plan.selection.kept);
process.stdout.write(JSON.stringify({summary: graph.summarize(plan, index, 'core', kept, plan.locked || []).tokens,
                                     cost: understanding.sourceCost(plan, 'core')}));
"""
        for payload in (plan, published):
            shown = json.loads(subprocess.check_output(["node", "-e", script, str(ROOT / "src/nanolize/assets")],
                                                       input=json.dumps(payload), text=True))
            tokens = plan["size_measurement"]["inventory"]["core.py"]["tokens"]
            self.assertEqual((shown["summary"], shown["cost"]["mapped"]), (tokens, tokens))
            self.assertEqual(sum(shown["cost"][key] for key in ("unique", "shared", "protected")), tokens)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to check the public graph")
    def test_pruned_data_still_supports_budget_pins_and_original_hash_exports(self):
        self.generate(verification=private_verification())
        data = embedded_payload(render_public_preview(self.path, EXPIRY))
        script = """
const fs = require('node:fs'), assert = require('node:assert/strict');
const planner = require(process.argv[1]), payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const p = payload.plan, initial = planner.planCapabilities(p);
assert.deepEqual(initial.selection.kept, ['app', 'core']);
assert.equal(initial.status, 'rewrite_planned');
assert.equal(initial.checks.needs_adaptation[0].name, 'Combined contract');
const pinned = planner.planCapabilities(p, {locked: ['extra'], excluded: [], retainPercent: 50});
assert.deepEqual(pinned.selection.kept, ['app', 'core', 'extra']);
assert.equal(pinned.minimum.source_lines, 100);
const exported = {schema_version:1, manifest_sha256:p.manifest_sha256,
  retain_percent:50, locked:pinned.locked, excluded:pinned.excluded};
process.stdout.write(JSON.stringify(exported));
"""
        exported = subprocess.check_output(
            ["node", "-e", script, str(ROOT / "src/nanolize/assets/planner.js")],
            input=json.dumps(data),
            text=True,
            timeout=20,
        )
        self.assertEqual(
            json.loads(exported),
            {
                "schema_version": 1,
                "manifest_sha256": "b" * 64,
                "retain_percent": 50,
                "locked": ["extra"],
                "excluded": [],
            },
        )


DIAGNOSTIC = "diagnostic-text-that-no-page-shows"  # a diagnostic is counted on a page, never quoted


def structure_block():
    """A manifest's structure block of schema_version 2, as understanding.py writes it for a manifest
    bound to an index, with the capabilities of private_plan()."""
    return {
        "schema_version": 2,
        "provider": "codegraph",
        "review_status": "owner_reviewed",
        "behavior_verified": False,
        "graph_sha256": "c" * 64,
        "tool": {"version": "1.6.4", "extraction_version": "29"},
        "source": {"git_head": "a" * 40, "content_sha256": "d" * 64,
                   "files": {"src/core.py": "1" * 64, "src/cache.py": "2" * 64, "src/unmapped.py": "3" * 64}},
        "ownership_sha256": "e" * 64,
        "nodes": [{"capability_id": "app", "kind": "capability", "files": 0, "indexed_files": 0, "symbols": 0},
                  {"capability_id": "core", "kind": "capability", "files": 1, "indexed_files": 1, "symbols": 6},
                  {"capability_id": "extra", "kind": "capability", "files": 1, "indexed_files": 0, "symbols": 0}],
        "relations": [{"source": "extra", "target": "core", "kind": "related", "evidence": "extracted",
                       "counts": {"imports": 2, "calls": 3}, "from_init": 1, "modules": 1}],
        "coverage": {"source_files": 3, "mapped_source_files": 2, "unmapped_source_files": 1, "unindexed_source_files": 1},
        "diagnostics": [{"code": "unindexed_source", "message": PRIVATE_ROOT + "/src/cache.py " + DIAGNOSTIC}],
    }


PUBLIC_BLOCK = {
    "schema_version": 2, "provider": "codegraph", "review_status": "owner_reviewed", "behavior_verified": False,
    "tool": {"version": "1.6.4"},
    "nodes": [{"capability_id": "app", "kind": "capability", "files": 0, "indexed_files": 0, "symbols": 0},
              {"capability_id": "core", "kind": "capability", "files": 1, "indexed_files": 1, "symbols": 6},
              {"capability_id": "extra", "kind": "capability", "files": 1, "indexed_files": 0, "symbols": 0}],
    "relations": [{"source": "extra", "target": "core", "kind": "related", "evidence": "extracted",
                   "counts": {"imports": 2, "calls": 3}, "from_init": 1, "modules": 1}],
    "coverage": {"source_files": 3, "mapped_source_files": 2, "unmapped_source_files": 1, "unindexed_source_files": 1},
    "diagnostic_count": 1,
}
EARLIER_BLOCK = {  # what an earlier version wrote from another tool's graph
    "schema_version": 1, "provider": "graphify", "review_status": "owner_reviewed", "behavior_verified": False,
    "graph_sha256": "c" * 64, "graph_schema_version": 1, "graphify_version": "0.9.111",
    "source": {"git_head": "a" * 40, "content_sha256": "d" * 64, "files": {"src/core.py": "1" * 64}},
    "nodes": [{"capability_id": "core", "graph_ids": [SECRET], "kind": "community"}],
    "relations": [{"source": "extra", "target": "core", "kind": "related", "evidence": "inferred"}],
    "coverage": {"source_files": 3, "mapped_source_files": 2, "unmapped_source_files": 1},
    "diagnostics": [{"code": "community_draft", "message": SECRET}],
}


def bound_plan(block=None):
    """private_plan() with a structure block, where a plan has it: in its manifest and beside it."""
    plan = private_plan()
    plan["manifest"]["understanding"] = structure_block() if block is None else block
    plan["understanding"] = json.loads(json.dumps(plan["manifest"]["understanding"]))
    return plan


class PublicStructureBlockTests(unittest.TestCase):
    """A manifest bound to a structure index carries a block. A page is given a whitelist of it, by name."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.views = 0

    def published(self, plan, document=False):
        self.views += 1
        path = Path(self.temporary.name) / ("view-%d.html" % self.views)
        write_capability_view(plan, path)
        public = render_public_preview(path, EXPIRY)
        return public if document else embedded_payload(public)["plan"]

    def test_a_block_is_published_as_a_whitelist_by_name(self):
        # Before: the projection accepted the one provider "graphify" and schema 1, so a manifest bound to the
        # new index had no page at all ("Invalid understanding metadata in nanolize view").
        from nanolize import public_view
        plan = bound_plan()
        # What a block must never hand a page, whoever put it there: examples, hint pairs, the names of files
        # the index lacks (they belong to the private binding report), and anything nobody named.
        private = plan["manifest"]["understanding"]
        private["relations"][0]["sites"] = [{"path": "src/cache.py", "line": 7, "kind": "calls", "to": "src/core.py", "name": SECRET}]
        private["nodes"][1]["symbol_names"] = [SECRET]
        private.update(hints={"extra -> core": {"sites": [SECRET]}}, not_indexed=[PRIVATE_ROOT + "/run.sh"], binding_report=PRIVATE_ROOT)
        plan["understanding"] = json.loads(json.dumps(private))
        document = self.published(plan, document=True)
        for hidden in (SECRET, PRIVATE_ROOT, DIAGNOSTIC, "c" * 64, "d" * 64, "e" * 64, "1" * 64, "extraction_version",
                       "ownership_sha256", "graph_sha256", "symbol_names", "binding_report"):
            self.assertNotIn(hidden.encode(), document, hidden)
        # Three private keys' names are words the page's script knows (on its owner's machine a review's page asks
        # its own service for the places, the hint pairs and the files without an index entry; a scope check
        # counts "sites"): those names are looked for in the page's data.
        data = json.dumps(embedded_payload(document))
        for hidden in ("not_indexed", '"sites"', '"hints"'):
            self.assertNotIn(hidden, data, hidden)
        published = embedded_payload(document)["plan"]
        self.assertEqual(published["understanding"], PUBLIC_BLOCK)
        self.assertEqual(published["manifest"]["understanding"], PUBLIC_BLOCK)
        # What is published passes again unchanged: a public page can be previewed, a review served twice.
        self.assertEqual(public_view._public_plan(published), published)
        self.assertEqual(public_view._public_understanding(PUBLIC_BLOCK, {"app", "core", "extra"}), PUBLIC_BLOCK)
        # A plan without a block publishes none, as it always did.
        self.assertNotIn("understanding", self.published(private_plan()))
        self.assertNotIn("understanding", self.published(private_plan())["manifest"])

    def test_a_block_written_by_an_earlier_version_is_reported_and_is_no_error(self):
        # A view that an earlier version saved holds a block of schema_version 1, private or already published.
        # Previewed again it must still become a page, and nothing of the old graph is published with it. (Where
        # a manifest is planned, a review started or a report made, such a block is refused before any page.)
        from nanolize import public_view
        document = self.published(bound_plan(json.loads(json.dumps(EARLIER_BLOCK))), document=True)
        self.assertNotIn(SECRET.encode(), document)
        self.assertNotIn(b"graphify", json.dumps(embedded_payload(document)).encode())
        published = embedded_payload(document)["plan"]
        self.assertEqual(published["understanding"], {"schema_version": 1, "earlier_version": True})
        self.assertEqual(published["manifest"]["understanding"], {"schema_version": 1, "earlier_version": True})
        self.assertEqual(public_view._public_plan(published), published)
        # Whatever such a block holds: it is not read. The earlier tool's name marks one as its version does,
        # by the two conditions under which a manifest's block is refused as an earlier one.
        for block in ({"schema_version": 1, "nodes": SECRET}, {"provider": "graphify", "relations": SECRET},
                      {"schema_version": 2, "provider": "graphify"}, {"schema_version": 1.0}):
            self.assertEqual(public_view._public_understanding(block, set()), {"schema_version": 1, "earlier_version": True})
        with self.assertRaises(ValueError):  # a truth value is no version: such a block is no earlier one, and no block
            public_view._public_understanding({"schema_version": True, "provider": "graphify"}, set())

    def test_a_malformed_block_fails_closed(self):
        from nanolize.public_view import _public_understanding
        known = {"app", "core", "extra"}
        self.assertEqual(_public_understanding(structure_block(), known), PUBLIC_BLOCK)

        def relation(**changes):
            return lambda block: block["relations"][0].update(changes)

        def node(**changes):
            return lambda block: block["nodes"][1].update(changes)
        cases = {
            "no block": lambda block: block.clear(),
            "a later schema": lambda block: block.update(schema_version=3),
            "a schema that is no integer": lambda block: block.update(schema_version=True),
            "another provider": lambda block: block.update(provider="another-index"),
            "no provider": lambda block: block.pop("provider"),
            "no schema": lambda block: block.pop("schema_version"),
            "a draft": lambda block: block.update(review_status="draft"),
            "a status that is no text": lambda block: block.update(review_status=[]),
            "no tool": lambda block: block.pop("tool"),
            "a tool version that is text of any kind": lambda block: block.update(tool={"version": "1.6.4 " + PRIVATE_ROOT}),
            "a tool version that is no text": lambda block: block.update(tool={"version": 164}),
            "a tool version of 51 characters": lambda block: block.update(tool={"version": "1" * 51}),
            "nodes that are no list": lambda block: block.update(nodes={}),
            "a node of an unknown capability": node(capability_id="absent"),
            "a node listed twice": lambda block: block["nodes"].append(dict(block["nodes"][0])),
            "a node kind of the earlier version": node(kind="community"),
            "a node kind that is no text": node(kind={}),
            "a node without a count": lambda block: block["nodes"][1].pop("symbols"),
            "a node count that is no whole number": node(files=1.5),
            "a node count that is negative": node(symbols=-1),
            "a node count that is a truth value": node(indexed_files=True),
            "more indexed files than files": node(files=1, indexed_files=2),
            "relations that are no list": lambda block: block.update(relations="none"),
            "a relation to an unknown capability": relation(target="absent"),
            "a relation of a capability to itself": relation(target="extra"),
            "a second relation of one ordered pair": lambda block: block["relations"].append(dict(block["relations"][0])),
            "a relation kind that is none": relation(kind="calls"),
            "a relation kind a bind does not write": relation(kind="depends_on"),
            "a relation kind that is no text": relation(kind=[]),
            "evidence that is none": relation(evidence="certain"),
            "evidence a bind does not write": relation(evidence="inferred"),
            "evidence that is no text": relation(evidence={}),
            "a relation without counts": lambda block: block["relations"][0].pop("counts"),
            "a relation that counts nothing": relation(counts={}),
            "counts that are no object": relation(counts=[["imports", 2]]),
            "more references in an __init__.py than references": relation(from_init=6),
            "more whole-module imports than references": relation(modules=6),
            "a count of a kind the index does not have": relation(counts={"imports": 1, "contains": 4}),
            "a count of zero": relation(counts={"imports": 0}),
            "a count that is text": relation(counts={"imports": "2"}),
            "a count that is negative": relation(counts={"calls": -1}),
            "a relation without from_init": lambda block: block["relations"][0].pop("from_init"),
            "modules that is no number": relation(modules=None),
            "no coverage": lambda block: block.pop("coverage"),
            "coverage without the new count": lambda block: block["coverage"].pop("unindexed_source_files"),
            "coverage that does not add up": lambda block: block["coverage"].update(mapped_source_files=3),
            "more unindexed files than files": lambda block: block["coverage"].update(unindexed_source_files=4),
            "diagnostics that are no list": lambda block: block.update(diagnostics="none"),
        }
        for name, mutate in cases.items():
            block = structure_block()
            mutate(block)
            with self.subTest(name), self.assertRaises(ValueError):
                _public_understanding(block, known)
        # The two directions of one pair are two relations, and a version may be as long as a bind allows.
        block = structure_block()
        block["relations"].append({"source": "core", "target": "extra", "kind": "related", "evidence": "extracted",
                                   "counts": {"references": 1}, "from_init": 1, "modules": 0})
        block["tool"]["version"] = "1" * 50
        self.assertEqual(len(_public_understanding(block, known)["relations"]), 2)
        # A block that differs from its manifest's is refused as before.
        plan = bound_plan()
        plan["understanding"]["relations"] = []
        with self.assertRaisesRegex(ValueError, "differs from the reviewed manifest"):
            self.published(plan)

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to run the page's script")
    def test_the_page_draws_what_the_projection_publishes(self):
        # The provider's name was written three times: where the block is made, in this projection and in the
        # page's script, which turned the relationship view on by it. Changed in Python alone, the page lost
        # the graph view, the summary and the submit gate, and no test that runs in CI failed: none showed a
        # page what the projection really writes. This one does, without a browser
        # (tests/viewer_page_harness.cjs runs viewer.js over a stand-in for the document).
        def shown(plan, *inspect):
            return json.loads(subprocess.check_output(["node", str(ROOT / "tests" / "viewer_page_harness.cjs"), *inspect],
                                                      input=json.dumps({"plan": plan, "verification": None}), text=True))
        private = bound_plan()
        for name, plan in (("the published plan", self.published(bound_plan())), ("the plan of a view written to a file", private)):
            with self.subTest(name):
                page = shown(plan, "extra")
                self.assertEqual(page["errors"], [])
                self.assertTrue(page["graphControlsShown"], "the page hides the tree/graph switch for a bound manifest")
                self.assertEqual((page["viewModeBefore"], page["viewModeAfterSwitch"]), ("tree", "graph"))
                self.assertTrue(page["summaryShown"])
                self.assertIn("codegraph 1.6.4", page["summaryText"])
                self.assertIn("1 source file without an index entry", page["summaryText"])
                self.assertNotIn(DIAGNOSTIC, json.dumps(page))  # also in a view written to a file, which holds the block whole
                related = [edge for edge in page["edges"] if edge["kind"] == "related"]
                self.assertEqual([(edge["source"], edge["target"], edge["references"]) for edge in related], [("extra", "core", 5)])
                self.assertIn("2 imports · 3 calls · 1 written in an __init__.py · 1 whole-module import", related[0]["title"])
                self.assertEqual(page["inspected"]["extra"]["FILES · 1"],
                                 "0 of 1 file indexed · 0 symbols · a file without an index entry has no relationship drawn.\nsrc/cache.py")
                self.assertIn("This capability references it: 2 imports · 3 calls", page["inspected"]["extra"]["RELATED CAPABILITIES"])
        # A plan without a block, and one whose block an earlier version wrote: a tree, and for the latter a notice.
        plain = shown(self.published(private_plan()))
        self.assertEqual((plain["errors"], plain["graphControlsShown"], plain["viewModeAfterSwitch"], plain["notice"]), ([], False, "tree", ""))
        self.assertIn("This plan is not bound to a structure index: references between capabilities are not shown.", plain["notes"])
        earlier = shown(self.published(bound_plan(json.loads(json.dumps(EARLIER_BLOCK)))))
        self.assertEqual((earlier["errors"], earlier["graphControlsShown"], earlier["viewModeAfterSwitch"]), ([], False, "tree"))
        self.assertIn("written by an earlier version of nanolize and is not shown", earlier["notice"])


class PublicPerformanceTests(unittest.TestCase):
    """Performance acceptance is an owner switch. A job that has it on publishes what it measured as
    numbers and enums; a job without it publishes what it always did."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.views = 0

    def published(self, **verification):
        """The public verification of a view whose verification has ``verification`` added. The
        comparison is one a job accepts its candidate on (accepted_comparison): a view that states
        behavior acceptance is published only of such a record."""
        self.views += 1
        path = Path(self.temporary.name) / ("view-%d.html" % self.views)
        write_capability_view(private_plan(), path, {**private_verification(), **accepted_comparison(), **verification})
        return embedded_payload(render_public_preview(path, EXPIRY))["verification"]

    def test_a_job_with_performance_acceptance_publishes_what_it_measured_and_what_it_spent(self):
        summary = performance_summary()
        shown = self.published(performance=summary, rewrite_progress=rewrite_progress(
            performance_acceptance="not_preserved", performance_repair_attempts=2, max_performance_repairs=2))
        self.assertEqual(shown["performance"], summary)
        progress = shown["rewrite_progress"]
        self.assertEqual((progress["performance_acceptance"], progress["performance_repair_attempts"],
                          progress["max_performance_repairs"]), ("not_preserved", 2, 2))
        # The fields every job has are there as before, and performance stands between behavior and size.
        self.assertEqual((progress["behavior_acceptance"], progress["size_acceptance"], progress["repair_attempts"]),
                         ("passed", "unmet", 1))
        self.assertEqual(list(progress)[-4:], ["performance_acceptance", "performance_repair_attempts",
                                              "max_performance_repairs", "size_acceptance"])

    def test_only_the_numbers_and_enums_of_a_performance_summary_are_published(self):
        # A delivery writes the summary. Whatever else stands in it, and a whole private record put in
        # its place, publishes no file, function, sentence or sample of a benchmark.
        summary = performance_summary()
        polluted = {**summary, "files": [PRIVATE_ROOT + "/tests/nanolize_contracts/core/bench_parse.py"],
                    "reason": PRIVATE_ROOT, "place": {"kind": "slurm", "node": {"cpu": "PRIVATE-CPU"}},
                    "capabilities": {**summary["capabilities"], "tests/nanolize_contracts/core/bench_parse.py":
                                     {"criteria": 1, "passed": 1, "slower": 0, "inconclusive": 0}},
                    "not_criteria": {"total": 2, "by_reason": {"too_noisy": 2, PRIVATE_ROOT: 1}}}
        shown = self.published(performance=polluted)["performance"]
        self.assertEqual(shown, {**{key: value for key, value in summary.items() if key != "place"},
                                 "not_criteria": {"total": 2, "by_reason": {"too_noisy": 2}}})
        record = self.published(performance=performance_record())
        self.assertEqual(record["performance"], {"status": "failed", "tolerance_percent": 20, "repetitions": 5})
        for private in (*PERFORMANCE_PRIVATE, PRIVATE_ROOT):
            self.assertNotIn(private, json.dumps([shown, record]))

    def test_a_job_that_measures_what_the_project_declares_publishes_its_claims_and_one_that_declares_none_says_so(self):
        # A job measures what the project itself declares: its delivery lists the project's claims with the words of
        # the project's own documents (performance_evidence.claim_rows), which a page shows; whatever else stands
        # in a claim's row is dropped. A project that declares none is published as that, in the summary and in
        # the progress: neither passed nor a gap.
        from nanolize.performance_evidence import claim_rows
        claim = {"id": "train-speed", "device": "gpu", "status": "measured", "compared": True, "gpus": 1, "outcome": "slower",
                 "capability": "core", "source": {"file": "docs/speed.md", "line": 7, "quote": "Trains in two hours on 8 GPUs"},
                 "kind": "statement", "measures": "One training step.", "claimed_gpus": 8, "criteria": 1}
        unmeasured = {"id": "eval-speed", "device": "gpu", "status": "not_measured", "gpus": 0, "reason": "no_gpu_available",
                      "capability": "core", "source": {"file": "README.md", "line": 30, "quote": "Evaluation is fast"},
                      "kind": "statement", "measures": "One evaluation pass."}
        summary = {**performance_summary(), "scope": "declared", "claims": [claim, unmeasured], "gpu_models": ["Model A 80GB"]}
        polluted = {**summary, "claims": [{**claim, "benchmarks": ["perf-1"], "function": "bench_parse_large", "node": PRIVATE_ROOT},
                                          {**unmeasured, "source": {**unmeasured["source"], "file": PRIVATE_ROOT + "/README.md"}}]}
        shown = self.published(performance=polluted)["performance"]
        # The rows as a page may show them (claim_rows): what the owner said of each claim and how it ended.
        self.assertEqual(shown["claims"], claim_rows([claim, {**unmeasured, "source": {"line": 30, "quote": "Evaluation is fast"}}]))
        self.assertEqual([(row["id"], row["status"], row["source"], row["measures"]) for row in shown["claims"]], [
            ("train-speed", "measured", claim["source"], "One training step."),
            ("eval-speed", "not_measured", {"line": 30, "quote": "Evaluation is fast"}, "One evaluation pass.")])
        self.assertEqual((shown["claims"][0]["outcome"], shown["claims"][0]["claimed_gpus"], shown["claims"][1]["reason"]),
                         ("slower", 8, "no_gpu_available"))
        for row in shown["claims"]:
            self.assertFalse({"benchmarks", "function", "node"} & set(row), row)
        self.assertEqual((shown["scope"], shown["gpu_models"]), ("declared", ["Model A 80GB"]))
        self.assertNotIn(PRIVATE_ROOT, json.dumps(shown))
        undeclared = self.published(
            performance={"status": "not_declared", "tolerance_percent": 20, "repetitions": 5, "benchmarks": 0, "criteria": 0,
                         "scope": "declared", "claims": [], "repairs": {"used": 0, "max": 2}},
            rewrite_progress=rewrite_progress(performance_acceptance="not_declared", performance_repair_attempts=0,
                                              max_performance_repairs=2))
        self.assertEqual((undeclared["performance"]["status"], undeclared["performance"]["claims"]), ("not_declared", []))
        self.assertEqual(undeclared["rewrite_progress"]["performance_acceptance"], "not_declared")

    def test_a_progress_that_names_no_known_performance_outcome_is_refused(self):
        with self.assertRaisesRegex(ValueError, "performance acceptance"):
            self.published(rewrite_progress=rewrite_progress(performance_acceptance=PRIVATE_ROOT))
        with self.assertRaisesRegex(ValueError, "numeric"):
            self.published(rewrite_progress=rewrite_progress(performance_acceptance="passed",
                                                             performance_repair_attempts="2"))

    def test_a_job_without_performance_acceptance_publishes_no_performance_field(self):
        # Off is the absence of the data: no placeholder, and the progress has the fields it always had.
        shown = self.published(rewrite_progress=rewrite_progress())
        self.assertEqual(list(shown["rewrite_progress"]), [
            "priority", "author_attempts", "repair_attempts", "optimization_attempts", "restorations", "rejected_attempts",
            "failed_optimizations", "max_optimization_attempts", "stop_reason", "accepted_candidate_available",
            "behavior_acceptance", "size_acceptance"])
        self.assertNotIn("performance", json.dumps(shown))
        # Nor does a record that is no summary of a comparison publish anything.
        for value in (None, {}, {"status": "not_evaluated", "reason": "no_contract"}, "passed", [performance_summary()]):
            self.assertNotIn("performance", self.published(performance=value))
        self.assertEqual(self.published(), self.published(performance=None))


class PublicCriteriaTests(unittest.TestCase):
    """A check that is no criterion of the candidate is published with why, as a code."""
    setUp = PublicPerformanceTests.setUp
    published = PublicPerformanceTests.published

    def test_why_a_check_is_no_criterion_is_published_as_a_code_and_nothing_else_of_the_list_is(self):
        listed = [{"name": "Core contract", "reason": "flaky_on_original", "output": SECRET}]
        (check,) = accepted_comparison()["checks"]
        shown = self.published(checks=[{**check, "status": "unverified"}], not_criteria=listed)
        self.assertEqual([check.get("not_criterion") for check in shown["checks"]], ["flaky_on_original"])
        self.assertNotIn(SECRET, json.dumps(shown))
        # Only beside a status a comparison leaves such a check in: no page says of a check that passed,
        # or that regressed, that the original does not pass it the same way twice.
        for status in ("passed", "regressed", "preexisting_failure"):
            with self.subTest(status=status):
                self.assertNotIn("not_criterion", json.dumps(self.published(checks=[{**check, "status": status}], not_criteria=listed)))
        # A view may carry anything in the list's place: what is no record of a check with a known reason
        # is not read, and breaks nothing.
        for value in (None, 7, "text", {"name": "Core contract"}, ["text", {"name": ["Core contract"], "reason": "failed_on_original"},
                                                                  {"name": "Core contract", "reason": PRIVATE_ROOT},
                                                                  {"name": "another", "reason": "failed_on_original"}]):
            with self.subTest(value=value):
                self.assertNotIn("not_criterion", json.dumps(self.published(not_criteria=value)))

    def test_a_view_that_states_behavior_acceptance_is_published_only_of_a_record_its_job_would_accept(self):
        # Review: the view asked less of a record than the job's own acceptance does
        # (rewrite_stages.checks_accepted), so a record no job accepts was published as accepted.
        from nanolize.rewrite_stages import checks_accepted
        accepted, progress = accepted_comparison(), rewrite_progress()
        (check,) = accepted["checks"]
        failed = {"status": "failed", "exit_code": 1}
        installed = {"status": "passed", "checks_passed": 1, "checks_total": 1, "environment_metadata_complete": True}
        # The record carries its plan and its check's two runs: it is held to the job's own rule.
        records = {
            "the comparison as a job accepts it": ({}, True),
            "with an installation that passed": ({"installation_evidence": installed}, True),
            "a criterion that regressed": ({"checks": [{**check, "status": "regressed", "current": failed}]}, False),
            "an installation that failed": ({"installation_evidence": {**installed, "status": "failed", "checks_passed": 0}}, False),
            "a frozen input that changed": ({"issues": [{"code": "verification_inputs_changed"}]}, False),
            "a targeted comparison": ({"verification_scope": "targeted"}, False),
        }
        for case, (change, publishable) in records.items():
            record = {**private_verification(), **accepted, **change}
            with self.subTest(record=case):
                status = record.get("installation_evidence", {}).get("status", "not_configured")
                self.assertEqual(checks_accepted(record["plan"], {**record, "issues": [
                    issue for issue in record["issues"] if isinstance(issue, dict)]}, True, {"status": status}), publishable)
                if publishable:
                    self.assertEqual(self.published(rewrite_progress=progress, **change)["rewrite_progress"]["behavior_acceptance"],
                                     "passed")
                else:
                    with self.assertRaisesRegex(ValueError, "full passing comparison"):
                        self.published(rewrite_progress=progress, **change)
                # A view that states no acceptance is published of any of them.
                unaccepted = self.published(rewrite_progress=rewrite_progress(behavior_acceptance="not_established"), **change)
                self.assertEqual(unaccepted["rewrite_progress"]["behavior_acceptance"], "not_established")

    def test_a_pages_mark_counts_in_the_statuses_a_comparison_gives_with_its_reason(self):
        # The table by which a page's mark counts (public_view._LEFT_IN) is what the comparison does: for
        # each reason, the statuses under which repair_policy.not_criterion gives it, found here by asking
        # it of every status with every reason and every kind of run on the original.
        from nanolize import capability_verification, public_view, repair_policy
        derived = {}
        originals = ({"status": "passed", "exit_code": 0}, {"status": "failed", "exit_code": 1},
                     {"status": "passed", "exit_code": 3}, {"status": "timed_out"}, {})
        reasons = (None, "flaky_baseline_check", "unstable_baseline_output", "unstable_baseline_cases", "baseline_cases_failed",
                   "fails_in_scope_baseline", "tree_dependent_output")
        for status in sorted(public_view._STATUSES):
            for reason in reasons:
                for original in originals:
                    why = repair_policy.not_criterion({"status": status, "reason": reason, "baseline": original})
                    if why is not None:
                        derived.setdefault(why, set()).add(status)
        # A check that could not run here is given its reason by its run on the original, whatever its
        # status: the status is the one a comparison gives a check that did not run there.
        unrunnable = {"status": "not_run", "reason": repair_policy.EXCLUDED}
        for current in ({"status": "not_run"}, {"status": "passed", "exit_code": 0}, {"status": "failed", "exit_code": 1}):
            comparison = capability_verification._compare({"name": "check", "compare": "exit"}, unrunnable, current)
            self.assertEqual(repair_policy.not_criterion(comparison), repair_policy.EXCLUDED)
            derived.setdefault(repair_policy.EXCLUDED, set()).add(comparison["status"])
        self.assertEqual({reason: set(statuses) for reason, statuses in public_view._LEFT_IN.items()}, derived)
        self.assertEqual(set(public_view._LEFT_IN), set(repair_policy.NOT_CRITERIA))
        # None of them is a status in which a criterion did not hold or did not run.
        self.assertFalse({"regressed", "failed", "not_run", "passed"} & set().union(*derived.values()))

    def test_a_check_whose_output_differs_with_the_tree_is_published_with_its_mark_and_counts_by_its_exit_status(self):
        # The original prints something else in a copy of its tree (repair_policy.TREE_DEPENDENT): the comparison
        # leaves the check unverified and lists it, the job counts it by its exit status and cases, and so does
        # its page. Before: the record was refused (its check read as a failed output comparison), and a page
        # with the mark as one whose check did not pass.
        accepted, progress = accepted_comparison(), rewrite_progress()
        accepted["plan"]["manifest"]["checks"][0]["compare"] = "output"
        (check,) = accepted["checks"]
        run = {"status": "passed", "exit_code": 0, "stderr_sha256": "e" * 64}
        printed = {**check, "status": "unverified", "reason": "tree_dependent_output",
                   "baseline": {**run, "stdout_sha256": "a" * 64, "tree_dependent": {"streams": ["stdout"]}},
                   "current": {**run, "stdout_sha256": "b" * 64}}
        listed = [{"name": "Core contract", "reason": "tree_dependent_output"}]
        shown = self.published(plan=accepted["plan"], checks=[printed], not_criteria=listed, rewrite_progress=progress)
        self.assertEqual([(item["status"], item.get("reason"), item.get("not_criterion")) for item in shown["checks"]],
                         [("unverified", "tree_dependent_output", "tree_dependent_output")])
        self.assertEqual(shown["rewrite_progress"]["behavior_acceptance"], "passed")
        # The page that is already public holds neither the plan nor a run: its mark is what counts.
        page = {"plan": {"root": PRIVATE_ROOT}, "checks": [{**private_verification()["checks"][0], "status": "unverified",
                                                           "not_criterion": "tree_dependent_output"}]}
        again = self.published(rewrite_progress=progress, **page)
        self.assertEqual((again["rewrite_progress"]["behavior_acceptance"], [item.get("not_criterion") for item in again["checks"]]),
                         ("passed", ["tree_dependent_output"]))
        # Only in the status a comparison leaves such a check in, and only where its exit status held.
        for status in ("regressed", "failed", "not_run"):
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, "full passing comparison"):
                self.published(rewrite_progress=progress, plan=page["plan"], checks=[{**page["checks"][0], "status": status}])
        failed = {**printed, "status": "regressed", "current": {"status": "failed", "exit_code": 1}}
        with self.assertRaisesRegex(ValueError, "full passing comparison"):
            self.published(plan=accepted["plan"], checks=[failed], not_criteria=listed, rewrite_progress=progress)

    def test_a_record_without_its_plan_or_a_run_is_held_to_its_statuses_as_a_page_that_is_already_public(self):
        # Second review: the job's rule cannot be asked of a record that does not carry what the job
        # judged by. A page that is already public is such a record (a report site's page, a preview:
        # the plan and the runs are not published), and it was refused when it was previewed again.
        # Such a record is held to what it was held to before the job's rule was asked: its statuses.
        accepted, progress = accepted_comparison(), rewrite_progress()
        (check,) = accepted["checks"]
        shapes = {"no run of the check": {"checks": private_verification()["checks"]},
                  "no plan": {"plan": {"root": PRIVATE_ROOT}},
                  "neither": {"plan": None, "checks": private_verification()["checks"]}}
        for case, change in shapes.items():
            with self.subTest(the_record_has=case):
                self.assertEqual(self.published(rewrite_progress=progress, **change)["rewrite_progress"]["behavior_acceptance"],
                                 "passed")
                # And to nothing less than that: a check that did not pass refuses it, whatever the record
                # lists as no criterion (a list is the comparison's; a page marks the check itself).
                for status in ("regressed", "unverified", "preexisting_failure"):
                    lacking = {**change, "checks": [{**item, "status": status} for item in change.get("checks", accepted["checks"])],
                               "not_criteria": [{"name": "Core contract", "reason": "failed_on_original"}]}
                    with self.assertRaisesRegex(ValueError, "full passing comparison"):
                        self.published(rewrite_progress=progress, **lacking)
        # The mark of a page on a check is read on a page alone. On a record that carries its plan and
        # its runs nothing is: the job's rule decides, and a criterion that regressed is not set aside.
        marked = {"checks": [{**check, "status": "regressed", "current": {"status": "failed", "exit_code": 1},
                              "not_criterion": "failed_on_original"}]}
        with self.assertRaisesRegex(ValueError, "full passing comparison"):
            self.published(rewrite_progress=progress, **marked)


if __name__ == "__main__":
    unittest.main()


SCOPE_SYMBOL = "Visualizer::overlay_scope_symbol"  # a symbol a finding names
SCOPE_LINE = 73519                                 # the line of a finding: a number that is no count
SCOPE_REASON = "the-written-reason-of-a-submission-unique-marker"
SCOPE_FILE, SCOPE_TARGET = "src/finding_source_file.py", "src/finding_target_file.py"  # the files of a finding


def scope_report():
    """The report of a scope check as scope_check.py writes it, for private_plan() with "extra" left
    out: its counts, and beside them what no page that may be shared is given (the findings, with
    their files, lines and symbols; the words of the remedies; what the check was made of)."""
    place = {"by": "index", "kind": "calls", "line": SCOPE_LINE, "name": SCOPE_SYMBOL}
    pair = {"source": SCOPE_FILE, "target": SCOPE_TARGET, "source_capabilities": ["core"], "target_capabilities": ["extra"],
            "evidence": "extracted"}
    return {
        "schema_version": 1, "operation": "scope_check", "manifest_sha256": "f" * 64, "index": "read",
        "selection": {"kept": 2, "removed": 1, "files_in_candidate": 1, "files_left_out": 1, "carried_files": 0},
        "sources": {"import_table": {"references": 4}, "index": {"references": 9, "fact_references": 7, "inventory_files_not_indexed": 1}},
        "excluded": ["extra"], "locked": [], "without_index": {"missing": [], "reduced": []},
        "kept_uses_removed": [{**pair, "site_count": 3, "sites": [place]}],
        "init_imports_removed_module": [{**pair, "source": SCOPE_FILE, "lines": [SCOPE_LINE]}],
        "init_reexports_removed": [{**pair, "source": SCOPE_FILE, "star": False, "lines": [SCOPE_LINE], "name_count": 1, "names": [SCOPE_SYMBOL]}],
        "runs_at_import": [{"source": SCOPE_FILE, "lines": [SCOPE_LINE], "target": SCOPE_FILE, "star": False, "calls": 1, "registrations": 1,
                            "modules": [{"file": SCOPE_FILE, "call_count": 1, "registrations": 1,
                                         "calls": [{"line": SCOPE_LINE, "name": SCOPE_SYMBOL, "registration": True}]}]}],
        "undeclared_dependencies": [{"from": "core", "to": "extra", "evidence": "extracted", "file_pairs": 1, "site_count": 1,
                                     "sites": [{"source": SCOPE_FILE, "target": SCOPE_TARGET, "line": SCOPE_LINE, "kind": "imports", "name": SCOPE_SYMBOL}]}],
        "interface_gaps": [{"capability": "core", "surface": ["core.run"], "symbol_count": 1,
                            "symbols": [{"file": SCOPE_FILE, "symbol": SCOPE_SYMBOL, "kind": "function", "used_by": ["extra"], "uses": 2}]}],
        "hints": [{**pair, "site_count": 1, "sites": [{**place, "confidence": "instance-method"}], "also_fact": False}],
        "unreachable_resources": {"seal_read": True, "files": [{"path": "configs/" + SECRET + ".yaml", "named_as": "configs/" + SECRET + ".yaml",
                                                                 "named_by_count": 1, "named_by": [{"file": SCOPE_FILE, "kind": "name", "as": SECRET}]}]},
        "readiness": {"status": "run", "main": {"status": "blocked", "issues": [{"code": "unmapped_check", "check": SECRET}], "notes": [SECRET],
                                                "refuses_submission": True}},
        "bind_missing": {"holds": True, "state": "unbound", "detail": PRIVATE_ROOT + "/code-index"},
        "remedies": {"kept_uses_removed": "Keep the capability. " + SECRET},
        "counts": {
            "kept_uses_removed": {"pairs": 1, "guarded_pairs": 2, "sites": 3}, "init_imports_removed_module": {"imports": 1},
            "init_reexports_removed": {"pairs": 1}, "runs_at_import": {"imports": 1, "with_registrations": 1, "calls": 1},
            "undeclared_dependencies": {"pairs": 1}, "interface_gaps": {"capabilities": 1, "symbols": 1},
            "hints": {"pairs": 1, "pairs_without_fact": 1}, "unreachable_resources": {"files": 1, "named": 1, "named_by_name": 1},
            "readiness": {"status": "run", "main": "blocked"}, "bind_missing": {"holds": True},
        },
    }


PUBLIC_SCOPE = {
    "schema_version": 1, "operation": "scope_check", "mode": "block", "status": "checked", "index": "read",
    "without_index": {"missing": [], "reduced": []},
    "classes": {
        "kept_uses_removed": {"pairs": 1, "guarded_pairs": 2, "sites": 3}, "init_imports_removed_module": {"imports": 1},
        "init_reexports_removed": {"pairs": 1}, "runs_at_import": {"imports": 1, "with_registrations": 1, "calls": 1},
        "undeclared_dependencies": {"pairs": 1}, "interface_gaps": {"capabilities": 1, "symbols": 1},
        "hints": {"pairs": 1, "pairs_without_fact": 1}, "unreachable_resources": {"files": 1, "named": 1, "named_by_name": 1},
        "readiness": {"status": "run", "main": "blocked"}, "bind_missing": {"holds": True},
    },
    "blocking": ["kept_uses_removed", "bind_missing"],
}


class PublicScopeCheckTests(unittest.TestCase):
    """A review's page is given the scope check of the selection it opens with: classes and counts, by name."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.views = 0

    def published(self, plan, document=False):
        self.views += 1
        path = Path(self.temporary.name) / ("view-%d.html" % self.views)
        write_capability_view(plan, path)
        public = render_public_preview(path, EXPIRY)
        return public if document else embedded_payload(public)["plan"]

    def test_a_scope_check_is_published_in_classes_and_counts_and_nothing_else(self):
        # Before: the public view named no scope check, so whatever stood beside a plan under that name was
        # dropped, and a page had one line of counts among its notes and nothing to say of the classes.
        from nanolize import public_view, scope_check
        plan = private_plan()
        # The whole report beside the plan, with what a submission adds to its record of one: the worst a
        # caller can hand the view.
        plan["scope_check"] = {**scope_report(), "mode": "block", "decision": "waived", "reason": SCOPE_REASON}
        document = self.published(plan, document=True)
        for hidden in (SCOPE_SYMBOL, str(SCOPE_LINE), SCOPE_REASON, SECRET, PRIVATE_ROOT, "f" * 64, SCOPE_FILE, SCOPE_TARGET):
            self.assertNotIn(hidden.encode(), document, hidden)
        # The names of what a report holds beyond its counts are words the page's script knows (on its owner's
        # machine a review's page asks its own service for the findings): they are looked for in the page's data.
        data = json.dumps(embedded_payload(document))
        for hidden in ("site_count", "remedies", "named_by", "named_as", "also_fact", "file_pairs", "decision", "instance-method", "unmapped_check"):
            self.assertNotIn('"%s"' % hidden, data, hidden)
        published = embedded_payload(document)["plan"]
        self.assertEqual(published["scope_check"], PUBLIC_SCOPE)
        # What is published passes again unchanged: a public page can be previewed, a review served twice.
        self.assertEqual(public_view._public_plan(published), published)
        self.assertEqual(public_view._public_scope_check(PUBLIC_SCOPE), PUBLIC_SCOPE)
        # The three forms a caller has of one check say the same on a page: the report, the receipt of it
        # (scope_check.receipt), and the projection the check makes itself (scope_check.public).
        without_mode = {key: value for key, value in PUBLIC_SCOPE.items() if key != "mode"}
        self.assertEqual(public_view._public_scope_check(scope_report()), without_mode)
        self.assertEqual(public_view._public_scope_check(scope_check.public(scope_report())), without_mode)
        self.assertEqual(scope_check.public(scope_report()), without_mode)
        receipt = scope_check.receipt(scope_report(), Path(PRIVATE_ROOT) / "scope-check.json")
        self.assertEqual(public_view._public_scope_check({"mode": "report", **receipt}), {**PUBLIC_SCOPE, "mode": "report"})
        # A plan without a check publishes none, as it always did.
        self.assertNotIn("scope_check", self.published(private_plan()))

    def test_the_view_names_the_classes_the_check_has(self):
        # The view copies each class and each count by its name. A class the check gets later is not on a page
        # until it is named here, and this test says so the day it is added.
        from nanolize import public_view, scope_check
        self.assertEqual((*public_view._SCOPE_COUNTS, "readiness", "bind_missing"), scope_check.CLASSES)
        self.assertEqual(public_view._SCOPE_BLOCKING, scope_check.BLOCKING)
        self.assertEqual({name: tuple(sorted(counts)) for name, counts in scope_report()["counts"].items() if name in public_view._SCOPE_COUNTS},
                         {name: tuple(sorted(keys)) for name, keys in public_view._SCOPE_COUNTS.items()})
        # The words beside the counts are each one of a list. Why an index was not read is said by
        # scope_check.index_state in the bind's words, and scope_check.INDEX_STATES lists every word the field
        # says: the view lists every one of them, and every word it lists is accepted. A reason the bind gets
        # later fails here until the view names it; without that a review of a plan whose check met it would
        # have no page. The bind's reader writes each of its reasons in its source, and each is in the list.
        import inspect
        from nanolize import understanding
        reasons = set(re.findall(r'_IndexRefusal\("(index_[a-z_]+)"', inspect.getsource(understanding)))
        self.assertEqual(set(scope_check.INDEX_STATES), set(public_view._SCOPE_INDEX))
        self.assertLessEqual(reasons, set(public_view._SCOPE_INDEX))
        self.assertGreaterEqual(len(reasons), 6)
        for index in public_view._SCOPE_INDEX:
            self.assertEqual(public_view._public_scope_check({**PUBLIC_SCOPE, "index": index})["index"], index)
        for status in ("ready", "blocked", "unavailable"):  # execution_readiness's two, and an audit that could not be made
            shown = {**PUBLIC_SCOPE, "classes": {**PUBLIC_SCOPE["classes"], "readiness": {"status": "run", "main": status, "draft": status}}}
            self.assertEqual(public_view._public_scope_check(shown)["classes"]["readiness"], {"status": "run", "main": status, "draft": status})

    def test_what_a_check_says_beyond_its_counts_is_dropped_or_refused(self):
        from nanolize.public_view import _public_scope_check
        shown = {key: value for key, value in PUBLIC_SCOPE.items() if key != "mode"}

        def projection(**changes):
            return {**json.loads(json.dumps(shown)), **changes}

        def counted(name, **changes):
            value = projection()
            value["classes"][name] = {**value["classes"][name], **changes}
            return value
        # Dropped: a class and a count nobody named, a switch that is none, a claim of what blocks (it is worked
        # out from the counts), the names of classes that are none, and whatever else stands in it.
        extra = projection(mode=SECRET, blocking=["hints", SECRET], files=[PRIVATE_ROOT], reason=SCOPE_REASON,
                           without_index={"missing": ["hints", SECRET, "runs_at_import"], "reduced": SECRET, "paths": [PRIVATE_ROOT]})
        extra["classes"]["private_class"] = {"pairs": 1, "sites": [SCOPE_SYMBOL]}
        extra["classes"]["hints"]["sites"] = [{"line": SCOPE_LINE, "name": SCOPE_SYMBOL}]
        extra["classes"]["readiness"]["issues"] = [SECRET]
        extra["classes"]["bind_missing"]["detail"] = PRIVATE_ROOT
        self.assertEqual(_public_scope_check(extra), {**shown, "without_index": {"missing": ["runs_at_import", "hints"], "reduced": []}})
        # Which classes would hold a submission back follows the counts.
        clear = counted("kept_uses_removed", pairs=0, sites=0)
        clear["classes"]["bind_missing"] = {"holds": False}
        self.assertEqual(_public_scope_check(clear)["blocking"], [])
        self.assertEqual(_public_scope_check(counted("kept_uses_removed", pairs=0, sites=0))["blocking"], ["bind_missing"])
        # Only the pairs with a site that is not guarded hold a submission back: the guarded ones are counted
        # apart and block nothing, however many there are.
        guarded = counted("kept_uses_removed", pairs=0, guarded_pairs=5, sites=0)
        guarded["classes"]["bind_missing"] = {"holds": False}
        self.assertEqual((_public_scope_check(guarded)["blocking"], _public_scope_check(guarded)["classes"]["kept_uses_removed"]),
                         ([], {"pairs": 0, "guarded_pairs": 5, "sites": 0}))
        # A record written before the check told guarded pairs apart has no such count: it counted every pair
        # among the pairs, so it is shown with none. Any other count that is missing is refused (below).
        earlier = projection()
        del earlier["classes"]["kept_uses_removed"]["guarded_pairs"]
        self.assertEqual(_public_scope_check(earlier)["classes"]["kept_uses_removed"], {"pairs": 1, "guarded_pairs": 0, "sites": 3})
        # A check that could not be made says only that, never why.
        failed = {"schema_version": 1, "operation": "scope_check", "status": "unavailable"}
        self.assertEqual(_public_scope_check({**failed, "reason": PRIVATE_ROOT + " could not be read"}), failed)
        self.assertEqual(_public_scope_check({**failed, "mode": "report", "detail": SECRET}), {**failed, "mode": "report"})
        # A readiness that was not run has no audits to name.
        idle = {**projection(), "classes": {**shown["classes"], "readiness": {"status": "not_run"}}}
        self.assertEqual(_public_scope_check(idle)["classes"]["readiness"], {"status": "not_run"})
        cases = {
            "no object": [],
            "text": "scope_check",
            "another operation": projection(operation="capability_plan"),
            "no operation": {key: value for key, value in shown.items() if key != "operation"},
            "neither counts nor a status that says there are none": {"schema_version": 1, "operation": "scope_check"},
            "counts that are no object": projection(classes=[["hints", 1]]),
            "an index that is text of any kind": projection(index="read " + PRIVATE_ROOT),
            "an index that is a path": projection(index=PRIVATE_ROOT),
            "an index that is a word of no list": projection(index="overlay_scope_symbol"),  # a word is text: a symbol can look like one
            "an index that is no text": projection(index=1),
            "no index": {key: value for key, value in shown.items() if key != "index"},
            "a class that is missing": {**projection(), "classes": {key: value for key, value in shown["classes"].items() if key != "hints"}},
            "a class that is no object": {**projection(), "classes": {**shown["classes"], "hints": 2}},
            "a count that is missing": {**projection(), "classes": {**shown["classes"], "hints": {"pairs": 1}}},
            "a count that is text": counted("kept_uses_removed", sites="3"),
            "the later count as text": counted("kept_uses_removed", guarded_pairs="2"),
            "the later count as nothing": counted("kept_uses_removed", guarded_pairs=None),
            "a count that is a file": counted("unreachable_resources", files=["configs/base.yaml"]),
            "a count that is negative": counted("undeclared_dependencies", pairs=-1),
            "a count that is no whole number": counted("interface_gaps", symbols=1.5),
            "a count that is a truth value": counted("runs_at_import", calls=True),
            "no readiness": {**projection(), "classes": {key: value for key, value in shown["classes"].items() if key != "readiness"}},
            "a readiness status that is text of any kind": counted("readiness", status="run for " + SECRET),
            "a readiness status that is a word of no list": counted("readiness", status="overlay_scope_symbol"),
            "an audit status that is a word of no list": counted("readiness", draft="overlay_scope_symbol"),
            "an audit status that is no text": counted("readiness", main={"status": "blocked"}),
            "an audit status that is a path": counted("readiness", draft=PRIVATE_ROOT),
            "no word on the binding": {**projection(), "classes": {key: value for key, value in shown["classes"].items() if key != "bind_missing"}},
            "a binding that holds a number": counted("bind_missing", holds=1),
            "a binding that holds text": counted("bind_missing", holds="yes"),
        }
        for name, value in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                _public_scope_check(value)
        # A plan whose check is refused has no page.
        plan = private_plan()
        plan["scope_check"] = counted("hints", pairs="one")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            self.published(plan)
