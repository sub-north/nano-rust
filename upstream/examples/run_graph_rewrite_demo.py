# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline graph rewrite with a fixed writer, frozen behavior and a real wheel.

This is a synthetic harness demonstration, not an LLM quality benchmark. Running
it authorizes the explicit commands below only in a new disposable workspace.
No model, indexing tool, GPU, training or remote push is used. The pinned
tokenizer's vocabulary ships with nanolize, so sizes are counted offline too.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from nanolize.execution import ExecutionController, TERMINAL
from nanolize.viewer import write_capability_view

EXAMPLES = Path(__file__).resolve().parent
WHEEL = "nanolize_text_workflows-1.0.0-py3-none-any.whl"
ORIGINAL = '''"""Count words with an explicit accumulation and filtering workflow."""
from shared import words

# ORIGINAL_IMPLEMENTATION_SENTINEL

def word_counts(text: str, minimum: int = 1) -> dict[str, int]:
    counts = {}
    for word in words(text):
        if word in counts:
            previous_count = counts[word]
            next_count = previous_count + 1
            counts[word] = next_count
        else:
            counts[word] = 1
    names = list(counts.keys())
    names.sort()
    result = {}
    for name in names:
        count = counts[name]
        if count < minimum:
            continue
        result[name] = count
    return result
'''
CANDIDATE_CORE = '''from collections import Counter
from shared import words


def word_counts(text: str, minimum: int = 1) -> dict[str, int]:
    return {word: n for word, n in sorted(Counter(words(text)).items()) if n >= minimum}
'''
CANDIDATE_SHARED = '''import re


def words(text: str) -> list[str]:
    return re.findall(r"[^\\W_]+(?:'[^\\W_]+)*", text.casefold())
'''
ORACLE = '''import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import word_counts
from shared import words
texts = ["Cat cat DOG", "Résumé résumé café", "Don't DON'T stop", "", "___ ..."]
print("FROZEN_ORACLE_SENTINEL")
print(json.dumps([[words(text), word_counts(text), word_counts(text, 2)]
                  for text in texts], sort_keys=True))
'''


def _git(root, *args, check=True):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=nanolize demo", "-c",
                           "user.email=demo@example.invalid", "-c", "core.hooksPath=" + os.devnull,
                           *args], capture_output=True, text=True, check=check, timeout=30).stdout.strip()


def _hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and ".git" not in p.parts}


def run_demo(destination=None):
    base = Path(tempfile.mkdtemp(prefix="nanolize-graph-rewrite-")) if destination is None else Path(destination).absolute()
    if destination is not None:
        base.mkdir(parents=True, exist_ok=False)
    original = base / "original"
    (original / "tests/delivery").mkdir(parents=True)
    (original / "core.py").write_text(ORIGINAL)
    shutil.copyfile(EXAMPLES / "capability_project/shared.py", original / "shared.py")
    (original / "tests/check_behavior.py").write_text(ORACLE)
    for name in ("build_wheel.py", "smoke_installed.py"):
        shutil.copyfile(EXAMPLES / "understanding_delivery" / name, original / "tests/delivery" / name)
    _git(original, "init", "-q", "--initial-branch=main")
    _git(original, "add", ".")
    _git(original, "commit", "-qm", "Freeze synthetic original and verification inputs")
    original_head, original_files = _git(original, "rev-parse", "HEAD"), _hashes(original)
    manifest = {"schema_version": 1, "name": "Text workflows", "goal": "Preserve both public text APIs",
                "capabilities": [
                    {"id": "count", "label": "Word counts", "required": True, "paths": ["core.py"],
                     "depends_on": ["normalize"], "description": "Public core.word_counts(text, minimum=1) returns a dict of casefolded word counts, ordered by word, retaining counts greater than or equal to minimum."},
                    {"id": "normalize", "label": "Word normalization", "paths": ["shared.py"],
                     "description": "Public shared.words(text) returns Unicode alphanumeric words in input order after casefolding, preserving internal apostrophes and treating underscores as separators."}],
                "checks": [{"name": "both-public-workflows", "argv": [sys.executable, "-B", "tests/check_behavior.py"],
                            "capabilities": ["count", "normalize"], "compare": "output",
                            "inputs": ["tests/check_behavior.py", "tests/delivery"],
                            "runtime": {"python": True, "modules": ["core", "shared"], "allowed_roots": ["."]}}]}
    writer = base / "fixed_writer.py"
    writer.write_text("\n".join([
        "import json, subprocess, sys", "from pathlib import Path",
        "root, control, contract = map(Path, sys.argv[1:])", "prompt = sys.stdin.read()",
        "assert root == Path.cwd() and control == root / '.nanolize-rewrite'",
        "assert {p.name for p in root.iterdir()} == {'.git', '.nanolize-rewrite'}",
        "assert subprocess.run(['git', 'rev-parse', '--verify', 'HEAD'], capture_output=True).returncode != 0",
        "assert not subprocess.check_output(['git', 'remote']).strip()",
        "body = contract.read_text(); data = json.loads(body)",
        "assert data['mode'] == 'rewrite' and {n['id'] for n in data['capabilities']} == {'count', 'normalize'}",
        "assert data['source_budget']['target_percent'] == 50 and all(n['required'] for n in data['capabilities'])",
        "assert all(s not in prompt + body for s in ['ORIGINAL_IMPLEMENTATION_SENTINEL', 'FROZEN_ORACLE_SENTINEL', 'tests/check_behavior.py', 'original_baseline_path'])",
        "assert not {'argv', 'paths', 'inventory', 'root', 'checks'} & data.keys()",
        "assert all('paths' not in n and 'evidence' not in n for n in data['capabilities'])",
        "(control / 'input-audit.json').write_text(json.dumps({'fresh_history': True, 'no_original_source_or_tests': True, 'all_capabilities': True}))",
        "(root / 'core.py').write_text(" + repr(CANDIDATE_CORE) + ")",
        "(root / 'shared.py').write_text(" + repr(CANDIDATE_SHARED) + ")",
    ]) + "\n")
    installation = [
        {"name": "build", "argv": ["{python}", "-I", "{repo}/tests/delivery/build_wheel.py", "{repo}", "{environment}/artifacts"]},
        {"name": "install", "argv": ["{python}", "-I", "-m", "pip", "--isolated", "install", "--no-index", "--no-deps", "--no-cache-dir", "--disable-pip-version-check", "{environment}/artifacts/" + WHEEL]},
        {"name": "installed-behavior", "argv": ["{python}", "-I", "{repo}/tests/delivery/smoke_installed.py", "{repo}", "{environment}"],
         "runtime": {"python": True, "modules": ["core", "shared"], "allowed_roots": ["{environment}"]}},
    ]
    # The offline writer is an author, not a controller agent, so this demo runs the fixed pipeline.
    controller = ExecutionController(original, manifest, base / "private-state", mode="rewrite", retain_percent=50,
                                     runner_argv=[sys.executable, "-B", str(writer), "{worktree}", "{job_dir}", "{plan_path}"],
                                     installation_checks=installation, installation_python=sys.executable, allow_execution=True, strategy="fixed",
                                     max_attempts=1, runner_timeout=30, job_timeout=180)
    write_capability_view(controller.plan, base / "scope.html")
    selection = {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"],
                 "retain_percent": 50, "locked": [], "excluded": []}
    job = controller.submit(selection, "offline-graph-rewrite-demo", controller.operation_contract_digest)
    deadline = time.monotonic() + 190
    while job["status"] not in TERMINAL:
        if time.monotonic() > deadline:
            controller.cancel(job["job_id"])
            raise RuntimeError("Demo exceeded its bounded execution time; inspect " + str(base))
        time.sleep(0.1)
        job = controller.status(job["job_id"])
    directory = base / "private-state/jobs" / job["job_id"]
    if job["status"] != "succeeded":
        raise RuntimeError("Unexpected demo result; inspect " + str(directory) + ": " + json.dumps(job))
    verification = json.loads((directory / "verification.json").read_text())
    assert verification["budget_status"] == "met" and verification["selection"]["removed"] == []
    assert all(c["status"] == "passed" and c["scope"] == "retained" for c in verification["checks"])
    assert _git(original, "rev-parse", "HEAD") == original_head and _hashes(original) == original_files
    assert _hashes(original / "tests") == _hashes(directory / "worktree/tests")
    audit = json.loads((directory / "authoring/.nanolize-rewrite/input-audit.json").read_text())
    summary = {"demo_status": "expected_outcome_observed", "workspace": str(base), "synthetic_fixed_runner": True,
               "model_or_ua_executed": False, "dependency_downloads": False, "status": job["status"],
               "original_tests_unchanged": True, "original_checkout_unchanged": True, "input_audit": audit,
               "os_enforced_source_isolation": False, "branch": job["branch"], "published": False,
               "result": job["result"], "scope_html": str(base / "scope.html"),
               "verification": str(directory / "verification.json"), "job_directory": str(directory),
               "limit": "Synthetic contracts only; this does not demonstrate LLM rewrite quality or complete repository equivalence."}
    (base / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New, nonexistent directory for the disposable fixture and reports")
    args = parser.parse_args(argv)
    print(json.dumps(run_demo(args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
