"""Compare native and pinned upstream scanner commands only, never run scanned code."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

def call(argv, root, env):
    start = time.perf_counter_ns()
    p = subprocess.run(argv, cwd=root, env=env, capture_output=True, check=False, timeout=180)
    elapsed = (time.perf_counter_ns() - start) / 1_000_000
    if p.returncode:
        raise RuntimeError(f"{Path(argv[0]).name} exit {p.returncode}: {p.stderr.decode('utf-8','replace')[:600]}")
    data = json.loads(p.stdout)
    if data.get("complete") is not True:
        raise ValueError("Refusing to benchmark an incomplete scan")
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return digest, elapsed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=5, choices=range(3, 21))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    repo = args.repo.resolve(strict=True)
    inputs = {
        "capability-example": repo / "upstream/examples/capability_project",
        "nanolize-source": repo / "upstream/src/nanolize",
    }
    native = args.native.resolve(strict=True)
    oracle_env = {**os.environ, "PYTHONPATH": str(repo / "upstream/src")}
    native_env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    results = {}
    for label, target in inputs.items():
        for command in ("inspect", "discover"):
            calls = {
                "upstream": ([sys.executable, "-B", "-X", "utf8", "-m", "nanolize"], oracle_env),
                "native": ([str(native)], native_env),
            }
            elapsed = {name: [] for name in calls}
            expected = None
            for round_id in range(args.samples + 1):
                order = list(calls) if round_id % 2 == 0 else list(reversed(calls))
                for name in order:
                    prefix, env = calls[name]
                    digest, wall = call([*prefix, command, str(target), "--json"], repo, env)
                    if expected is None:
                        expected = digest
                    elif digest != expected:
                        raise ValueError(f"Behavior mismatch for {label}:{command}, {name}")
                    if round_id:
                        elapsed[name].append(wall)
            results[f"{label}:{command}"] = {
                "matching_behavior_sha256": expected,
                "wall_time_samples_ms": elapsed,
                "wall_time_median_ms": {name: statistics.median(run) for name, run in elapsed.items()},
            }
            print(f"PASS {label}:{command}: output parity, {args.samples} measured invocations per implementation", flush=True)
    args.output.write_text(json.dumps({
        "upstream_commit":"749b983b059d8ccc957b9e717709bb68a011b1b7",
        "warmups_per_case":1, "samples_per_case":args.samples,
        "scope":"Read-only CLI wall time only. No CPU or RSS measurement, and no agent or rewrite workflow claim.",
        "cases":results,
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
