"""Windows x86-64 PE recompile-and-compare gate for Zword.

This is the Windows-native first-path adapter of Zword's native replay:
each fixture function is decompiled by Zword, its pseudocode is recompiled
with MSVC, and the recompiled function's return value and memory output are
compared with the original compiled DLL on deterministic input vectors.
With --candidate, the candidate binary is checked the same way and against
the original binary's text, wall time, CPU time and peak committed memory.

The upstream fast-gate harness needs Linux/WSL, clang/lld, and the pinned
corpus. This gate starts on the x86-64 PE path that runs on this machine.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIXTURE_SOURCE = HERE / "fixture.c"
DEFAULT_ZWORD = Path(r"C:\Users\G4mer\Desktop\RE\zword\bin\zword.exe")
DEFAULT_STORE_ROOT = Path.home() / "zword"

# name -> (arg types, vectors, uses output buffer)
# Vectors are tuples of ctypes-compatible integer arguments; the last field
# for zFill is the buffer length because its first argument is an int*.
TARGETS = {
    "zAdd": ("int", "int", [(1, 2), (0, 0), (-7, 5), (100000, 200000), (2147483647, 1)]),
    "zMix": ("int", "int", [(1, 2), (5, 2), (-3, -9), (0, 0), (100, -100)]),
    "zSumTo": ("int", [(0,), (1,), (2,), (10,), (100,), (-5,)]),
    "zLoop": ("unsigned", "unsigned", [(0, 1), (1, 1), (5, 7), (20, 0), (100, 4294967295)]),
    "zSwitch": ("int", [(0,), (1,), (2,), (3,), (4,), (-2,), (99,)]),
    "zStore": ("ptr", "int", [(None, 0), (0, 7), (0, -3), (0, 12345), (0, 2147483647)]),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def find_vcvars():
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if not vswhere.is_file():
        raise RuntimeError("vswhere.exe not found; install Visual Studio C++ build tools")
    out = subprocess.check_output(
        [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
        text=True, timeout=30,
    ).strip().splitlines()
    if not out:
        raise RuntimeError("No Visual Studio installation found")
    vcvars = Path(out[0].strip()) / "VC/Auxiliary/Build/vcvars64.bat"
    if not vcvars.is_file():
        raise RuntimeError(f"vcvars64.bat not found under {out[0]}")
    return vcvars


def run_batch(lines, cwd, timeout=120):
    with tempfile.TemporaryDirectory(prefix="zw-gate-build-") as temp:
        bat = Path(temp) / "build.bat"
        bat.write_text("@echo off\r\n" + "\r\n".join(lines) + "\r\n", encoding="utf-8")
        r = subprocess.run(["cmd", "/c", str(bat)], cwd=cwd, capture_output=True,
                           text=True, errors="replace", timeout=timeout)
    return r


def build_dll(vcvars, source, output, source_name, exports=None, optimize=True):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    objdir = output.parent / (output.stem + "_obj")
    objdir.mkdir(exist_ok=True)
    flags = "/O2" if optimize else "/Od"
    line = (f'cl /nologo /LD {flags} /Fe:"{output}" /Fo:"{objdir}\\\\" '
            f'"{Path(source).resolve()}"')
    if exports:
        line += " /link " + " ".join(f"/EXPORT:{name}" for name in exports)
    r = run_batch([f'call "{vcvars}" >nul', line], cwd=output.parent)
    if r.returncode != 0 or not output.is_file():
        raise RuntimeError(f"compile failed for {source_name}:\n{r.stdout}\n{r.stderr}")
    return output


def compile_fixture(vcvars, out):
    out.mkdir(parents=True, exist_ok=True)
    original = out / "fixture_original.dll"
    build_dll(vcvars, FIXTURE_SOURCE, original, "fixture_original", optimize=True)
    return original


def compile_recompiled(vcvars, name, text, out):
    out.mkdir(parents=True, exist_ok=True)
    src = out / f"recompiled_{name}.c"
    src.write_text(
        "#include <stdint.h>\n#include <stdbool.h>\n#include <stddef.h>\n" + text + "\n",
        encoding="utf-8",
    )
    return build_dll(vcvars, src, out / f"recompiled_{name}.dll", name,
                     exports=[name], optimize=False)


def call_function(dll, name, spec, vector):
    lib = ctypes.CDLL(str(dll))
    fn = getattr(lib, name)
    types = spec[:-1]
    if name == "zStore":
        buffer = (ctypes.c_int32 * 16)()
        ptr = None if vector[0] is None else ctypes.cast(buffer, ctypes.c_void_p)
        values = [ptr, ctypes.c_int32(vector[1])]
        fn.restype = ctypes.c_uint64
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        result = int(fn(*values)) & 0xFFFFFFFFFFFFFFFF
        memory = [buffer[i] for i in range(16)]
        return result, memory
    args = []
    fn.argtypes = []
    for typ, value in zip(types, vector):
        if typ == "int":
            fn.argtypes.append(ctypes.c_int32)
            args.append(ctypes.c_int32(value))
        elif typ == "unsigned":
            fn.argtypes.append(ctypes.c_uint32)
            args.append(ctypes.c_uint32(value))
        else:
            raise ValueError(typ)
    fn.restype = ctypes.c_uint64
    return int(fn(*args)) & 0xFFFFFFFFFFFFFFFF, []


def vectors_for(name):
    spec = TARGETS[name]
    types = spec[:-1]
    return [vector for vector in spec[-1]]


def check_behavior(vcvars, original_dll, binary, out, work):
    work.mkdir(parents=True, exist_ok=True)
    texts = {}
    rows = []
    for name in TARGETS:
        text_file = work / f"{name}.txt"
        store = DEFAULT_STORE_ROOT / f"gate-store-{os.getpid()}-{name}"
        if store.exists():
            shutil.rmtree(store, ignore_errors=True)
        cmd = [str(binary), "decompile", str(original_dll), name, "--text",
               "--no-pdb", "--budget-ms", "600000", "--store", str(store)]
        r = subprocess.run(cmd, capture_output=True, timeout=180)
        shutil.rmtree(store, ignore_errors=True)
        if r.returncode != 0:
            rows.append({"function": name, "passed": False, "stage": "decompile",
                         "error": r.stderr.decode(errors="replace") or r.stdout.decode(errors="replace")})
            continue
        text = r.stdout.decode("utf-8", errors="replace")
        texts[name] = text
        text_file.write_text(text, encoding="utf-8")
        try:
            dll = compile_recompiled(vcvars, name, text, work / "recompiled")
        except Exception as exc:
            rows.append({"function": name, "passed": False, "stage": "compile",
                         "error": str(exc), "text_sha256": hashlib.sha256(text.encode()).hexdigest()})
            continue
        vectors = vectors_for(name)
        mismatches = []
        for index, vector in enumerate(vectors):
            try:
                left = call_function(original_dll, name, TARGETS[name], vector)
                right = call_function(dll, name, TARGETS[name], vector)
            except Exception as exc:
                mismatches.append({"vector": index, "error": str(exc)})
                continue
            if left != right:
                mismatches.append({"vector": index, "input": list(vector),
                                   "original": left, "recompiled": right})
        rows.append({
            "function": name, "passed": not mismatches, "stage": "compare",
            "vectors": len(vectors), "mismatches": mismatches,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        })
    return rows, texts


def job_run(binary, args, cpu_mask):
    import win32api
    import win32con
    import win32job
    import win32process
    job = win32job.CreateJobObject(None, "")
    try:
        limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_AFFINITY
        limits["BasicLimitInformation"]["Affinity"] = cpu_mask
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
        start = time.perf_counter()
        with subprocess.Popen([str(binary), *args], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              creationflags=subprocess.CREATE_NO_WINDOW) as process:
            handle = win32api.OpenProcess(
                win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, process.pid)
            try:
                win32job.AssignProcessToJobObject(job, handle)
            finally:
                handle.Close()
            stdout, stderr = process.communicate(timeout=180)
            wall = time.perf_counter() - start
        accounting = win32job.QueryInformationJobObject(job, win32job.JobObjectBasicAccountingInformation)
        memory = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        return {
            "wall_s": wall,
            "cpu_s": (accounting["TotalUserTime"] + accounting["TotalKernelTime"]) / 1e7,
            "peak_job_mib": memory["PeakJobMemoryUsed"] / 2**20,
            "processes": accounting["TotalProcesses"],
            "returncode": process.returncode,
            "sha256": hashlib.sha256(stdout).hexdigest(),
        }
    finally:
        job.Close()


def measure(vcvars, original_dll, binary, out, warmups, repeats):
    import win32api
    import win32process
    mask = win32process.GetProcessAffinityMask(win32api.GetCurrentProcess())[0]
    core = mask & -mask
    rows = {}
    for name in TARGETS:
        samples = {"warmups": [], "measured": []}
        for trial in range(warmups + repeats):
            store = DEFAULT_STORE_ROOT / f"gate-measure-{os.getpid()}-{name}-{trial}"
            shutil.rmtree(store, ignore_errors=True)
            result = job_run(binary, ["decompile", str(original_dll), name, "--text",
                                      "--no-pdb", "--budget-ms", "600000", "--store", str(store)], core)
            shutil.rmtree(store, ignore_errors=True)
            if result["returncode"] != 0:
                raise RuntimeError(f"{binary} failed on {name}: {result}")
            result["trial"] = trial + 1
            samples["warmups" if trial < warmups else "measured"].append(result)
        rows[name] = samples
    return core, rows


def summarize(rows):
    summary = {}
    for name, buckets in rows.items():
        values = buckets["measured"]
        summary[name] = {
            "median_wall_s": statistics.median(v["wall_s"] for v in values),
            "median_cpu_s": statistics.median(v["cpu_s"] for v in values),
            "max_peak_job_mib": max(v["peak_job_mib"] for v in values),
            "median_processes": statistics.median(v["processes"] for v in values),
        }
    total = {
        "median_total_wall_s": sum(v["median_wall_s"] for v in summary.values()),
        "median_total_cpu_s": sum(v["median_cpu_s"] for v in summary.values()),
        "max_peak_job_mib": max(v["max_peak_job_mib"] for v in summary.values()),
    }
    return {"per_function": summary, "total": total}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zword", default=str(DEFAULT_ZWORD))
    parser.add_argument("--candidate", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-wall-regression", type=float, default=1.10)
    parser.add_argument("--max-cpu-regression", type=float, default=1.10)
    parser.add_argument("--max-memory-regression", type=float, default=1.10)
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(exist_ok=True)
    vcvars = find_vcvars()
    original_dll = compile_fixture(vcvars, out / "fixture")

    binaries = {"original": Path(args.zword).resolve()}
    if args.candidate:
        binaries["candidate"] = Path(args.candidate).resolve()

    report = {
        "gate": "windows-x64-pe-recompile-and-compare",
        "affinity": None,
        "fixture_source": str(FIXTURE_SOURCE),
        "fixture_dll": str(original_dll),
        "fixture_sha256": sha256(original_dll),
        "binaries": {k: {"path": str(v), "sha256": sha256(v)} for k, v in binaries.items()},
        "behavior": {},
        "texts": {},
        "measurements": {},
        "summary": {},
        "passed": True,
    }
    for label, binary in binaries.items():
        rows, texts = check_behavior(vcvars, original_dll, binary, out, work / label)
        report["behavior"][label] = rows
        report["texts"][label] = {name: hashlib.sha256(text.encode()).hexdigest()
                                  for name, text in texts.items()}
        if not all(row["passed"] for row in rows):
            report["passed"] = False

    if "candidate" in binaries:
        report["texts_identical"] = report["texts"]["original"] == report["texts"]["candidate"]

    for label, binary in binaries.items():
        core, rows = measure(vcvars, original_dll, binary, out, args.warmups, args.repeats)
        report["affinity"] = core
        report["measurements"][label] = rows
        report["summary"][label] = summarize(rows)

    if "candidate" in binaries:
        base = report["summary"]["original"]["total"]
        cand = report["summary"]["candidate"]["total"]
        ratios = {
            "wall": cand["median_total_wall_s"] / base["median_total_wall_s"],
            "cpu": cand["median_total_cpu_s"] / base["median_total_cpu_s"],
            "memory": cand["max_peak_job_mib"] / base["max_peak_job_mib"],
        }
        report["ratios"] = ratios
        report["passed"] = bool(
            report["passed"]
            and ratios["wall"] <= args.max_wall_regression
            and ratios["cpu"] <= args.max_cpu_regression
            and ratios["memory"] <= args.max_memory_regression
        )

    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "passed": report["passed"],
        "behavior": {k: [row["function"] + ("=PASS" if row["passed"] else "=FAIL")
                         for row in v] for k, v in report["behavior"].items()},
        "texts_identical": report.get("texts_identical"),
        "summary": report["summary"],
        "ratios": report.get("ratios"),
        "result": str(out / "result.json"),
    }, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
