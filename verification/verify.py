"""Compare the shipped EXE with the original NVlabs library. Run using .venv/Scripts/python.exe -IB."""
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes, hashlib, json, os, re, shutil, subprocess, sys, threading

import win32api, win32con, win32job

here = Path(__file__).resolve().parent
app = here.parent
exe = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else app / "rust/target/release/sub-nano-rust.exe"
output = Path(sys.argv[2]).resolve() if len(sys.argv)>2 else app / "rust/target/verification"
output.mkdir(parents=True,exist_ok=True)
reference = Path(os.environ.get("NANOLIZE_REFERENCE", app / "upstream")).resolve()
engine = reference / "src/nanolize"
if not (engine / "__init__.py").is_file():
    raise SystemExit("Run verification/prepare_reference.py first or set NANOLIZE_REFERENCE.")
sys.path.insert(0, str(engine.parent))
from nanolize.analysis import inspect_repository
from nanolize.capabilities import discover_capabilities, plan_capabilities
from nanolize.viewer import write_capability_view, render_page, _human_payload

# The native app must not depend on or launch Python. Run it with Python removed
# from PATH (Git stays available for git_head) and audit its process tree.
PYTHON_FREE_ENV = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
PYTHON_FREE_ENV.update({
    "PATH": r"C:\Program Files\Git\cmd;C:\Windows\System32;C:\Windows",
    "PYTHONHOME": r"C:\__nanolize_no_python__",
    "PYTHONPATH": r"C:\__nanolize_no_python__",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
})
PROCESS_AUDIT = []

class _ProcessEntry32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32),
        ("th32ProcessID", ctypes.c_uint32),
        ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", ctypes.c_uint32),
        ("cntThreads", ctypes.c_uint32), ("th32ParentProcessID", ctypes.c_uint32),
        ("pcPriClassBase", ctypes.c_int32), ("dwFlags", ctypes.c_uint32),
        ("szExeFile", ctypes.c_wchar * 260),
    ]

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
_kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
_kernel32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessEntry32W)]
_kernel32.Process32FirstW.restype = ctypes.c_int
_kernel32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessEntry32W)]
_kernel32.Process32NextW.restype = ctypes.c_int
_kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
_kernel32.CloseHandle.restype = ctypes.c_int
_PYTHON_NAME = re.compile(r"^(python(w|\d+(\.\d+)*)?|py|pyw)(\.exe)?$", re.I)

def _descendants(root_pid):
    snapshot = _kernel32.CreateToolhelp32Snapshot(0x2, 0)
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        return set()
    try:
        rows = {}
        entry = _ProcessEntry32W()
        entry.dwSize = ctypes.sizeof(entry)
        ok = _kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            rows[entry.th32ProcessID] = (entry.th32ParentProcessID, entry.szExeFile)
            ok = _kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        tree = {root_pid}
        changed = True
        while changed:
            changed = False
            for pid, (parent, _) in rows.items():
                if pid not in tree and parent in tree:
                    tree.add(pid); changed = True
        return {rows[pid][1] for pid in tree if pid in rows and pid != root_pid}
    finally:
        _kernel32.CloseHandle(snapshot)

def run_native(args, data, timeout=180):
    job = win32job.CreateJobObject(None, "")
    children = set()
    stop = threading.Event()
    lock = threading.Lock()
    process = subprocess.Popen(
        [str(exe), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, env=PYTHON_FREE_ENV,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        handle = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, process.pid)
        try:
            win32job.AssignProcessToJobObject(job, handle)
        finally:
            handle.Close()
        def watch():
            while not stop.is_set():
                names = _descendants(process.pid)
                with lock:
                    children.update(names)
                stop.wait(0.002)
        monitor = threading.Thread(target=watch, daemon=True)
        monitor.start()
        try:
            stdout, stderr = process.communicate(data, timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise
        finally:
            stop.set()
            monitor.join(timeout=2)
        accounting = win32job.QueryInformationJobObject(job, win32job.JobObjectBasicAccountingInformation)
        total_processes = accounting["TotalProcesses"]
        with lock:
            observed = sorted(children)
        bad = sorted(name for name in observed if _PYTHON_NAME.match(name))
        PROCESS_AUDIT.append({"action": args, "children": observed,
                              "total_processes": total_processes, "python": bad})
        if bad:
            raise AssertionError("Native executable launched Python: " + ", ".join(bad))
        return subprocess.CompletedProcess([str(exe), *args], process.returncode, stdout, stderr)
    finally:
        job.Close()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def canonical(value):
    if isinstance(value, str):
        return value.encode()
    return json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False).encode()

tests = []
def compare(name, expected, actual):
    left = digest(canonical(expected))
    right = digest(canonical(actual))
    if left != right:
        detail = ""
        if isinstance(expected, str) and isinstance(actual, str):
            a, b = expected.encode("utf-8"), actual.encode("utf-8")
            pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            detail = f"; first byte mismatch at {pos}: expected {a[pos:pos+48]!r}, got {b[pos:pos+48]!r}"
        elif isinstance(expected, list) and isinstance(actual, list) and len(expected) != len(actual):
            detail = f"; list length expected {len(expected)}, got {len(actual)}"
        raise AssertionError(f"{name} failed, expected {left}, got {right}{detail}")
    print("PASS",name,flush=True)
    tests.append({"test":name,"python_sha256":left,"app_sha256":right})

def rust(action,path,fail=False,**kwargs):
    r = run_native(["--json"], json.dumps(dict(action=action,path=str(path),**kwargs)).encode())
    if fail:
        if r.returncode != 1 or not r.stderr.strip():
            raise AssertionError("Expected a validation error")
        return "rejected"
    if r.returncode:
        raise RuntimeError(r.stderr.decode("utf-8",errors="replace"))
    return json.loads(r.stdout)

def scan(label,root):
    expected = inspect_repository(root,limit=100)
    discovery = discover_capabilities(root)
    result = rust("scan",root)
    compare(label+" inspection",expected,result["inspection"])
    compare(label+" discovery",discovery,result["discovery"])
    return expected,discovery

def planner(label,root,manifest):
    plan = plan_capabilities(root,manifest,scope_preset="all")
    html = render_page(plan["name"],_human_payload({"plan":plan,"verification":None}))
    response = rust("plan",root,manifest=manifest)
    compare(label+" viewer HTML",html,response["html"])
    compare(label+" capability map",manifest,response["manifest"])
    return html

def check():
    example = reference / "examples/capability_project"
    stats, discovery = scan("Nanolize",engine)
    if not stats["metrics"]["source_files"]:
        raise AssertionError("Empty Nanolize reference inventory. Check Git ignore rules.")
    (output/"self-inspection.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    original = planner("Nanolize",engine,json.loads((here/"self-map.json").read_text()))
    compare("Nanolize standalone discovery action", discovery, rust("discover", engine))
    for label, command, arguments, expected, status in (
        ("Bundled example inspect", "inspect", [str(example), "--limit", "1", "--json"], inspect_repository(example, limit=1), 0),
        ("Bundled example discover", "discover", [str(example), "--json"], discover_capabilities(example), 0),
        ("Default discovery on Nanolize source", "discover", [str(engine)], discovery, 0),
        ("Scoped inspection on real source", "inspect", [str(engine), "--scope", "strategies", "--json"], inspect_repository(engine, "strategies"), 0),
        ("Explicit discovery entrypoints", "discover", [str(example), "--entrypoint", "./report.py", "--entrypoint=core.py", "--json"], discover_capabilities(example, entrypoints=["./report.py", "core.py"]), 0),
        ("Discovery entrypoint path traversal", "discover", [str(example), "--entrypoint", "../outside.py", "--json"], {"schema_version": 1, "error":"ValueError", "message":"Capability paths must remain inside the repository"}, 2),
        ("Repeated normalized discovery entrypoint", "discover", [str(example), "--entrypoint", "./core.py", "--entrypoint", "core.py", "--json"], {"schema_version": 1, "error":"ValueError", "message":"Entrypoints cannot contain duplicates after normalization"}, 2),
    ):
        result = run_native([command, *arguments], b"")
        if result.returncode != status:
            raise AssertionError(f"{label}: expected exit {status}, got {result.returncode}: {result.stderr!r}")
        compare(label, expected, json.loads(result.stdout))
    # Compare the file exported from the native renderer with the Python reference.
    saved_plan = output / "self-plan.html"
    saved_plan.write_bytes(rust("plan",engine,manifest=json.loads((here/"self-map.json").read_text()))["html"].encode())
    compare("Saved self-plan",original,saved_plan.read_text(encoding="utf-8"))
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        (root/"package.json").write_text('{"name":"demo"}')
        (root/"lib.ts").write_text("export const value=1; export type Thing=string;\n")
        (root/"app.ts").write_text(
            'import { value as val, type Thing } from "./lib.js";\n'
            'import type { Thing } from "./lib";\n'
            'import util from "node:util";\n'
            'import "./style.css";\nexport * from "./lib";\n'
            'const a = require("./misc");\nconst b = import("./lib");\n')
        (root/"other.js").write_text(
            'import * as cool from "./lib";\nexport {value as foo} from "./lib";\n'
            'function doIt() { return import("./lib"); }\nconst a = require(name);\n')
        scan("Node static, type-only and dynamic imports",root)
    scan("Word counter",example)
    planner("Word counter",example,json.loads((example/"capabilities.json").read_text()))
    generated = rust("plan",example)
    plan = plan_capabilities(example,generated["manifest"],scope_preset="all")
    compare("File draft viewer HTML",render_page(plan["name"],_human_payload({"plan":plan,"verification":None})),generated["html"])
    with TemporaryDirectory() as folder:
        root=Path(folder).resolve()
        scan("Empty",root)
        src=root/"src"; src.mkdir()
        package=src/"pkg";package.mkdir()
        (package/"__init__.py").write_text("from . import a\n")
        (package/"a.py").write_text("from . import b\nfrom .b import f\n")
        (package/"b.py").write_text("from .a import f\ndef f(): pass\n")
        (src/"api.pyi").write_text("from pkg import b\ndef go(): ...\n")
        (src/"ui.ts").write_text("export const greeting = 'hello';\n")
        (src/"lib.rs").write_text("pub fn work() {}\n")
        (root/"test_module.py").write_text("def test_one(): pass\n")
        marker=root/"executed"
        body="    t = 0\n"+"".join(f"    if x > {n}:\n        t += {n}\n" for n in range(10))+"    return t\n"
        text=f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        text+="".join(f"def func{i}(x):\n"+body for i in range(16))
        text+="def outer(x):\n    if x:\n        if x:\n            if x:\n                if x:\n                    return 5\n"
        text+="def long_one():\n"+"    pass\n"*65
        (src/"O'Brien-λ.py").write_text(text,encoding="utf-8")
        x,_=scan("Mixed languages, complexity, duplicates and relative imports",root)
        kinds={item["kind"] for item in x["candidates"]}
        if kinds!={"duplicate_body","complex_function","import_cycle"}: raise AssertionError(kinds)
        if marker.exists(): raise AssertionError("Target executed during scan")
        for limit in (1,5,20):
            compare(f"Scope and limit {limit}",inspect_repository(root,"src",limit),
                    rust("inspect",root,scope="src",limit=limit))
        for name,options in [("Escape",dict(scope="../")),("Low limit",dict(limit=0)),("High limit",dict(limit=101)),("Boolean limit",dict(limit=True))]:
            try: inspect_repository(root,**options)
            except ValueError: compare(name,"rejected",rust("inspect",root,fail=True,**options))
            else: raise AssertionError(name)
        (src/"invalid.py").write_text("def broken(:\n")
        broken,_=scan("Syntax failure",root)
        if broken["complete"] or marker.exists(): raise AssertionError("Unsafe inspection")
    return {"nv_labs_commit":"749b983b059d8ccc957b9e717709bb68a011b1b7",
      "exe_sha256":digest(exe.read_bytes()),"passed":len(tests),"self_metrics":stats["metrics"],
      "python_source_lines":sum(v["lines"] for k,v in discovery["inventory"].items() if k.endswith(".py")),
      "source_extensions":stats["source_extensions"],"candidate_count":stats["candidate_count"],
      "edges":stats["python_import_edges"],"tests":tests,
      "comparison_scope":{"self_scan_limit":100,"self_scan_candidates_compared_individually":100,
        "self_scan_candidates_total":stats["candidate_count"],
        "json_arrays_order_preserved":True,"html_byte_for_byte":True},
      "python_fallback":"disabled",
      "python_in_path":any(shutil.which(n, path=PYTHON_FREE_ENV["PATH"]) for n in ("python","python3","pythonw","py")),
      "observed_child_processes":sorted({n for a in PROCESS_AUDIT for n in a["children"]}),
      "process_tree_python_launches":sum(len(a["python"]) for a in PROCESS_AUDIT),
      "max_job_processes":max(a["total_processes"] for a in PROCESS_AUDIT),
      "native_invocations":len(PROCESS_AUDIT),"process_audit":PROCESS_AUDIT}

if __name__=="__main__":
    report=check()
    (output/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report["passed"],"checks passed")
