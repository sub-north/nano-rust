"""Compare the shipped EXE with the original NVlabs library. Run using .venv/Scripts/python.exe -IB."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json, hashlib, subprocess, sys

here = Path(__file__).resolve().parent
app = here.parent
exe = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else app / "rust/target/release/nanolize-desktop.exe"
output = Path(sys.argv[2]).resolve() if len(sys.argv)>2 else app / "rust/target/verification"
output.mkdir(parents=True,exist_ok=True)
engine = app / "upstream/src/nanolize"
sys.path.insert(0, str(engine.parent))
from nanolize.analysis import inspect_repository
from nanolize.capabilities import discover_capabilities, plan_capabilities
from nanolize.viewer import write_capability_view, render_page, _human_payload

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
        raise AssertionError(f"{name} failed, expected {left}, got {right}")
    print("PASS",name,flush=True)
    tests.append({"test":name,"python_sha256":left,"app_sha256":right})

def rust(action,path,fail=False,**kwargs):
    r = subprocess.run([exe,"--json"],input=json.dumps(dict(action=action,path=str(path),**kwargs)).encode(),
                       capture_output=True,timeout=180)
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
    example = app / "upstream/examples/capability_project"
    stats, discovery = scan("Nanolize",engine)
    (output/"self-inspection.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    original = planner("Nanolize",engine,json.loads((here/"self-map.json").read_text()))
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
      "edges":stats["python_import_edges"],"tests":tests}

if __name__=="__main__":
    report=check()
    (output/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report["passed"],"checks passed")
