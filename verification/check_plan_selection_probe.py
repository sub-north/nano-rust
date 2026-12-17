"""Check the actual pinned planner CLI, then compare a guarded native projection."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

FIELDS=("selection","source_budget","baseline","protected_configuration_files","complete",
        "warnings","checks","unverified_capabilities","file_imports","scopes")
PIN="749b983b059d8ccc957b9e717709bb68a011b1b7"

def run(command,root,env):
    return subprocess.run(command,cwd=root,env=env,capture_output=True,timeout=90)

def write(path,record):
    path.write_text(json.dumps(record,ensure_ascii=False),encoding="utf-8")

def listing(root):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file() and not p.is_symlink()}

def exact_values(left,right):
    if isinstance(right,dict):
        assert left.keys()==right.keys()
        for key in right: exact_values(left[key],right[key])
    elif isinstance(right,list):
        assert len(left)==len(right)
        for a,b in zip(left,right): exact_values(a,b)
    elif type(right) is float:
        assert type(left) in (float,int) and struct.pack(">d",left)==struct.pack(">d",right)
    else:
        assert left==right

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",required=True,type=Path)
    p.add_argument("--oracle",required=True,type=Path)
    p.add_argument("--build",required=True,type=Path)
    a=p.parse_args()
    repo=a.repo.resolve()
    logs=[json.loads(line) for line in a.build.read_text(encoding="utf-8-sig").splitlines() if line.startswith("{")]
    bins=[row["executable"] for row in logs if row.get("reason")=="compiler-artifact"
          and row.get("target",{}).get("name")=="knowledge_export_probe" and row.get("executable")]
    assert len(bins)==1
    data=json.loads(a.oracle.read_text(encoding="utf-8"))
    assert data["pin"]==PIN
    original=[sys.executable,"-B","-X","utf8","-m","nanolize"]
    env={**os.environ,"PYTHONPATH":str(repo/"upstream"/"src"),"PYTHONIOENCODING":"utf-8",
         "NANOLIZE_CODEX_DEFAULTS":"disabled"}
    with TemporaryDirectory(prefix="nano-plan-probe-",dir=os.environ["RUNNER_TEMP"]) as temp:
        root=Path(temp)
        shutil.copyfile(a.oracle,root/"oracle.json")
        env["SUB_NANO_PLAN_PROBE_AREA"]=str(root)
        env["SUB_NANO_PLAN_PROBE_PUBLIC_REPO"]=str(repo)
        source=Path(data["cases"][0]["root"])
        historical=root/"historical-input.json"
        write(historical,data["historical"][0]["saved_plan"])
        # Reconcile the actual CLI surface; this never gives execution consent.
        unimplemented=run(original+["replan","--help"],root,env)
        assert unimplemented.returncode==2 and b"invalid choice" in unimplemented.stderr
        help_plan=run(original+["plan","--help"],root,env)
        assert help_plan.returncode==0 and b"--selection" in help_plan.stdout and b"--capabilities" in help_plan.stdout
        baseline=run(original+["scope-baseline",str(source),"--plan",str(historical),"--json"],root,env)
        assert baseline.returncode==2 and json.loads(baseline.stdout)=={
            "schema_version":1,"error":"PermissionError","message":"Executing repository checks requires allow_execution=True"}
        audit=run(original+["scope-audit",str(source),"--plan",str(historical),"--json"],root,env)
        assert audit.returncode in (0,1) and json.loads(audit.stdout)["operation"]=="check_scope_inspection"
        print("PASS pinned entry points: no replan CLI; plan accepts decisions; scope-audit only inspects; baseline refuses without permission",flush=True)
        rows=data["cases"][:3]
        sources={r["root"]:listing(Path(r["root"])) for r in rows}
        good=0
        for i,row in enumerate(rows):
            manifest=root/f"manifest-{i}.json"
            selection=root/f"selection-{i}.json"
            write(manifest,row["raw"])
            decision={"schema_version":3,"manifest_sha256":row["saved_plan"]["manifest_sha256"],
                      "retain_percent":row["rate"],"locked":[],"excluded":row["excluded"]}
            write(selection,decision)
            argv=["plan",row["root"],"--capabilities",str(manifest),"--selection",str(selection),"--json"]
            pinned=run(original+argv,root,env)
            assert pinned.returncode==0,(row["case"],pinned.returncode,pinned.stderr,pinned.stdout[:300])
            upstream=json.loads(pinned.stdout)
            assert upstream["operation"]=="capability_plan" and "scope_check" in upstream
            assert "plan_path" not in upstream and "html_path" not in upstream
            native=run(bins+argv,root,env)
            assert native.returncode==pinned.returncode==0,(
                "Expected actual bounded native plan subprocess to succeed",native.returncode,native.stderr,native.stdout)
            receipt=json.loads(native.stdout)
            assert receipt["operation"]=="native_test_plan_selection_projection" and receipt["whole_original_plan"] is False
            assert receipt["manifest_sha256"]==upstream["manifest_sha256"]
            exact_values(receipt["projection"],{key:upstream[key] for key in FIELDS})
            print(f"PASS actual CLI exit and 10 exact live projection sections, manifest SHA and float bits: {row['case']}",flush=True)
            good+=1
        assert good==3
        row=rows[0]
        manifest=root/"manifest-0.json"
        select=root/"selection-0.json"
        args=["plan",row["root"],"--capabilities",str(manifest),"--selection",str(select),"--json"]
        original_choice=json.loads(select.read_text(encoding="utf-8"))
        changed_digest=copy.deepcopy(original_choice); changed_digest["manifest_sha256"]="0"*64
        no_digest=copy.deepcopy(original_choice); del no_digest["manifest_sha256"]
        wrong_types=copy.deepcopy(original_choice); wrong_types["locked"]="not a list"
        extras=copy.deepcopy(original_choice); extras["obscureUnknown"]=False
        old=copy.deepcopy(original_choice); old["schema_version"]=2
        scenarios=[
            ("full saved historical plan is not a graph selection",data["historical"][0]["saved_plan"],[]),
            ("legacy schema-2 choices",old,[]),
            ("unknown selection field",extras,[]),
            ("missing manifest binding",no_digest,[]),
            ("wrong lock list type",wrong_types,[]),
            ("stale manifest digest",changed_digest,[]),
            ("not an object",[],[]),
            ("selection and preset together",original_choice,["--scope","all"]),
            ("zero retention",original_choice,["--retain","0"]),
        ]
        for label,body,flags in scenarios:
            write(select,body)
            expected=run(original+args+flags,root,env)
            native=run(bins+args+flags,root,env)
            assert expected.returncode==native.returncode==2,(label,expected.returncode,native.returncode)
            assert not expected.stderr and not native.stderr,(label,expected.stderr,native.stderr)
            assert native.stdout==expected.stdout,(label,expected.stdout,native.stdout)
            print(f"PASS exact original applicability refusal and exit: {label}",flush=True)
        native_help=run(bins+["plan","--help"],root,env)
        assert native_help.returncode==0 and all(flag in native_help.stdout for flag in (b"--capabilities",b"--selection",b"--json"))
        missing=run(bins+["plan",row["root"],"--selection",str(select),"--json"],root,env)
        original_missing=run(original+["plan",row["root"],"--selection",str(select),"--json"],root,env)
        assert missing.returncode==original_missing.returncode==2 and not missing.stdout and not original_missing.stdout
        assert b"--capabilities" in missing.stderr and b"--capabilities" in original_missing.stderr
        write(select,original_choice)
        stranger=root/"unowned-selection.json"
        write(stranger,original_choice)
        unsafe=[args[:5]+[str(stranger),"--json"],args+["--output",str(root/"never.json")],
                args[:1]+[str(root)]+args[2:]]
        for flags in unsafe:
            refused=run(bins+flags,root,env)
            assert refused.returncode==2
        assert not (root/"never.json").exists()
        assert all(listing(Path(path))==before for path,before in sources.items())
        print("PASS bounded input/manifest/source/selection guards and writer refusal; public source hashes unchanged")
        print("PASS 3 exact actual CLI projected outcomes / 30 fields / 9 exact applicability refusal streams")
        print("PASS largest remaining output is full upstream scope_check and unbounded modern plan envelope; neither claimed by this probe")

if __name__=="__main__":
    main()
