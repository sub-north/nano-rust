"""Compare actual pinned CLI processes to an isolated Rust test subprocess."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run(command, root, env):
    return subprocess.run(command, cwd=root, env=env, capture_output=True, timeout=60)


def members(target):
    return {p.name:p.read_bytes() for p in target.iterdir()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--oracle",type=Path,required=True)
    parser.add_argument("--build",type=Path,required=True)
    args=parser.parse_args()
    repo=args.repo.resolve()
    oracle=args.oracle.resolve()
    build=[json.loads(line) for line in args.build.read_text(encoding="utf-8-sig").splitlines() if line.startswith("{")]
    binaries=[row["executable"] for row in build if row.get("reason")=="compiler-artifact"
        and row.get("target",{}).get("name")=="knowledge_export_probe" and row.get("executable")]
    assert len(binaries)==1
    data=json.loads(oracle.read_text(encoding="utf-8"))
    assert data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7"
    cases=data["compile_cases"]
    assert len(cases)==4
    env={**os.environ,"PYTHONPATH":str(repo/"upstream"/"src"),"PYTHONIOENCODING":"utf-8"}
    orig=[sys.executable,"-B","-X","utf8","-m","nanolize","knowledge-export"]
    native=[binaries[0],"knowledge-export"]
    count=0
    exact_streams=0
    with tempfile.TemporaryDirectory(prefix="nano-export-probe-",dir=os.environ["RUNNER_TEMP"]) as name:
        root=Path(name)
        (root/"out").mkdir()
        shutil.copyfile(oracle,root/"oracle.json")
        env["SUB_NANO_EXPORT_PROBE_AREA"]=str(root)
        env["SUB_NANO_EXPORT_PROBE_PUBLIC_REPO"]=str(repo)
        for i,row in enumerate(cases):
            plan=root/f"plan-{i}.json"
            target=root/"out"/f"package-{i}"
            plan.write_text(json.dumps(row["compiled_plan"],ensure_ascii=False),encoding="utf-8")
            cli=["--plan",str(plan),"--output",str(target)]
            for flags in ([],["--json"]):
                original=run(orig+cli+flags,root,env)
                assert original.returncode==0, (row["case"], original.returncode,
                    original.stderr.decode(errors="replace"), original.stdout.decode(errors="replace")[:300])
                want=members(target)
                assert want=={key:value.encode() for key,value in row["end_to_end_files"].items()}
                print(f"PASS pinned knowledge-export subprocess exit 0 and 6 actual disk bytes: {row['case']}",flush=True)
                orig_repeat=run(orig+cli+flags,root,env)
                assert orig_repeat.returncode==2 and members(target)==want
                shutil.rmtree(target)
                actual=run(native+cli+flags,root,env)
                assert actual.returncode==0, f"Native knowledge-export subprocess expected exit 0, got {actual.returncode}: {actual.stderr.decode(errors='replace')}"
                assert not original.stderr and not actual.stderr
                assert json.loads(actual.stdout)==json.loads(original.stdout),"Successful JSON receipt differs"
                exact_streams+=actual.stdout==original.stdout
                assert members(target)==want
                assert {f:hashlib.sha256(v).hexdigest() for f,v in members(target).items()}==row["end_to_end_hashes"]
                native_repeat=run(native+cli+flags,root,env)
                assert (native_repeat.returncode,native_repeat.stdout,native_repeat.stderr)==(
                    orig_repeat.returncode,orig_repeat.stdout,orig_repeat.stderr),"Existing-target refusal stream differs"
                assert members(target)==want
                shutil.rmtree(target)
                count+=1
                print(f"PASS matched native exit and full receipt, six files, and exact existing-destination refusal: {row['case']} / {'JSON' if flags else 'default'}",flush=True)
        missing=run(native+["--plan",str(plan),"--json"],root,env)
        orig_missing=run(orig+["--plan",str(plan),"--json"],root,env)
        assert missing.returncode==orig_missing.returncode==2 and not missing.stdout and not orig_missing.stdout
        assert b"--output" in missing.stderr and b"--output" in orig_missing.stderr
        malformed=root/"plan-0.json"
        malformed.write_text("[]",encoding="utf-8")
        for flags in ([],["--json"]):
            malformed_args=["--plan",str(malformed),"--output",str(root/"out"/"package-0")]+flags
            a,b=run(orig+malformed_args,root,env),run(native+malformed_args,root,env)
            assert (a.returncode,a.stdout,a.stderr)==(b.returncode,b.stdout,b.stderr)
            assert a.returncode==2
        assert not list((root/"out").iterdir())
        # The original allows a new outside-source destination; this branch
        # intentionally does not publish beyond its specific owned fixture.
        plan=root/"plan-3.json"
        extra=root/"different-parent"
        extra.mkdir()
        detached=["--plan",str(plan),"--output",str(extra/"unexpected"),"--json"]
        rejected=run(native+detached,root,env)
        assert rejected.returncode==2 and not list(extra.iterdir())
        assert "allocated runner" in json.loads(rejected.stdout)["message"]
        unsupported=root/"plan-3.json"
        changed=json.loads(unsupported.read_text(encoding="utf-8"))
        changed["unimplemented_frozen_input"]=True
        unsupported.write_text(json.dumps(changed),encoding="utf-8")
        declined=run(native+["--plan",str(unsupported),"--output",str(root/"out"/"package-3"),"--json"],root,env)
        assert declined.returncode==2 and "verified frozen fixture" in json.loads(declined.stdout)["message"]
        assert not list((root/"out").iterdir())
        print("PASS missing output usage exit, two exact non-object refusals, unknown frozen plan and unowned destination declined")
    assert count==8
    print(f"PASS {count} original/native success receipts, {6*count} byte+SHA comparisons (24 unique), {count} exact no-overwrite refusal streams; {exact_streams}/{count} byte-identical success stdout")


if __name__=="__main__":
    main()
