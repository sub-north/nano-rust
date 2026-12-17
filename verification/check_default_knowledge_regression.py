"""Default Windows build metadata and read-only CLI regression; no GUI or export actions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def call(exe,*args):
    process=subprocess.run([str(exe),*map(str,args)],capture_output=True,encoding="utf-8",timeout=25)
    if process.returncode!=0:
        raise AssertionError(f"Default read-only operation {args[0]} exited {process.returncode}: {process.stderr[:800]}")
    return json.loads(process.stdout)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--repo",type=Path,required=True)
    cli.add_argument("--exe",type=Path,required=True)
    args=cli.parse_args()
    exe=args.exe.resolve()
    root=args.repo.resolve()/"upstream"/"examples"/"capability_project"
    subprocess.run([sys.executable,str(args.repo/"verification/check_generated_subsystem.py"),str(exe),"gui"],check=True,timeout=20)
    identity=call(exe,"identity","--include-catalog")
    names={record["name"] for record in identity["catalog"]}
    assert names=={"discover","identity","inspect"} and identity["operation_count"]==3
    assert all(record["annotations"]["readOnlyHint"] is True for record in identity["catalog"])
    print("PASS default generated Windows GUI subsystem; exact 3 read-only identity entries; no export entry")
    info=call(exe,"inspect",root,"--limit",4,"--json")
    assert info["complete"] is True and info["metrics"]["source_files"]==3
    print("PASS default compiled executable inspected 3 actual public source files without executing target")
    typed=call(exe,"discover",root,"--json")
    assert typed["complete"] is True and typed["operation"]=="capability_discovery"
    assert set(typed["inventory"])=={"core.py","report.py","shared.py"}
    assert all(not hint.get("executed") for hint in typed["smoke_hints"])
    print("PASS default compiled executable discovery yields exact public source names; no smoke action executed")

if __name__=="__main__":
    main()
