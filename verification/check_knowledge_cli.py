"""Run actual native and pinned NVIDIA CLIs against isolated, public-derived package directories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"upstream/src"))
from nanolize.knowledge import write_knowledge_package


def execute(command,args,cwd,env):
    return subprocess.run([*command,*args],cwd=cwd,env=env,stdin=subprocess.DEVNULL,
                          capture_output=True,encoding="utf-8",timeout=90)


def package_bytes(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}


def assert_result(result,upstream,expected,label):
    assert result.returncode==upstream.returncode==0,(label,result.returncode,upstream.returncode,result.stderr[:250],upstream.stderr[:250])
    assert not result.stderr and not upstream.stderr,(label,result.stderr[:250],upstream.stderr[:250])
    output=json.loads(result.stdout)
    assert output==json.loads(upstream.stdout)==expected,label
    assert len(json.dumps(output,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode())<=256*1024,label


def options(args):
    flags={"capability_id":"--capability","query":"--query","limit":"--limit"}
    for name,value in args.items():
        if isinstance(value,bool):
            raise AssertionError("Use direct argparse values when testing CLI; JSON bool is not a CLI int")
        yield from (flags[name],str(value))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--exe",type=Path,required=True)
    parser.add_argument("--oracle",type=Path,required=True)
    args=parser.parse_args()
    oracle=json.loads(args.oracle.read_text(encoding="utf-8"))
    assert oracle["upstream_commit"]=="749b983b059d8ccc957b9e717709bb68a011b1b7"
    exe=[str(args.exe.resolve(strict=True))]
    python=[sys.executable,"-B","-X","utf8","-m","nanolize"]
    orig_env=dict(os.environ,PYTHONPATH=str(ROOT/"upstream/src"),PYTHONIOENCODING="utf-8",
                  NANOLIZE_CODEX_DEFAULTS="disabled")
    native_env={k:v for k,v in os.environ.items() if not k.upper().startswith("PYTHON")}
    if sys.platform == "win32":
        windows=os.environ["SystemRoot"]
        native_env["PATH"]=os.pathsep.join([str(Path(windows)/"System32"),windows, r"C:\Program Files\Git\cmd"])
    else:
        # The headless app must not fall back to Python, shell or providers.
        native_env["PATH"]="/nonexistent-sub-nano-cli-path"
    with TemporaryDirectory(prefix="subnano-cli-public-") as run:
        base=Path(run)
        examples=[("public package",oracle["package"]),("rich package",oracle["rich_packages"]["full"]),
                  ("reduced package",oracle["rich_packages"]["reduced"])]
        receipts={}
        packages={}
        for relative,package in examples:
            path=base/relative
            write_knowledge_package(package,path)
            packages[package["package_sha256"]]=relative
            receipts[relative]=package_bytes(path)

        def native(cmd):
            return execute(exe,cmd,base,native_env)

        def original(cmd):
            return execute(python,cmd,base,orig_env)

        for n,row in enumerate(oracle["queries"]+oracle["rich_queries"]):
            relative=packages[row["expected"]["package_sha256"]]
            path=str(base/relative) if n%2 else relative
            # Default human rendering is JSON in the pinned upstream.
            extra=[] if n==0 else ["--json"]
            cmd=["knowledge-query",path,*options(row["arguments"]),*extra]
            assert_result(native(cmd),original(cmd),row["expected"],row.get("case",f"public sample {n}"))
            print(f"PASS exact process output and status: {row.get('case',f'public sample {n}')}")

        public="public package"
        valid=[("inline flags and explicit separator",["knowledge-query","--capability=core","--limit=1","--json","--",public]),
               ("abbreviated backed flags",["knowledge-query",public,"--cap=core","--lim=+01","--j"])]
        for label,cmd in valid:
            expected=json.loads(original(cmd).stdout)
            assert_result(native(cmd),original(cmd),expected,label)
            print(f"PASS {label}")
        help_result=native(["knowledge-query","--help"])
        assert help_result.returncode==0 and not help_result.stderr
        assert all(word in help_result.stdout for word in ("package_dir","--capability","--query","--limit","--json"))
        print("PASS help without opening a directory")

        for flags in ([],[public,"--query"],[public,"--bogus"],[public,"--limit=3.0"],[public,"extra"]):
            cmd=["knowledge-query",*flags,"--json"]
            n= native(cmd)
            p=original(cmd)
            assert n.returncode==p.returncode==2 and not n.stdout and n.stderr and not p.stdout and p.stderr,(flags,n,p)
        print("PASS five malformed command forms return 2 with no record stdout")

        bad_configs=[(public,["--limit=0"]),(public,["--limit=101"]),(public,["--capability=unknown"]),
                     (public,["--query="+"🔒"*1001])]
        digest_path=base/"tampered digest"
        shutil.copytree(base/public,digest_path)
        (digest_path/"evidence.jsonl").write_bytes(b"unexpected data")
        bad_configs.append((digest_path.name,[]))
        extra_path=base/"extra file"
        shutil.copytree(base/public,extra_path)
        (extra_path/"not-a-package-file.txt").touch()
        bad_configs.append((extra_path.name,[]))
        for path,flags in bad_configs:
            cmd=["knowledge-query",path,*flags,"--json"]
            n=native(cmd); p=original(cmd)
            assert n.returncode==p.returncode==2 and not n.stderr and not p.stderr,(path,flags,n,p)
            assert json.loads(n.stdout)==json.loads(p.stdout) and "error" in json.loads(n.stdout),(path,flags,n,p)
        print("PASS six upstream-matched structured refusals with no record data")

        hard=base/"hardlinked"
        shutil.copytree(base/public,hard)
        os.link(hard/"contracts.jsonl",base/"linked file")
        symlinked_file=base/"linked package member"
        shutil.copytree(base/public,symlinked_file)
        (symlinked_file/"contracts.jsonl").unlink()
        (symlinked_file/"contracts.jsonl").symlink_to(base/public/"contracts.jsonl")
        directory_link=base/"linked folder"
        directory_link.symlink_to(base/public,target_is_directory=True)
        if sys.platform == "win32":
            unsafe=[str(hard),str(symlinked_file),str(directory_link),str(base/public/"notdir:stream"),
                    r"\\.\NUL",r"\\127.0.0.1\synthetic-subnano-fixture\package",str(base/public/".."/public),
                    str(base/"AUX.txt"),str(base/"CoM¹")]
        else:
            ancestor=base/"real ancestor"
            ancestor.mkdir()
            shutil.copytree(base/public,ancestor/"child")
            parent_link=base/"linked ancestor"
            parent_link.symlink_to(ancestor,target_is_directory=True)
            fifo=base/"fifo member"
            shutil.copytree(base/public,fifo)
            (fifo/"contracts.jsonl").unlink()
            os.mkfifo(fifo/"contracts.jsonl")
            ordinary_file=base/"regular as package"
            ordinary_file.write_text("neither a directory nor an archive")
            # Traversal is a lexical refusal even when it would resolve to
            # an ordinary directory. Missing package paths fail closed as well.
            unsafe=[str(hard),str(symlinked_file),str(directory_link),str(parent_link/"child"),
                    str(fifo),str(ordinary_file),str(base/public/".."/public),str(base/"missing package")]
        for path in unsafe:
            resp=native(["knowledge-query",path,"--json"])
            assert resp.returncode==2 and not resp.stderr,(path,resp)
            error=json.loads(resp.stdout)
            assert error["error"]=="ValueError" and "operation" not in error,(path,error)
        print(f"PASS {len(unsafe)} local-path/handle policy refusals, without returning records")

        for rel,before in receipts.items():
            assert package_bytes(base/rel)==before,"Knowledge query modified a public fixture"
        if sys.platform == "win32":
            for command, flags in [("inspect",["--limit=2"]),("discover",[])]:
                cmd=[command,str(ROOT/"upstream/examples/capability_project"),*flags,"--json"]
                n=native(cmd); p=original(cmd)
                assert n.returncode==p.returncode and json.loads(n.stdout)==json.loads(p.stdout),(command,n.stderr,p.stderr)
            print("PASS Inspect/Discover regression matches pinned CLI; package file hashes unchanged")
        else:
            export_target=base/"forbidden export"
            result=native(["knowledge-export","--plan","not-read.json","--output",str(export_target)])
            assert result.returncode==2 and not result.stdout and not export_target.exists()
            print("PASS Linux app is read-only and has no export route; package file hashes unchanged")


if __name__=="__main__":
    main()
