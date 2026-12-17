"""Pinned export audit in runner temp only; no target code or write outside fixtures."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
import json
import os
import sys

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    upstream=args.repo.resolve()/"upstream"
    sys.path.insert(0,str(upstream/"src"))
    from nanolize.capabilities import plan_capabilities
    from nanolize.knowledge import compile_knowledge, write_knowledge_package, read_knowledge_package
    from nanolize.knowledge_operations import _destination
    from nanolize.records import canonical

    public=upstream/"examples/capability_project"
    raw=json.loads((public/"capabilities.json").read_text(encoding="utf-8"))
    package=compile_knowledge(plan_capabilities(public,raw,excluded=["report"]))
    original={}
    with TemporaryDirectory(prefix="sub-nano-output-audit-") as tmp:
        area=Path(tmp)
        source=area/"preflight-source-placeholder"
        source.mkdir()
        target=area/"ordinary-new-output"
        in_tree=source/"new-package"
        reserved=source/".nanolize"/"new-package"
        assert _destination(target,root=source)==target and _destination(reserved,root=source)==reserved
        def refusal(label, func, allowed):
            try:func()
            except allowed as problem:
                original[label]=str(problem) if isinstance(problem,ValueError) else type(problem).__name__
                print(f"PASS original export refusal: {label}")
            else:raise AssertionError(f"Original did not refuse: {label}")
        refusal("inside source outside reserved destination",lambda:_destination(in_tree,root=source),ValueError)
        write_knowledge_package(package,target)
        assert read_knowledge_package(target)==package
        files={path.name:path.read_bytes() for path in target.iterdir()}
        refusal("existing output preflight",lambda:_destination(target,root=source),ValueError)
        refusal("existing output writer",lambda:write_knowledge_package(package,target),FileExistsError)
        assert {path.name:path.read_bytes() for path in target.iterdir()}==files
        absent=area/"missing-parent"/"new-package"
        assert _destination(absent,root=source)==absent
        refusal("missing parent not created",lambda:write_knowledge_package(package,absent),FileNotFoundError)
        assert not absent.parent.exists()

        link=area/"link-directory"
        link.symlink_to(target,target_is_directory=True)
        refusal("reparse directory preflight",lambda:_destination(link/"new-package",root=source),ValueError)
        refusal("reparse directory writer",lambda:write_knowledge_package(package,link/"new-package"),ValueError)
        assert not (target/"new-package").exists()
        link.unlink() if os.name!="nt" else os.rmdir(link)
        direct=area/"interrupted-direct-output"
        real_open=os.open
        seen=0
        def interrupt(path,*rest,**kwargs):
            nonlocal seen
            if Path(path).parent==direct:
                seen+=1
                if seen==3:
                    assert direct.is_dir() and len(list(direct.iterdir()))==2
                    raise OSError("Injected ordinary runner writer failure")
            return real_open(path,*rest,**kwargs)
        try:
            with patch("nanolize.knowledge.os.open",new=interrupt):
                write_knowledge_package(package,direct)
        except OSError as problem:
            assert str(problem)=="Injected ordinary runner writer failure"
        else:raise AssertionError("Original writer fault injection did not take effect")
        partial=sorted(path.name for path in direct.iterdir())
        assert len(partial)==2
        refusal("partial original rejected by reader",lambda:read_knowledge_package(direct),ValueError)
        print("OBSERVED original direct destination becomes visible before all six files exist and retains two on caught mid-write failure")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(canonical({"pin":"749b983b059d8ccc957b9e717709bb68a011b1b7",
        "package":package,"hashes":{name:hashlib.sha256(content).hexdigest() for name,content in files.items()},
        "original_refusals":original,"retained_partial_members":partial})+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
