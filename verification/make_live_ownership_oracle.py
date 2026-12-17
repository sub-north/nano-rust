"""Run pinned live ownership and selection on original manifests, without running checks."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    repo=args.repo.resolve()
    sys.path.insert(0,str(repo/"upstream/src"))
    from nanolize.capabilities import plan_capabilities
    from nanolize.records import canonical

    examples=repo/"upstream/examples"
    cap=examples/"capability_project"
    shape=examples/"structure_index"
    core=json.loads((cap/"capabilities.json").read_text(encoding="utf-8"))
    shapes=json.loads((shape/"capabilities.json").read_text(encoding="utf-8"))

    directory=deepcopy(shapes)
    directory["capabilities"][5]["paths"]=["./shapes//native/","scripts/build.sh"]
    overlap=deepcopy(core)
    overlap["capabilities"][0]["paths"]=["."]
    cases=[]
    projected=("kept","removed","retained_files","source_files","source_lines")
    for label,root,raw,excluded in [
        ("unmodified public Python manifest",cap,core,["report"]),
        ("unmodified public Python/C++ structure manifest",shape/"project",shapes,["native"]),
        ("labeled normalized directory selector",shape/"project",directory,["native"]),
        ("labeled overlapping root selector",cap,overlap,["report"]),
    ]:
        original=plan_capabilities(root,raw,excluded=excluded)
        ownership=[]
        for row in original["capabilities"]:
            ownership.append({key:value for key,value in row.items() if key!="own_tokens"})
        cases.append(dict(case=label,root=str(root),raw=raw,inventory=original["inventory"],
                          expected_ownership=ownership,excluded=excluded,
                          expected_selection={key:original["selection"][key] for key in projected},
                          protected_files=original["protected_files"]))
        print(f"PASS pinned scan and live ownership: {label}, {len(ownership)} capabilities, {len(original['inventory'])} source files")
    unsafe=Path(mkdtemp(prefix="subnano-selector-link-"))/"fixture"
    shutil.copytree(cap,unsafe)
    (unsafe/"redirected.py").symlink_to(unsafe/"core.py")
    denied=[]
    for label,root,edit in [
        ("duplicate normalized selectors",cap, lambda nodes:nodes[1].update(paths=["core.py","./core.py"])),
        ("existing test-only selector",cap, lambda nodes:nodes[1].update(paths=["tests/check_core.py"])),
        ("missing ordinary selector",cap, lambda nodes:nodes[1].update(paths=["not-in-tree.py"])),
        ("dot-dot parent travel",cap, lambda nodes:nodes[1].update(paths=["../other.py"])),
        ("selector to symbolic link",unsafe, lambda nodes:nodes[1].update(paths=["redirected.py"])),
        ("known-node parent cycle",cap, lambda nodes:nodes[0].update(parent="core")),
    ]:
        raw=deepcopy(core)
        edit(raw["capabilities"])
        try: plan_capabilities(root,raw,excluded=[])
        except ValueError as error: denied.append(dict(case=label,root=str(root),raw=raw,upstream_error=str(error)))
        else: raise AssertionError(f"Original failed to refuse {label}")
        print(f"PASS pinned original refused {label}")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(canonical({"pin":"749b983b059d8ccc957b9e717709bb68a011b1b7","cases":cases,"denied":denied})+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
