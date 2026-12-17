"""Original static measurements/receipt checks, generated from public project files only."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--repo",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    opts=cli.parse_args()
    repo=opts.repo.resolve()
    sys.path.insert(0,str(repo/"upstream/src"))
    from nanolize.code_size import measure_code_size, TOKENIZER, BINARY_ASSETS, DOCUMENT_NAMES, DOCUMENT_SUFFIXES, FREE_CATEGORIES
    from nanolize.ecosystems import ECOSYSTEMS
    from nanolize.records import canonical
    from nanolize.repository import collect_snapshot, SOURCE_SUFFIXES, MODULE_SUFFIXES, AGENT_DIRECTORIES
    from nanolize.rewrite import AGENT_FILES, TOP_TOOL_DIRECTORIES, TOP_TOOL_FILES
    from nanolize.verification import LAUNCHER_CONFIG_NAMES

    roots=repo/"upstream/examples"
    word=roots/"capability_project"
    shapes=roots/"structure_index"
    ordinary=json.loads((word/"capabilities.json").read_text(encoding="utf-8"))
    shape_manifest=json.loads((shapes/"capabilities.json").read_text(encoding="utf-8"))
    outside=Path(mkdtemp(prefix="subnano-token-"))
    parent=outside/"public baseline plus authored resource probes"
    shutil.copytree(word,parent)
    for name,body in {
        "README.txt":b"Documentation remains free when unmodified.\n",
        "picture.png":b"\x89PNG\x00dummy",
        "design.eps":b"Text with an asset suffix still counts.\r\n",
        "frozen.payload":b"\xff\x00\xfe",
        "tool-config.yaml":b"one: literal <|endoftext|>\rsecond: value\r\nthird: test\n",
        ".gitea/tool.py":b"STATIC_TOOL_PROBE = 9\n",
        "package.json":b'{"name":"example","private":true}\n',
        "module/entry.mts":b"export const VALUE = 4;\n",
        "vitest.config.ts":b"export default {};\n",
    }.items():
        p=parent/name
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(body)
    variant=outside/"candidate derived from frozen package"
    shutil.copytree(parent,variant)
    (variant/"README.txt").write_bytes(b"A changed file cannot be exempted merely because of its name.\n")
    (variant/"picture.png").write_bytes(b"New bytes that decode as configuration.\n")
    (variant/"tests/check_core.py").write_bytes(b"# changed test text now measures as source\n")
    (variant/"new.png").write_bytes(b"\x00\xffnew")
    (variant/"new_runtime.npy").write_bytes(b"\xff\xfeasset")
    (variant/"new_runtime.dat").write_bytes(b"runtime\0data")
    changed=outside/"public copy for snapshot digest mismatch"
    shutil.copytree(word,changed)
    stamp=changed/"edited.txt"
    stamp.write_bytes(b"alpha\n")

    cases=[]
    for label,root,raw,carry in [
        ("unmodified Word-count source and configuration",word,ordinary,[]),
        ("unmodified Shapes Python/C++ and configuration",shapes/"project",shape_manifest,[]),
        ("labeled declared tooling, documents, binary and carried baseline",parent,ordinary,["frozen.payload"]),
    ]:
        measured=measure_code_size(root,carried=carry)
        assert measured["complete"],measured["warnings"]
        cases.append(dict(case=label,root=str(root),raw=raw,carried=carry,expected=measured))
        print(f"PASS original measurement: {label}; {len(measured['inventory'])} counted and {len(measured['excluded_files'])} excluded")
    frozen=cases[-1]["expected"]
    projected=measure_code_size(variant,original=frozen)
    assert not projected["complete"],"Unreadable changed/new binary cases must mark an observed subtotal"
    assert projected["inventory"]["README.txt"]["category"]=="configuration"
    assert projected["inventory"]["tests/check_core.py"]["category"]=="source"
    assert projected["excluded_files"]["frozen.payload"]["category"]=="carried"
    assert all(projected["excluded_files"][name]["category"]=="unmeasured" for name in ["new.png","new_runtime.npy","new_runtime.dat"])
    print("PASS original unchanged-frozen exclusions; changed files count and three new binaries are unmeasured")

    before=collect_snapshot(changed)
    stamp.write_bytes(b"omega\n")
    old=measure_code_size(changed,snapshot=before)
    stamp.write_bytes(b"alpha\n")
    assert old["excluded_files"]["edited.txt"]["category"]=="unmeasured" and not old["complete"]
    print("PASS original same-size digest change produces an incomplete subtotal")

    def bad(total):
        altered=deepcopy(frozen)
        if total: altered["total_tokens"]+=1
        else: altered["tokenizer"]["encoding"]="different"
        try: measure_code_size(variant,original=altered)
        except ValueError as error: return str(error)
        raise AssertionError("Original accepted a malformed receipt")
    rules={"source":sorted(SOURCE_SUFFIXES),"modules":sorted(MODULE_SUFFIXES),"agents":sorted(AGENT_DIRECTORIES),
           "agent_files":sorted(AGENT_FILES),"top_dirs":sorted(TOP_TOOL_DIRECTORIES),"top_files":sorted(TOP_TOOL_FILES),
           "launchers":sorted(LAUNCHER_CONFIG_NAMES),"tokenizer":TOKENIZER,"document_names":sorted(DOCUMENT_NAMES),
           "document_suffixes":sorted(DOCUMENT_SUFFIXES),"binary_assets":sorted(BINARY_ASSETS),
           "free_categories":sorted(FREE_CATEGORIES),
           "ecosystems":{k:{"manifests":v.manifests,"source":v.source_suffixes,"declarations":v.declaration_suffixes,
                            "verifier":v.verifier_files} for k,v in ECOSYSTEMS.items()}}
    result=dict(pin="749b983b059d8ccc957b9e717709bb68a011b1b7",cases=cases,rules=rules,
        changed={"root":str(changed),"file":"edited.txt","before":"alpha\n","after":"omega\n","expected":old},
        candidate={"root":str(variant),"expected":projected,"invalid_total":bad(True),"invalid_policy":bad(False)})
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    opts.output.write_text(canonical(result)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
