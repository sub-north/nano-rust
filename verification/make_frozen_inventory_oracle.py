"""Freeze pinned public source project inventories and plan projections, without executing them."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--repo",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    args=a.parse_args()
    repo=args.repo.resolve()
    out=args.output.resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    syspath=repo/"upstream/src"
    sys.path.insert(0,str(syspath))
    from nanolize.capabilities import _source_inventory, _file_imports, _cut, frozen_findings, plan_capabilities, replan
    from nanolize.ecosystems import ECOSYSTEMS
    from nanolize.knowledge import _validated_plan
    from nanolize.records import canonical
    from nanolize.repository import collect_snapshot, SOURCE_SUFFIXES, MODULE_SUFFIXES, AGENT_DIRECTORIES
    from nanolize.rewrite import AGENT_FILES, TOP_TOOL_DIRECTORIES, TOP_TOOL_FILES
    from nanolize.verification import LAUNCHER_CONFIG_NAMES

    examples=repo/"upstream/examples"
    cap=examples/"capability_project"
    probe=Path(mkdtemp(prefix="subnano-frozen-"))/"controlled public fixture copy"
    shutil.copytree(cap,probe)
    for path,body in {
        "package.json":'{"name":"fixture-inventory-probe","private":true}\n',
        "modules/textual.mts":"export const word = 'fixture';\n",
        "modules/recording.mts":"\0fixture recording",
        "vitest.config.ts":"export default {};\n",
        "unowned_shape.cpp":"static int shape() { return 42; }\n",
        ".gitea/pipeline.py":"PIPELINE_TEST_DATA = 1\n",
        "pkg/.gitlab/nested.py":"PRODUCTION_TEST_DATA = 1\n",
        "pkg/.cursor/agent.py":"AGENT_TEST_DATA = 1\n",
    }.items():
        child=probe/path
        child.parent.mkdir(parents=True,exist_ok=True)
        child.write_bytes(body.encode())
    fixtures=[("public capabilities",cap),("public C++ and Python structure",examples/"structure_index/project"),
              ("public synthetic-config example",examples/"synthetic_config"),("labeled copy with ownership probes",probe)]
    rows=[]
    for name,root in fixtures:
        snapshot=collect_snapshot(root)
        inventory=_source_inventory(snapshot)
        rows.append({"case":name,"root":str(root),"inventory":inventory,
                     "git_head":snapshot.get("git_head"),
                     "manifest_inputs":{"file_imports":_file_imports(snapshot,inventory),"include_cut":_cut(snapshot,inventory),
                                        "frozen_findings":frozen_findings(snapshot)}})
        print(f"PASS pinned read-only snapshot: {name}, {len(inventory)} production paths")
    expected=rows[-1]["inventory"]
    for kept in ["modules/textual.mts","pkg/.gitlab/nested.py","unowned_shape.cpp"]: assert kept in expected,kept
    for held in ["modules/recording.mts","vitest.config.ts",".gitea/pipeline.py","pkg/.cursor/agent.py"]:
        assert held not in expected,held
    configured=Path(mkdtemp(prefix="subnano-pytest-"))/"controlled configuration fixture"
    shutil.copytree(cap,configured)
    (configured/"pytest.ini").write_text("[pytest]\npython_files = behavior_*.py\n",encoding="utf-8")
    (configured/"behavior_sample.py").write_text("def test_sample():\n    assert 1 == 1\n",encoding="utf-8")
    configured_inventory=_source_inventory(collect_snapshot(configured))
    assert "behavior_sample.py" not in configured_inventory
    print("PASS original ownership excludes the pytest-configured source-like file")
    manifest=json.loads((cap/"capabilities.json").read_text(encoding="utf-8"))
    plans=[]
    projection_fields=("kept","removed","retained_files","source_files","source_lines")
    for label,selection in [("full",[]),("omit report",["report"])]:
        plan=plan_capabilities(cap,manifest,excluded=selection)
        valid=_validated_plan(plan)
        assert valid==replan(plan)
        plans.append({"case":label,"plan":plan,"expected":{
            **{field:valid["selection"][field] for field in projection_fields},"protected_files":valid["protected_files"]
        }})
        print(f"PASS original entire frozen plan revalidates: {label}; protected/selected projection captured")
    denied=[]
    for selection in [["shared"],["unknown-id"]]:
        try: replan(plans[0]["plan"],excluded=selection)
        except ValueError as exc: denied.append({"excluded":selection,"upstream_error":str(exc)})
        else: raise AssertionError("Original failed to reject invalid scope")
    print("PASS pinned original rejects required dependency removal and unknown exclusions")
    rules={"source":sorted(SOURCE_SUFFIXES),"modules":sorted(MODULE_SUFFIXES),"agents":sorted(AGENT_DIRECTORIES),
           "agent_files":sorted(AGENT_FILES),"top_dirs":sorted(TOP_TOOL_DIRECTORIES),"top_files":sorted(TOP_TOOL_FILES),
           "launchers":sorted(LAUNCHER_CONFIG_NAMES),
           "ecosystems":{k:{"manifests":v.manifests,"source":v.source_suffixes,
                            "declarations":v.declaration_suffixes,"verifier":v.verifier_files} for k,v in ECOSYSTEMS.items()}}
    out.write_text(canonical({"pin":"749b983b059d8ccc957b9e717709bb68a011b1b7","rows":rows,
                              "plans":plans,"denied":denied,"rules":rules,
                              "unsupported":{"root":str(configured),"original_inventory":configured_inventory}})+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
