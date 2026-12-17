"""Capture the upstream selected carry and budgets using real raw public manifests."""
import argparse
import hashlib
from copy import deepcopy
import json
from pathlib import Path
import shutil
import struct
import sys
from tempfile import mkdtemp

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--with-static-cut", action="store_true")
    p.add_argument("--with-es-imports", action="store_true")
    p.add_argument("--with-rule2-partition", action="store_true")
    p.add_argument("--with-saved-replay", action="store_true")
    p.add_argument("--with-replay-boundary",action="store_true")
    p.add_argument("--with-native-knowledge-compile",action="store_true")
    p.add_argument("--with-end-to-end-knowledge",action="store_true")
    args=p.parse_args()
    repo=args.repo.resolve()
    sys.path.insert(0,str(repo/"upstream/src"))
    from nanolize.capabilities import carried_paths, held_findings, plan_capabilities, replan
    from nanolize.scopes import _scopes, circles, partition
    from nanolize.knowledge import _validated_plan, build_knowledge, compile_knowledge, write_knowledge_package, read_knowledge_package, query_knowledge
    from nanolize.code_size import TOKENIZER, BINARY_ASSETS, DOCUMENT_NAMES, DOCUMENT_SUFFIXES, FREE_CATEGORIES
    from nanolize.ecosystems import ECOSYSTEMS
    from nanolize.records import canonical, digest
    from nanolize.repository import SOURCE_SUFFIXES, MODULE_SUFFIXES, AGENT_DIRECTORIES
    from nanolize.rewrite import AGENT_FILES, TOP_TOOL_DIRECTORIES, TOP_TOOL_FILES
    from nanolize.rewrite_policy import author_budget
    from nanolize.verification import LAUNCHER_CONFIG_NAMES

    public=repo/"upstream/examples"
    word_orig=public/"capability_project"
    shape_orig=public/"structure_index"
    word=json.loads((word_orig/"capabilities.json").read_text(encoding="utf-8"))
    shapes=json.loads((shape_orig/"capabilities.json").read_text(encoding="utf-8"))
    private=Path(mkdtemp(prefix="subnano-selected-budget-"))
    word_ed=private/"word fixture"
    shape_ed=private/"shapes fixture"
    shutil.copytree(word_orig,word_ed)
    shutil.copytree(shape_orig/"project",shape_ed)
    (word_ed/"carry.csv").write_bytes(b"kind,value\noutside,one\n")
    (shape_ed/"shapes"/"native"/"lookup.csv").write_bytes(b"key,value\nnon-source,2\n")
    (shape_ed/"shapes"/"native"/"ordinary.csv").write_bytes(b"keep configuration token accounting\n")
    (shape_ed/"external.csv").write_bytes(b"name,data\noutside,keep\n")
    linked=private/"linked-carry refusal only"
    shutil.copytree(word_ed,linked)
    (linked/"redirect.csv").symlink_to(linked/"carry.csv")
    carry_word=deepcopy(word)
    carry_word["carry"]=["shared.py","carry.csv","report.py"]
    carry_shapes=deepcopy(shapes)
    carry_shapes["capabilities"][5]["paths"]=["./shapes/native/","scripts/build.sh"]
    carry_shapes["carry"]=["shapes/native/lookup.csv","shapes/native/area.cpp","external.csv"]
    overlap=deepcopy(carry_shapes)
    overlap["capabilities"][1]["paths"].append("shapes/native")
    empty=private/"empty zero-token project"
    empty.mkdir()
    (empty/"empty.py").touch()
    minimal={"schema_version":1,"name":"Empty receipt probe","goal":"Retain a single empty declaration stub",
             "capabilities":[{"id":"core","label":"Keep empty stub","paths":["empty.py"],"required":True}],"checks":[]}

    def canonical_failure(raw,root,exclude,rate):
        try: plan_capabilities(root,raw,excluded=exclude,retain_percent=rate)
        except ValueError as problem: return str(problem)
        raise AssertionError("Pinned original accepted undeclared test refusal")

    # One labeled fixture covers behavior not present in the seven originals:
    # ordinary mixed checks, recovered mixed retirement, a separate count
    # bucket, and a pinned-only leaf that does not prove its own coverage.
    mixed_root=private/"selected-check classification probe"
    shutil.copytree(word_orig,mixed_root)
    for rel in ["tests/test_check_scope.py","tests/test_nanolize_recovered_check_scope.py"]:
        (mixed_root/rel).write_bytes(b"def test_scope():\n    assert True\n")
    def scoped(name,caps,rel="tests/test_check_scope.py",role="contract",**extra):
        return {"name":name,"argv":["python","-m","pytest",rel],"capabilities":caps,"role":role,
                "inputs":[rel],"test_nodes":[rel+"::test_scope"],**extra}
    mixed=deepcopy(word)
    mixed["checks"]=[check for check in mixed["checks"] if check["name"]!="original-counting"]
    mixed["checks"].extend([
        scoped("mixed-ordinary",["core","report"],role="original"),
        scoped("mixed-recovered",["shared","report"],rel="tests/test_nanolize_recovered_check_scope.py"),
        scoped("count-only-core",["core"],count=True),
        scoped("pinned-only-core",["core"],pinned=True),
        scoped("no-capabilities",[],role="original"),
    ])

    inputs=[
        ("unmodified Word-count",word_orig,word,["report"],50,True,[]),
        ("unmodified Shapes",shape_orig/"project",shapes,["native"],33.25,True,[]),
        ("carried source leaves its optional owner",word_ed,carry_word,["report"],37.5,True,["report.py"]),
        ("legacy explicit carry retains optional original",word_ed,carry_word,["report"],37.5,False,[]),
        ("source and non-source resource follow removed directory",shape_ed,carry_shapes,["native"],61.25,True,
            ["shapes/native/area.cpp","shapes/native/lookup.csv"]),
        ("overlap leaves non-source and source carried through another owner",shape_ed,overlap,["native"],61.25,True,[]),
        ("zero-token source and full retention",empty,minimal,[],80,True,[]),
        ("one labeled mixed/recovered/count/pinned probe",mixed_root,mixed,["report"],50,True,[]),
    ]
    if args.with_static_cut:
        cut_root=private/"authored static include probe"
        for rel, content in {
            "app/main.cpp": ('#include "shared.h"\n'
                             '#include "stdio.h"\n'
                             '#include <isolated.h>\n'
                             '#include <compat/feature.h>\n'
                             '#include <collision.h>\n'
                             '#include <stdlib.h>\n'
                             '#include "./main.cpp"\n'
                             '#if 0\n# include <extra.h>\n#endif\n'
                             'const int sample = 7;\n'),
            "app/shared.h": "/* adjacent quoted match */\n",
            "app/stdio.h": "/* adjacent standard name wins only for a quote */\n",
            "kit/isolated.h": "/* unique non-standard bracket */\n",
            "kit/compat/feature.h": "/* unique from explicit suffix */\n",
            "other/feature.h": "/* same basename, different suffix */\n",
            "kit/extra.h": "/* static even inside a disabled branch */\n",
            "kit/shared.h": "/* quoted sibling takes precedence */\n",
            "other/collision.h": "/* ambiguous angle */\n",
            "kit/collision.h": "/* ambiguous angle */\n",
            "kit/stdlib.h": "/* angle form does not shadow a standard header */\n",
        }.items():
            file=cut_root/rel
            file.parent.mkdir(parents=True,exist_ok=True)
            file.write_bytes(content.encode("utf-8"))
        cut_manifest={"schema_version":1,"name":"Static include fixture","goal":"Trace selected source without preprocessor execution",
                      "capabilities":[{"id":"app","label":"Keep public app","paths":["app"],"required":True},
                                      {"id":"vendors","label":"Leave out optional files","paths":["kit","other"]}],
                      "checks":[]}
        inputs.append(("one labeled static C and C++ include probe",cut_root,cut_manifest,["vendors"],50,True,[]))
    if args.with_es_imports:
        es_root=private/"authored Node source probe"
        for rel, content in {
            "packages/client/package.json": '{"name":"fixture-client","type":"module"}\n',
            "packages/client/src/entry.ts": (
                'import { preferred } from "./shared.js";\n'
                'import type { Options } from "./bridge.js";\n'
                'export { marker } from "./public.js";\n'
                'import "./side-effect.js";\n'
                'export const load = () => import("./late.js");\n'
                'export const value: Options = { value: preferred };\n'
            ),
            "packages/client/src/shared.js": "export const preferred = 2;\n",
            "packages/client/src/shared.ts": "export const preferred = 1;\n",
            "packages/client/src/bridge.js": "export const bridge = 3;\n",
            "packages/client/src/bridge.d.ts": "export interface Options { value: number }\n",
            "packages/client/src/public.js": "export const marker = 4;\n",
            "packages/client/src/side-effect.js": "export const effect = 5;\n",
            "packages/client/src/late.js": "export const late = 6;\n",
            "outside/page.js": 'import { utility } from "./util.js";\nexport const result=utility;\n',
            "outside/util.js": "export const utility = 7;\n",
        }.items():
            file=es_root/rel
            file.parent.mkdir(parents=True,exist_ok=True)
            file.write_bytes(content.encode("utf-8"))
        es_manifest={"schema_version":1,"name":"Static ES import fixture",
                     "goal":"Trace declared Node-package modules without running source or tooling",
                     "capabilities":[{"id":"core","label":"Retain runtime source","paths":["packages","outside"],"required":True}],
                     "checks":[]}
        inputs.append(("one labeled nested Node package ES import probe",es_root,es_manifest,[],50,True,[]))
    if args.with_rule2_partition:
        # A different two-capability manifest on the original, unmodified public
        # example; no generated program source and no test commands run.
        base_two={"schema_version":1,"name":"Word count: two owner scopes",
                  "goal":"Bind counting, shared normalization and reporting to their actual original files",
                  "capabilities":[
                      {"id":"count","label":"Keep counting and normalization","paths":["core.py","shared.py"],"required":True},
                      {"id":"report","label":"Keep optional reporting","paths":["report.py"],"depends_on":["count"]},
                  ],
                  "checks":deepcopy(word["checks"])}
        for check in base_two["checks"]:
            check["capabilities"]=["report" if item=="report" else "count" for item in check["capabilities"]]
        cycle=deepcopy(base_two)
        cycle["capabilities"][0]["depends_on"]=["report"]
        inputs.extend([
            ("public two-cap scope, acyclic and retained",word_orig,base_two,[],50,True,[]),
            ("public two-cap scope, optional owner removed",word_orig,base_two,["report"],50,True,[]),
            ("public two-cap scope, dependency cycle",word_orig,cycle,[],50,True,[]),
        ])
    cases=[]
    for label,root,raw,excluded,rate,modern,left in inputs:
        plan=plan_capabilities(root,raw,excluded=excluded,retain_percent=rate,_carry_follows_selection=modern)
        valid=_validated_plan(plan)
        assert valid["selection"].get("carry_left_out",[])==left,(label,valid["selection"])
        result={key:valid[key] for key in ("selection","source_budget","baseline","protected_configuration_files","complete","warnings")}
        if args.with_static_cut: result["scopes"]=valid["scopes"]
        if args.with_es_imports: result["file_imports"]=valid["file_imports"]
        scope_limit=None
        if args.with_rule2_partition:
            if label.startswith("public two-cap scope"): scope_limit=130
            inside=_scopes(valid,scope_limit)
            result["scope_partition"]={"internal":inside,"public":partition(valid,scope_limit),"circles":circles(valid)}
            print(f"PASS original rule-2 scope partition: {label}; cap={scope_limit}; {result['scope_partition']['public']}")
            if label.endswith("acyclic and retained"):
                assert len(inside)>=2 and any(scope.get("parts",0)>1 for scope in inside),inside
                assert set(valid["selection"]["kept"])=={"count","report"} and any(scope["after"] for scope in inside)
            if label.endswith("optional owner removed"):
                assert valid["selection"]["removed"]==["report"] and all("report.py" not in scope["files"] for scope in inside)
            if label.endswith("dependency cycle"):
                assert result["scope_partition"]["circles"]==[["count","report"]] and len(valid["warnings"])==1
                print("PASS original warning binds precisely the public two-cap dependency cycle")
        result.update(checks=valid["checks"],unverified_capabilities=valid["unverified_capabilities"],
                      author_budget=author_budget(valid),carried_paths=carried_paths(valid),
                      carried_paths_measured=carried_paths(valid,measured=True),
                      normalized_carry=valid["manifest"].get("carry",[]))
        # Provide the original IEEE-754 result too. A decoded JSON decimal is
        # not evidence of the original double when a fast parser rounds it.
        bits={f"{parent}.{field}":struct.pack(">d",result[parent][field]).hex()
              for parent,field in [
                  ("selection","retained_percent"),("selection","source_retained_percent"),
                  ("source_budget","target_lines"),
              ]}
        cases.append(dict(case=label,root=str(root),raw=raw,excluded=excluded,rate=rate,carry_follows_selection=modern,budget_double_bits=bits,
                          saved_plan=plan,with_check_scope=True,with_static_cut=args.with_static_cut,with_es_imports=args.with_es_imports,with_rule2_partition=args.with_rule2_partition,scope_limit=scope_limit,
                          expected=result,expected_inventory=valid["inventory"],expected_measurement=valid["size_measurement"],
                          original_ownership=[{k:v for k,v in row.items() if k in ("id","paths","files")} for row in plan["capabilities"]]))
        print(f"PASS pinned {label}; left_out={left}; source={valid['selection']['source_tokens']}; "
              f"configuration={valid['selection']['configuration_tokens']}; target={valid['source_budget']['target_tokens']}")
    if args.with_static_cut:
        authored=cases[8]["saved_plan"]
        assert authored["scopes"]["includes"]=={"app/main.cpp":["app/shared.h","app/stdio.h","kit/compat/feature.h","kit/extra.h","kit/isolated.h"]},authored["scopes"]
        assert "kit/isolated.h" not in authored["selection"]["retained_files"]
        print("PASS original cut keeps static edges in full inventory after optional owner removal; ignores self, ambiguity, and standard angle shadow")
    if args.with_es_imports:
        es=cases[9]["saved_plan"]
        prefix="packages/client/src/"
        expected={prefix+"entry.ts":[prefix+file for file in [
            "bridge.d.ts","bridge.js","late.js","public.js","shared.ts","side-effect.js"
        ]]}
        assert es["file_imports"]==expected,es["file_imports"]
        assert "outside/page.js" in es["inventory"]
        print("PASS original ES graph: nested package, outside gate, written-for priority, declaration plus JS, type-only, re-export and literal dynamic")
    mixed_plan=cases[7]["saved_plan"]
    classified={k:[check["name"] for check in bucket] for k,bucket in mixed_plan["checks"].items()}
    assert classified["count"]==["count-only-core"]
    assert "mixed-ordinary" in classified["needs_adaptation"]
    assert "mixed-recovered" in classified["retired"] and "original-reporting" in classified["retired"]
    assert {"pinned-only-core","no-capabilities"}<=set(classified["retained"])
    assert mixed_plan["unverified_capabilities"]==["core"],mixed_plan["unverified_capabilities"]
    print(f"PASS original distinct mixed/recovered/count/pinned branches: {classified}")
    print("PASS original pinned and count checks do not verify the core leaf")

    invalid_checks=[]
    for title,name,edit in [
        ("count false","count-only-core",lambda check:check.update(count=False)),
        ("count cannot be both pinned","count-only-core",lambda check:check.update(pinned=True)),
        ("pinned needs a nonempty selection","pinned-only-core",lambda check:check.update(capabilities=[])),
        ("test-node file must exist","pinned-only-core",lambda check:check.update(test_nodes=["tests/not-there.py::test_scope"])),
        ("unknown check capability","mixed-ordinary",lambda check:check.update(capabilities=["not-in-manifest"])),
    ]:
        raw=deepcopy(mixed)
        edit(next(check for check in raw["checks"] if check["name"]==name))
        try: plan_capabilities(mixed_root,raw,excluded=["report"])
        except ValueError as err: invalid_checks.append(dict(case=title,root=str(mixed_root),raw=raw,excluded=["report"],rate=50,with_check_scope=True,upstream_error=str(err)))
        else: raise AssertionError("Pinned original accepted invalid check selector")
        print(f"PASS pinned original malformed-check refusal: {title}")
    tampered=[]
    for title,index,mutate in [
        ("manifest hash no longer matches the raw reviewed input",0,lambda plan:plan.__setitem__("manifest_sha256","0"*64)),
        ("frozen complete measurement totals silently altered",1,lambda plan:plan["size_measurement"].__setitem__("total_tokens",plan["size_measurement"]["total_tokens"]+1)),
        ("modern carry-left-out list does not match the original",4,lambda plan:plan["selection"].__setitem__("carry_left_out",["external.csv"])),
        ("schema bool cannot be a version",0,lambda plan:plan.__setitem__("schema_version",True)),
        ("saved selected check was moved to retained",0,lambda plan:plan["checks"]["retained"].append(plan["checks"]["retired"].pop())),
    ]:
        candidate=deepcopy(cases[index]["saved_plan"])
        mutate(candidate)
        try: _validated_plan(candidate)
        except ValueError as err: tampered.append({"case":title,"base_case":index,"saved_plan":candidate,"upstream_error":str(err)})
        else: raise AssertionError("Pinned original trusted the deliberately changed saved field")
        print(f"PASS pinned original rejects saved-plan alteration: {title}")
    if args.with_static_cut:
        title="saved include cannot name its own source"
        candidate=deepcopy(cases[8]["saved_plan"])
        candidate["scopes"]["includes"]["app/main.cpp"]=["app/main.cpp"]
        try: _validated_plan(candidate)
        except ValueError as err: tampered.append({"case":title,"base_case":8,"saved_plan":candidate,"upstream_error":str(err)})
        else: raise AssertionError("Original accepted a self-edge in the saved cut")
        print("PASS original rejects a self-edge in frozen includes")
    if args.with_es_imports:
        title="saved ES import cannot repeat a source target"
        candidate=deepcopy(cases[9]["saved_plan"])
        targets=candidate["file_imports"]["packages/client/src/entry.ts"]
        targets.insert(0,targets[0])
        try: _validated_plan(candidate)
        except ValueError as err: tampered.append({"case":title,"base_case":9,"saved_plan":candidate,"upstream_error":str(err)})
        else: raise AssertionError("Original accepted a duplicate saved import")
        print("PASS original rejects a repeated source edge in frozen imports")
    graph_refusals=[]
    if args.with_rule2_partition:
        for title, raw, edit, excluded in [
            ("unresolved dependency",base_two,lambda m:m["capabilities"][1].update(depends_on=["nonexistent"]),[]),
            ("self dependency",base_two,lambda m:m["capabilities"][1].update(depends_on=["report"]),[]),
            ("required owner removed through cycle",cycle,lambda m:None,["report"]),
        ]:
            bad=deepcopy(raw)
            edit(bad)
            try: plan_capabilities(word_orig,bad,excluded=excluded)
            except ValueError as err: graph_refusals.append(dict(case=title,root=str(word_orig),raw=bad,excluded=excluded,rate=50,
                with_check_scope=True,with_static_cut=True,with_es_imports=True,with_rule2_partition=True,upstream_error=str(err)))
            else: raise AssertionError("Original accepted an invalid dependency graph")
            print(f"PASS original exact graph refusal: {title}")
    historical=[]
    replay_refusals=[]
    if args.with_saved_replay:
        def all_float_bits(v,path=""):
            if type(v) is float: return {path:struct.pack(">d",v).hex()}
            if isinstance(v,dict):
                return {k:b for name,val in v.items() for k,b in all_float_bits(val,path+"/"+name.replace("~","~0").replace("/","~1")).items()}
            if isinstance(v,list):
                return {k:b for i,val in enumerate(v) for k,b in all_float_bits(val,path+"/"+str(i)).items()}
            return {}
        for title,index,has_imports in [
            ("historical Word-count with imports but no scope rule",0,True),
            ("historical Shapes with neither rule nor imports",1,False),
            ("historical explicit carry with imports and no scope rule",3,True),
            ("historical two-owner cycle without rule warning",12,True),
        ]:
            row=deepcopy(cases[index])
            frozen=row["saved_plan"]
            archival=replan(frozen,scopes=None,file_imports=frozen.get("file_imports") if has_imports else None,
                            warnings=frozen["size_measurement"]["warnings"])
            expected=_validated_plan(archival)
            assert expected==archival and "scopes" not in expected and ("file_imports" in expected)==has_imports
            if index==12:
                assert expected["warnings"]==[] and "circle" in frozen["warnings"][0]
            if index==3:
                assert "carry_left_out" not in expected["selection"] and "report.py" in carried_paths(expected)
            assert "findings" not in expected
            row.update(case=title,saved_plan=archival,with_saved_replay=True,expected_replay=expected,
                       expected_legacy_partition=_scopes(expected),replay_float_bits=all_float_bits(expected))
            historical.append(row)
            print(f"PASS original full saved-plan historical replay: {title}; {len(expected)} top-level fields; scopes={len(row['expected_legacy_partition'])}")
        mutations=[
            ("frozen manifest no longer binds raw source",0,lambda p:p["manifest"].update(goal="Changed, not freshly reviewed")),
            ("frozen graph ownership changed",0,lambda p:next(node for node in p["capabilities"] if node["id"]=="core").update(files=[])),
            ("an unrecorded empty findings key cannot be injected",1,lambda p:p.update(findings=[])),
            ("older frozen import graph cannot name its own file",0,lambda p:p["file_imports"].update({"core.py":["core.py"]})),
            ("unknown saved replay field cannot be persisted",0,lambda p:p.update(unreviewed_replay=True)),
            ("unsupported saved scope rule",0,lambda p:p.update(scopes={"rule":99,"max_tokens":72000})),
        ]
        for title,index,mutate in mutations:
            bad=deepcopy(historical[index]["saved_plan"])
            mutate(bad)
            try: _validated_plan(bad)
            except ValueError as err: replay_refusals.append({"case":title,"base_case":index,"saved_plan":bad,"upstream_error":str(err)})
            else: raise AssertionError("Original accepted a deliberately altered historical plan")
            print(f"PASS original historical replay refusal: {title}")
    replay_boundary=[]
    if args.with_replay_boundary:
        assert args.with_saved_replay
        # Independent witness of the original test_capabilities.py contract.
        # Only an isolated copy of public source gets the malformed fixtures;
        # the fixture is never imported, executed, rewritten or published.
        blocked=private/"original blocking findings probe"
        shutil.copytree(word_orig,blocked)
        (blocked/"stubs").mkdir()
        (blocked/"stubs"/"blocker.py").write_bytes(b"def broken(\n")
        raw=deepcopy(word)
        raw["capabilities"].append({"id":"stubs","label":"Optional stubs","parent":"app","paths":["stubs"]})
        for label,exclude,expected_complete in [
            ("optional unparseable owner not selected",["report","stubs"],True),
            ("unparseable owner retained",["report"],False),
        ]:
            live=plan_capabilities(blocked,raw,excluded=exclude)
            saved=_validated_plan(replan(live,scopes=None))
            held=held_findings(saved)
            assert saved["complete"]==expected_complete and len(saved["findings"])==1
            assert saved["findings"][0]["code"]=="unparsable" and len(held)==int(not expected_complete)
            assert saved["findings"][0]["path"]=="stubs/blocker.py"
            replay_boundary.append(dict(case=label,root=str(blocked),raw=raw,excluded=exclude,rate=50,
                saved_plan=saved,with_check_scope=True,with_static_cut=True,with_es_imports=True,
                with_rule2_partition=True,with_saved_replay=True,with_measured_findings=True,
                expected_replay=saved,expected_held=held,expected_legacy_partition=_scopes(saved),
                replay_float_bits=all_float_bits(saved)))
            print(f"OBSERVED original accepts nonempty frozen finding: {label}; complete={saved['complete']}; held={len(held)}")
        # An original frozen reader can accept a logically consistent record
        # with a forged fingerprint. Our new gate must rebind it to the bytes
        # in the controlled fresh snapshot rather than trust this claim.
        synthetic=deepcopy(replay_boundary[0]["saved_plan"])
        synthetic["findings"][0]["sha256"]="0"*64
        assert _validated_plan(synthetic)["findings"][0]["sha256"]=="0"*64
        print("OBSERVED original frozen-only reader cannot identify a modified finding fingerprint without a fresh snapshot")
    compile_cases=[]
    compile_refusals=[]
    if args.with_native_knowledge_compile:
        assert args.with_saved_replay
        def contract(key,capabilities,statement,kind="behavior",status="reviewed",evidence_ids=(),details=None):
            return {"id":key,"capabilities":capabilities,"statement":statement,"kind":kind,"status":status,
                    "evidence_ids":list(evidence_ids),"details":details or {}}
        evidence=[{"id":"observed-requirements","kind":"observation","description":"An independent owner observation, not an executed verification."}]
        enrichment={"schema_version":1,"overview":"Selected word-count semantic requirements.",
            "evidence":evidence,
            "contracts":[
                contract("normalize-summary",["shared"],"The resource shared.py consumes Unicode text."),
                contract("normalize-categories",["shared"],"The resource shared.py defines normalization categories.",kind="data"),
                contract("normalize-interface",["shared"],"Normalization described by shared.py returns an ordered sequence.",kind="interface"),
                contract("cross-file-record",["core"],"The resource shared.py and core.py work together."),
                contract("mixed-output",["core","report"],"Define a stable output record for both operations."),
                contract("word-count-details",["core"],"Return a stable dictionary and reject unsupported limits.",status="observed",
                         evidence_ids=["observed-requirements"],details={"inputs":["A sequence of words."],"errors":["An unsupported limit is refused."],
                            "diagnostics":["An explanation accompanies an invalid limit."],"performance":["A bounded input has a bounded observed latency."]}),
                contract("report-reference-from-kept",["core"],"Documentation for output is described by report.py."),
                contract("retired-report",["report"],"The optional report uses a compact layout."),
                contract("all-output",[],"Every delivery must preserve the selected public interface.",kind="acceptance"),
            ],
            "relations":[{"id":"outside-required","source":"core","target":"report","kind":"required","status":"reviewed","evidence_ids":[]}]}
        modern_carry=deepcopy(cases[2])
        current=modern_carry["saved_plan"]
        modern_carry.update(saved_plan=_validated_plan(replan(current,scopes=None,warnings=current["size_measurement"]["warnings"])),
                            with_saved_replay=True)
        for label,raw,extra in [
            ("public Word-count scopes without enrichment",historical[0],None),
            ("public Shapes scopes without enrichment",historical[1],None),
            ("modern carry and manual mixed requirements",modern_carry,enrichment),
            ("legacy carry and the same manual mixed requirements",historical[2],enrichment),
        ]:
            row=deepcopy(raw)
            bare=row["saved_plan"]
            manifest=bare["manifest"]
            scope_plan=bare if extra is None else _validated_plan(replan(bare,manifest={**manifest,"knowledge":build_knowledge(manifest,extra)}))
            compiled=compile_knowledge(scope_plan)
            assert compiled["behavior_verified"] is False
            if extra:
                assert {item["code"] for item in compiled["blocking_issues"]}=={"mixed_scope_contract","excluded_required_relationship"}
                assert all(item["status"]=="unknown" for item in compiled["contracts"] if item["id"].startswith("u-"))
                assert compiled["requirement_evidence"]["core"]["input_validation"]["status"]=="evidence_available"
                assert compiled["requirement_evidence"]["core"]["diagnostics"]["status"]=="evidence_available"
                assert compiled["requirement_evidence"]["core"]["performance"]["status"]=="evidence_available"
                body={item["id"]:item for item in compiled["contracts"]}
                assert {"normalize-interface","cross-file-record","word-count-details","all-output"}<=body.keys()
                assert "normalize-summary" not in body and "normalize-categories" not in body and "retired-report" not in body
                assert ("report-reference-from-kept" in body)==label.startswith("modern")
                assert any("2 records" in item["statement"] and "shared.py" in item["statement"] for item in body.values())
                assert all(item["id"]!="observed-requirements" for item in compiled["evidence"])
            row.update(case=label,enrichment=extra,compiled_plan=scope_plan,expected_compiled=compiled,
                       compiled_canonical=canonical(compiled),compiled_sha=digest(compiled),compiled_plan_float_bits=all_float_bits(scope_plan))
            if args.with_end_to_end_knowledge:
                folder=private/"pinned compiled knowledge output"/("case-"+str(len(compile_cases)))
                folder.parent.mkdir(exist_ok=True)
                write_knowledge_package(compiled,folder)
                members={file.name:file.read_bytes() for file in folder.iterdir()}
                assert set(members)=={"index.json","overview.md","capabilities.json","contracts.jsonl","relations.jsonl","evidence.jsonl"}
                readback=read_knowledge_package(folder)
                assert readback==compiled
                try: write_knowledge_package(compiled,folder)
                except FileExistsError: pass
                else: raise AssertionError("Pinned no-overwrite directory protection failed")
                assert members=={file.name:file.read_bytes() for file in folder.iterdir()}
                cap=readback["scope"]["kept"][0]
                args_for_queries=[
                    {},
                    {"capability_id":cap,"limit":6},
                    {"query":"Report","limit":1},
                    {"query":"DIAGNOSTICS","limit":24},
                    {"query":"\u202fSTRUCTURE\u2003knowledge","limit":4},
                ]
                matches=[{"input":q,"result":query_knowledge(readback,**q)} for q in args_for_queries]
                negatives=[]
                for q in [{"capability_id":"not-a-selected-capability"},{"limit":0},{"query":"q"*1001}]:
                    try: query_knowledge(readback,**q)
                    except ValueError as err: negatives.append({"input":q,"error":str(err)})
                    else: raise AssertionError("Pinned query accepted a malformed request")
                row.update(end_to_end_files={name:content.decode("utf-8") for name,content in members.items()},
                           end_to_end_hashes={name:hashlib.sha256(content).hexdigest() for name,content in members.items()},
                           end_to_end_queries=matches,end_to_end_query_refusals=negatives)
                print(f"PASS original package wrote and read 6 files; original protected repeat and returned 5 queries plus 3 refusals: {label}")
            compile_cases.append(row)
            print(f"PASS original compiled package {label}; contracts={len(compiled['contracts'])}; "
                  f"blockers={len(compiled['blocking_issues'])}; sha256={compiled['package_sha256']}")
        for label,source,mutate,extra in [
            ("unexplained frozen compiler input",compile_cases[0],lambda p:p.update(unknown_compiler_shape=True),None),
            ("enrichment source binding mismatch before compilation",compile_cases[0],lambda p:None,
             {"schema_version":1,"source_binding":{"graph_sha256":"a"*64,"content_sha256":"b"*64,"git_head":"c"*40}}),
        ]:
            bad=deepcopy(source)
            mutate(bad["saved_plan"])
            bad.update(case=label,enrichment=extra)
            try:
                bare=_validated_plan(bad["saved_plan"])
                candidate=bare if extra is None else replan(bare,manifest={**bare["manifest"],"knowledge":build_knowledge(bare["manifest"],extra)})
                compile_knowledge(candidate)
            except ValueError as err: compile_refusals.append({**bad,"upstream_error":str(err)})
            else: raise AssertionError("Original did not refuse altered compiler input: "+label)
            print(f"PASS original pre-compilation refusal: {label}")
    refused=[]
    for label,carry,excluded,rate in [
        ("duplicate raw carry",["core.py","core.py"],[],50),
        ("nonnormal carry",["./core.py"],[],50),
        ("test is not carry",["tests/check_core.py"],[],50),
        ("missing ordinary carry",["no-such-carry.csv"],[],50),
        ("linked carry",["redirect.csv"],[],50),
        ("boolean percentage",[],[],True),
        ("zero percentage",[],[],0),
        ("percentage above 100",[],[],101),
        ("removal of protected dependency",[],["shared"],50),
    ]:
        bad=deepcopy(word)
        bad["carry"]=carry
        denied_root=linked if label=="linked carry" else word_ed
        refusal=canonical_failure(bad,denied_root,excluded,rate)
        refused.append(dict(case=label,root=str(denied_root),raw=bad,excluded=excluded,rate=rate,upstream_error=refusal))
        print(f"PASS pinned exact refusal: {label}")
    rules={"source":sorted(SOURCE_SUFFIXES),"modules":sorted(MODULE_SUFFIXES),"agents":sorted(AGENT_DIRECTORIES),
           "agent_files":sorted(AGENT_FILES),"top_dirs":sorted(TOP_TOOL_DIRECTORIES),"top_files":sorted(TOP_TOOL_FILES),
           "launchers":sorted(LAUNCHER_CONFIG_NAMES),"tokenizer":TOKENIZER,"document_names":sorted(DOCUMENT_NAMES),
           "document_suffixes":sorted(DOCUMENT_SUFFIXES),"binary_assets":sorted(BINARY_ASSETS),
           "free_categories":sorted(FREE_CATEGORIES),"ecosystems":{k:{"manifests":v.manifests,"source":v.source_suffixes,
                "declarations":v.declaration_suffixes,"verifier":v.verifier_files} for k,v in ECOSYSTEMS.items()}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(canonical(dict(pin="749b983b059d8ccc957b9e717709bb68a011b1b7",
                                            cases=cases,refused=refused,saved_refusals=tampered,invalid_checks=invalid_checks,graph_refusals=graph_refusals,historical=historical,replay_refusals=replay_refusals,replay_boundary=replay_boundary,compile_cases=compile_cases,compile_refusals=compile_refusals,rules=rules))+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
