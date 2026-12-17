"""Generate real public-package cases from the pinned NVIDIA oracle; never execute target code."""
from copy import deepcopy
from pathlib import Path
import argparse
import json
import sys

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--repo", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    repo=args.repo.resolve(strict=True)
    sys.path.insert(0, str(repo/"upstream/src"))
    from nanolize.capabilities import plan_capabilities
    from nanolize.knowledge import build_knowledge, compile_knowledge, query_knowledge
    from nanolize.records import canonical, digest

    project=repo/"upstream/examples/capability_project"
    manifest=json.loads((project/"capabilities.json").read_text(encoding="utf-8"))
    plan=plan_capabilities(project,manifest,excluded=[])
    package=compile_knowledge(plan)
    first=package["capabilities"][0]["id"]
    queries=[
        {"capability_id":first,"limit":1},
        {"query":"return","limit":10},
        {"query":"no-contractor-has-this-token", "limit":20},
    ]
    def redigest(p):
        p["package_sha256"]=digest({k:v for k,v in p.items() if k!="package_sha256"})
        return p
    def mutate(name,change,rehash=True):
        p=deepcopy(package)
        change(p)
        if rehash: redigest(p)
        try: query_knowledge(p)
        except ValueError as err: return {"name":name,"package":p,"upstream_error":str(err)}
        raise AssertionError(f"Pinned upstream did not reject the proposed mutation: {name}")

    invalid=[
        mutate("outer digest changed",lambda p:p.__setitem__("package_sha256","0"*64),False),
        mutate("claimed verified behavior",lambda p:p.__setitem__("behavior_verified",True)),
        mutate("unrecognized top-level field",lambda p:p.__setitem__("unexpected_field",True)),
        mutate("malformed manifest binding",lambda p:p["bindings"].__setitem__("manifest_sha256","not-a-sha")),
        mutate("removed capability still in kept scope",lambda p:p["scope"].__setitem__("kept",[])),
        mutate("derived requirement evidence altered",lambda p:p.__setitem__("requirement_evidence",{})),
    ]
    rich_manifest = deepcopy(manifest)
    base_contract = {"kind":"interface","status":"reviewed","evidence_ids":[]}
    rich_contracts = [
        {**base_contract, "id":"global-rule","capabilities":[],
         "statement":"Keep the global compatibility rule even when a search has no matches."},
        {**base_contract, "id":"unicode-rule","capabilities":["core"],
         "statement":"Straße normalization follows the public behavior contract.",
         "details":{"inputs":["Accept normalized Unicode input."],"errors":["Preserve the same invalid input refusal."]}},
        {**base_contract, "id":"mixed-scope-rule","capabilities":["core","report"],
         "statement":"Preserve the linked records of both public workflows."},
    ]
    long_statement = ("Optional retrieval records must remain subject to the response budget and cannot erase mandatory requirements. " * 36).strip()
    rich_contracts += [
        {**base_contract,"id":f"budget-case-{i:03d}","capabilities":["core"],
         "statement":long_statement} for i in range(90)
    ]
    rich_manifest["knowledge"] = build_knowledge(rich_manifest, {"schema_version":1,"contracts":rich_contracts})
    rich=compile_knowledge(plan_capabilities(project,rich_manifest,excluded=[]))
    reduced=compile_knowledge(plan_capabilities(project,rich_manifest,excluded=["report"]))
    rich_queries=[
        ("explicit unicode casefold", rich, {"capability_id":"core","query":"STRASSE","limit":5}),
        ("required global survives zero matches",rich,{"query":"definitely absent concept","limit":20}),
        ("optional retrieval trimming",rich,{"capability_id":"core","query":"response budget","limit":100}),
        ("mixed scope blocking evidence",reduced,{"capability_id":"core","limit":3}),
        ("Python control separator splits search terms", rich, {"capability_id":"core","query":"response\x1cbudget","limit":2}),
        ("selected capability requirements survive zero matches", rich, {"capability_id":"core","query":"nonexistent key","limit":2}),
    ]
    rich_expected=[{"case":label,"arguments":options,"expected":query_knowledge(p,**options)}
                   for label,p,options in rich_queries]
    assert len(rich_expected[0]["expected"]["matches"]) == 1
    assert not rich_expected[1]["expected"]["matches"] and rich_expected[1]["expected"]["global_contracts"]
    assert rich_expected[2]["expected"]["truncated"] and rich_expected[2]["expected"]["omitted_contracts"] > 0
    assert rich_expected[3]["expected"]["scope_blocked"]
    bad_args=[]
    for label, opts in [
        ("bool is not a limit", {"limit": True}),
        ("zero limit", {"limit": 0}),
        ("too many records", {"limit": 101}),
        ("float limit", {"limit": 3.0}),
        ("null explicit limit",{"limit":None}),
        ("missing capability", {"capability_id":"not-a-capability"}),
        ("wrong query type", {"query":["a"]}),
        ("query above Unicode code point limit",{"query":"\U0001F512"*1001}),
    ]:
        try: query_knowledge(rich,**opts)
        except ValueError as problem:
            bad_args.append({"case":label,"arguments":opts,"upstream_error":str(problem)})
        else: raise AssertionError(f"Pin must refuse {label}")
    body={
        "argument_refusals":bad_args,
        "rich_packages":{"full":rich,"reduced":reduced},
        "rich_queries":rich_expected,
        "upstream_commit":"749b983b059d8ccc957b9e717709bb68a011b1b7",
        "project":"upstream/examples/capability_project",
        "package":package,
        "queries":[{"arguments":q,"expected":query_knowledge(package,**q)} for q in queries],
        "expected_refusals":invalid,
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(canonical(body)+"\n",encoding="utf-8")
    print(f"PASS built actual upstream knowledge package, {len(queries)+len(rich_queries)} query responses and {len(invalid)} package plus {len(bad_args)} argument refusals")

if __name__=="__main__":
    main()
