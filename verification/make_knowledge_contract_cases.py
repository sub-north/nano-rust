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
    from nanolize.knowledge import compile_knowledge, query_knowledge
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
    body={
        "upstream_commit":"749b983b059d8ccc957b9e717709bb68a011b1b7",
        "project":"upstream/examples/capability_project",
        "package":package,
        "queries":[{"arguments":q,"expected":query_knowledge(package,**q)} for q in queries],
        "expected_refusals":invalid,
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(canonical(body)+"\n",encoding="utf-8")
    print(f"PASS built actual upstream knowledge package, {len(queries)} query responses and {len(invalid)} refusals")

if __name__=="__main__":
    main()
