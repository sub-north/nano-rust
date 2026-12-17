"""Read its exact public fixtures, not user data or target scripts, and run pinned build_knowledge."""
import argparse
import ast
from copy import deepcopy
import json
from pathlib import Path
import sys

class LiteralRepeats(ast.NodeTransformer):
    def visit_BinOp(self,node):
        if isinstance(node.op,ast.Mult) and isinstance(node.left,ast.Constant) and isinstance(node.right,ast.Constant):
            text,count=node.left.value,node.right.value
            if isinstance(text,str) and len(text)<=8 and type(count) is int and 0<=count<=128:
                return ast.Constant(text*count)
        raise AssertionError("Unexpected non-literal original fixture expression")

def assigned(node, target):
    for candidate in ast.walk(node):
        if isinstance(candidate,ast.Assign) and any(ast.unparse(t)==target for t in candidate.targets):
            return ast.literal_eval(LiteralRepeats().visit(deepcopy(candidate.value)))
    raise AssertionError("Pinned original assignment not found")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    upstream=args.repo.resolve()/"upstream"
    sys.path.insert(0,str(upstream/"src"))
    from nanolize.capabilities import plan_capabilities
    from nanolize.knowledge import build_knowledge
    from nanolize.records import canonical, digest
    from nanolize import prompts

    file=upstream/"tests"/"test_knowledge.py"
    tree=ast.parse(file.read_text(encoding="utf-8"))
    tests=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="KnowledgeTests")
    functions={node.name:node for node in tests.body if isinstance(node,ast.FunctionDef)}
    original_test=assigned(functions["setUp"],"self.manifest")
    understanding=assigned(functions["test_graph_relationships_are_evidence_with_their_counts_and_no_requirement"],"understanding")
    examples=upstream/"examples"
    wp=examples/"capability_project"
    sp=examples/"structure_index"
    original_word=plan_capabilities(wp,json.loads((wp/"capabilities.json").read_text(encoding="utf-8")))["manifest"]
    original_shape=plan_capabilities(sp/"project",json.loads((sp/"capabilities.json").read_text(encoding="utf-8")))["manifest"]

    # The original default interface record of test_knowledge.py:item and
    # the actual original enrichment acceptance/decline forms.
    def item(**changes):
        row={"id":"api","capabilities":["core"],"kind":"interface","statement":"The result contains one integer.",
             "status":"reviewed","evidence_ids":[],"details":{"outputs":["One integer."]}}
        return {**row,**changes}
    def enrich(*items,**kw):
        return {"schema_version":1,"contracts":list(items),**kw}

    bound={**original_test,"understanding":understanding}
    binding=build_knowledge(bound)["source_binding"]
    original_item=build_knowledge(original_test,enrich(item()))
    existing={**original_test,"knowledge":original_item}
    modified={**existing,"goal":"This reviewed semantic intent differs."}
    graph=deepcopy(original_test)
    graph["capabilities"][0].update(surface="external",interface=["run() returns a structured result."])
    reordered=deepcopy(original_word)
    reordered["capabilities"].reverse()

    cases=[]
    for label,manifest,enrichment in [
        ("unmodified public Word-count canonical manifest",original_word,None),
        ("unmodified public Shapes canonical manifest",original_shape,None),
        ("literal original public unit fixture and features",original_test,None),
        ("original manual enrichment and stored unknowns",original_test,enrich(item())),
        ("read previously enriched and properly bound library",existing,None),
        ("original sourced reference counts and provenance",bound,None),
        ("bound review with explicit matching source binding and Unicode",bound,
            enrich(item(status="observed",evidence_ids=["observation"]),
                   source_binding=binding,overview="Structure révisée ☑ avec provenance.",
                   evidence=[{"id":"observation","kind":"observation","description":"A caller-supplied observation; no runner was invoked."}])),
        ("manifest order does not change canonical semantic result",reordered,None),
    ]:
        result=build_knowledge(manifest,enrichment)
        assert any(record["kind"]=="unknown" for record in result["contracts"])
        if label.startswith("manifest order "):
            assert result==build_knowledge(original_word)
        cases.append({"case":label,"manifest":manifest,"enrichment":enrichment,
                      "expected":result,"canonical":canonical(result),"sha256":digest(result)})
        print(f"PASS original library {label}; contracts={len(result['contracts'])}; relations={len(result['relations'])}; evidence={len(result['evidence'])}")

    invalid_digest=deepcopy(bound)
    invalid_digest["understanding"]["source"]["git_head"]="bad"
    private_manifest=deepcopy(original_test)
    private_manifest["capabilities"][1]["description"]="Reads /home/alice/project/impl.py"
    bad_id=deepcopy(original_test)
    bad_id["capabilities"][0]["id"]=".bad"
    duplicate_evidence={"id":"dup","kind":"review","description":"Independent reviewed input."}
    negatives=[]
    for label,manifest,extra in [
        ("boolean schema is not revision one",original_test,{"schema_version":True}),
        ("unknown enrichment field",original_test,{"schema_version":1,"arbitrary":False}),
        ("source digest does not describe a bound graph",invalid_digest,None),
        ("explicit enrichment source binding differs",bound,{"schema_version":1,"source_binding":{}}),
        ("previously enriched library semantics changed",modified,None),
        ("existing library cannot repeat contract id",existing,enrich(item())),
        ("duplicate enrichment contract id",original_test,enrich(item(),item())),
        ("duplicate enrichment evidence id",original_test,enrich(evidence=[duplicate_evidence,duplicate_evidence])),
        ("unknown referenced capability",original_test,enrich(item(capabilities=["missing"]))),
        ("repeated capability reference",original_test,enrich(item(capabilities=["core","core"]))),
        ("unknown evidence reference",original_test,enrich(item(evidence_ids=["absent"]))),
        ("observation needs provenance",original_test,enrich(item(status="observed"))),
        ("required relation needs explicit review",original_test,enrich(
            relations=[{"id":"r","source":"core","target":"optional","kind":"required","status":"extracted","evidence_ids":[]}])),
        ("manifest description contains a synthetic local path",private_manifest,None),
        ("contract statement contains a synthetic local path",original_test,enrich(item(statement="Reads /home/alice/project/impl.py"))),
        ("details contain implementation content",original_test,enrich(item(details={"defaults":["def body(): return 1"]}))),
        ("evidence description leaks a raw source identifier",original_test,enrich(
            evidence=[{"id":"leak","kind":"graph","description":"Reference symbol:hidden_impl"}])),
        ("graph contract disallows independent enrichment",graph,enrich(item())),
        ("invalid capability identifier",bad_id,None),
        ("earlier version knowledge test facts are not accepted",original_test,enrich(item(tested_by=["legacy"]))),
    ]:
        try: build_knowledge(manifest,extra)
        except ValueError as err: negatives.append({"case":label,"manifest":manifest,"enrichment":extra,"error":str(err)})
        else: raise AssertionError("Original accepted intentionally invalid library input: "+label)
        print(f"PASS original library refusal: {label}")
    metadata={"unestablished":prompts.text("shared.knowledge.statement.unestablished"),
              "related":prompts.render("shared.knowledge.statement.related_references",counted="${counted}")}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(canonical({"pin":"749b983b059d8ccc957b9e717709bb68a011b1b7","cases":cases,"negatives":negatives,"catalog":metadata})+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
