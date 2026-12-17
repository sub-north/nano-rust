// Derived from upstream/src/nanolize/mcp_server.py. Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//! Experimental MCP server: session bound to a single trusted local snapshot at launch.
#![allow(dead_code)]
#[path="../src/core_assets.rs"] mod core_assets;
#[path="../src/analysis.rs"] mod analysis;
#[path="../src/discovery.rs"] mod discovery;
#[path="../src/node.rs"] mod node;
#[path="../src/snapshot.rs"] mod snapshot;
#[path="../src/syntax.rs"] mod syntax;
use anyhow::{Result, ensure, Context};
use serde_json::{json, Value};
use std::{io::{self,BufRead,Read,Write},path::{Path,Prefix,Component}};

const INSPECT:&str="inspect_repository";
const DISCOVER:&str="discover_capabilities";
const IDENTITY:&str="operation_identity";
const CONTRACT_REVISION:u32=1;
const SCOPE:&str="native-read-only-mcp";
const NAMES:[&str;3]=[DISCOVER,INSPECT,IDENTITY];
const LIMIT:u64=1<<20;

struct Session {
    selected: String,
    analysis: analysis::Snapshot,
    discovery: Value,
}

fn open(path:&Path)->Result<Session>{
    ensure!(path.is_absolute() && matches!(path.components().next(),Some(Component::Prefix(p)) if matches!(p.kind(),Prefix::Disk(_))),"Expected an absolute local project path");
    let canonical=path.canonicalize()?;
    ensure!(canonical.is_dir() && canonical.parent().is_some() && matches!(canonical.components().next(),Some(Component::Prefix(p)) if matches!(p.kind(),Prefix::VerbatimDisk(_))),"Refusing entire drive or network path");
    let root=Path::new(canonical.to_str().context("Invalid path")?.trim_start_matches(r"\\?\"));
    let repo=snapshot::read(root,".")?;
    Ok(Session{selected:path.to_str().context("Invalid project path")?.to_owned(),analysis:repo.snapshot()?, discovery:discovery::discover(&repo)})
}

fn describe(name:&str)->Value{
    if name==IDENTITY{
        return json!({"name":name,"description":"Read this process's actual schemas, effects and version identity.",
            "inputSchema":{"type":"object","properties":{
                "expected_digest":{"anyOf":[{"type":"string","pattern":"^[a-f0-9]{64}$"},{"type":"null"}],"default":null},
                "include_catalog":{"type":"boolean","default":false}
            },"additionalProperties":false},
            "outputSchema":{"type":"object","additionalProperties":true},
            "annotations":{"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}});
    }
    let mut properties=json!({"path":{"type":"string","description":"Exact absolute path selected at startup"}});
    if name==INSPECT {
        properties["scope"]=json!({"type":"string","const":".","default":"."});
        properties["limit"]=json!({"type":"integer","minimum":1,"maximum":100,"default":20});
    }
    json!({"name":name,"description":if name==INSPECT{"Inspect the startup snapshot without executing project code."}else{"Discover capabilities from the startup snapshot; no output file or selectors."},
      "inputSchema":{"type":"object","properties":properties,"required":["path"],"additionalProperties":false},
      "outputSchema":{"type":"object","additionalProperties":true},
      "annotations":{"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}})
}

fn failed(reason:&str)->Value{
    json!({"content":[{"type":"text","text":reason}],"isError":true})
}
fn call(session:&Session,params:&Value)->Value{
    let name=params["name"].as_str().unwrap_or("");
    let known:&[&str]=match name{
        INSPECT=>&["limit","path","scope"],
        DISCOVER=>&["entrypoints","output","path"],
        IDENTITY=>&["expected_digest","include_catalog"],
        _=>return failed(&format!("Unknown tool: {name}")),
    };
    let empty=serde_json::Map::new();
    let Some(args)=params.get("arguments").map_or(Some(&empty),Value::as_object) else{return failed("Expected object arguments")};
    let mut unknown:Vec<_>=args.keys().filter(|k|!known.contains(&k.as_str())).collect();
    unknown.sort();
    if !unknown.is_empty(){
        let labels=unknown.into_iter().take(20).map(|k|k.chars().take(80).collect::<String>()).collect::<Vec<_>>().join(", ");
        return failed(&format!("{name}: unknown parameter {labels} (parameters: {}). If a skill of the nanolize plugin told you to pass it, the plugin's skills are older than this runtime: install the plugin again.",known.join(", ")));
    }
    if name==IDENTITY{
        return identity(args);
    }
    if !matches!(args.get("path").and_then(Value::as_str),Some(p) if p==session.selected || p==session.analysis.root){
        return failed("Only the startup repository is available");
    }
    let report=if name==INSPECT{
        if args.get("scope").is_some_and(|v|v!="."){return failed("Only the root snapshot is available")}
        let Some(limit)=args.get("limit").map_or(Some(20),Value::as_u64).filter(|n|(1..=100).contains(n)) else{return failed("Expected limit 1..100")};
        analysis::inspect(&session.analysis,limit as usize)
    }else{
        if args.len()!=1{return failed("Read-only discovery supports path only")}
        for ptr in ["/static_evidence/imports","/import_risks"]{
            if session.discovery.pointer(ptr).and_then(Value::as_array).is_some_and(|rows|rows.iter().filter(|r|r.get("how").is_some() || r["kind"]=="may_import_more").count()>1000){
                return failed("Large JavaScript discoveries are not yet available");
            }
        }
        session.discovery.clone()
    };
    result(report)
}

fn result(report:Value)->Value{
    let text=report.to_string();
    if text.len()>16*1024*1024{return failed("Report exceeds read-only response limit")}
    json!({"content":[{"type":"text","text":text}],"structuredContent":report,"isError":false})
}

fn canonical(value:&Value)->Value{
    match value{
        Value::Object(entries)=>{
            let sorted=entries.iter().map(|(k,v)|(k.clone(),canonical(v))).collect::<std::collections::BTreeMap<_,_>>();
            Value::Object(sorted.into_iter().collect())
        }
        Value::Array(entries)=>Value::Array(entries.iter().map(canonical).collect()),
        other=>other.clone()
    }
}
fn identity(args:&serde_json::Map<String,Value>)->Value{
    let expected=match args.get("expected_digest"){
        None|Some(Value::Null)=>None,
        Some(Value::String(s)) if s.len()==64 && s.bytes().all(|b|b.is_ascii_digit() || (b'a'..=b'f').contains(&b))=>Some(s.as_str()),
        _=>return failed("Error executing tool operation_identity: ValueError: Expected operation digest must be a lowercase SHA-256")
    };
    let Some(include)=args.get("include_catalog").map_or(Some(false),Value::as_bool) else {
        return failed("Expected include_catalog to be a boolean");
    };
    let version=env!("CARGO_PKG_VERSION");
    let catalog=NAMES.map(|name|{
        let tool=describe(name);
        let annotations=&tool["annotations"];
        json!({"name":name,"input_schema":tool["inputSchema"],"output_schema":tool["outputSchema"],
            "description":tool["description"],"annotations":annotations,
            "policy":{"revision":1,"effects":[if name==IDENTITY{"read_contract"}else{"read_target"}],
            "annotations":annotations,"target_content":if name==IDENTITY{"none"}else{"untrusted"}}})
    });
    let canonical=canonical(&json!({"schema_version":1,"contract_revision":CONTRACT_REVISION,
        "package_version":version,"operations":catalog}));
    let digest=snapshot::sha(canonical.to_string().as_bytes());
    let mut report=json!({"schema_version":1,"operation":"identity","version":version,
        "operation_count":catalog.len(),"operation_contract_digest":digest,"contract_revision":CONTRACT_REVISION,
        "catalog_scope":SCOPE,"compatibility":match expected {
            None=>"unknown",Some(value) if value==digest=>"aligned",Some(_)=>"mismatch"
        },"limits":["Effect annotations do not authorize commands or isolate execution.",
        "This scoped native MCP catalog is not the upstream catalog."]});
    if include{report["catalog"]=json!(catalog)}
    result(report)
}
fn rpc(session:&Session,q:Value)->Option<Value>{
    let id=q.get("id")?;
    let method=q["method"].as_str()?;
    if q["jsonrpc"]!="2.0" || !(id.is_string() || id.is_i64()){
        return Some(json!({"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid request"}}));
    }
    let result=match method{
        "initialize"=>json!({"protocolVersion":"2025-11-25","capabilities":{"tools":{"listChanged":false}},
            "serverInfo":{"name":"sub-nano-rust-readonly","version":env!("CARGO_PKG_VERSION")},
            "instructions":"Read-only snapshot selected by the operator at startup. No project execution, writes or other repositories."}),
        "ping"=>json!({}),
        "tools/list"=>json!({"tools":NAMES.map(describe)}),
        "tools/call"=>call(session,&q["params"]),
        _=>return Some(json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Method not found","data":method}}))
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}

fn main()->Result<()>{
    let mut args=std::env::args_os().skip(1);
    let dir=args.next().context("Usage: sub_nano_mcp ABSOLUTE_PROJECT_PATH")?;
    ensure!(args.next().is_none(),"Provide exactly one trusted local repository");
    let session=open(Path::new(&dir))?;
    let mut input=io::stdin().lock();
    let mut output=io::stdout().lock();
    let mut buf=Vec::new();
    loop{
        buf.clear();
        let n=(&mut input).take(LIMIT+1).read_until(b'\n',&mut buf)?;
        if n==0{break}
        ensure!(n as u64<=LIMIT,"Request exceeds 1 MiB");
        let reply=match serde_json::from_slice(&buf){
            Ok(q)=>rpc(&session,q),
            Err(_)=>Some(json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}))
        };
        if let Some(value)=reply{
            serde_json::to_writer(&mut output,&value)?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
    }
    Ok(())
}
