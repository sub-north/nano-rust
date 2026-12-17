// Derived from upstream/src/nanolize/mcp_server.py. Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//! Experimental MCP server: session bound to a single trusted local snapshot at launch.
#![allow(dead_code)]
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
        _=>return failed(&format!("Unknown tool: {name}")),
    };
    let Some(args)=params["arguments"].as_object() else{return failed("Expected object arguments")};
    let mut unknown:Vec<_>=args.keys().filter(|k|!known.contains(&k.as_str())).collect();
    unknown.sort();
    if !unknown.is_empty(){
        let labels=unknown.into_iter().take(20).map(|k|k.chars().take(80).collect::<String>()).collect::<Vec<_>>().join(", ");
        return failed(&format!("{name}: unknown parameter {labels} (parameters: {}). If a skill of the nanolize plugin told you to pass it, the plugin's skills are older than this runtime: install the plugin again.",known.join(", ")));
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
    let text=report.to_string();
    if text.len()>16*1024*1024{return failed("Report exceeds read-only response limit")}
    json!({"content":[{"type":"text","text":text}],"structuredContent":report,"isError":false})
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
        "tools/list"=>json!({"tools":[describe(INSPECT),describe(DISCOVER)]}),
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
