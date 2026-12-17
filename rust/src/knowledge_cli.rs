// Native read-only adapter for NVIDIA Nanolize's knowledge-query command.
// Original CLI: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    ffi::{OsStr, OsString},
    io::Write,
    path::{Component, PathBuf},
    sync::LazyLock,
};

static FOLD: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/ucd-15.0.0-full-casefold.json"))
        .expect("pinned Unicode 15.0.0 case fold data")
});

const USAGE: &str = "\
usage: sub-nano-rust knowledge-query [-h] [--capability CAPABILITY_ID]
                                     [--query QUERY] [--limit LIMIT] [--json]
                                     package_dir\n";

const HELP: &str = "\
Read the six verified files of a local package without executing any package content.

positional arguments:
  package_dir

options:
  -h, --help
  --capability CAPABILITY_ID
  --query QUERY
  --limit LIMIT
  --json";

struct Args {
    path: PathBuf,
    values: Value,
    json: bool,
}

enum Parsed {
    Help,
    Query(Args),
}

fn supported_flag(key: &str) -> Option<&'static str> {
    let flags=["--help","--capability","--query","--limit","--json"];
    if key=="-h" {return Some("--help");}
    if !key.starts_with("--") || key.len()==2 {return None;}
    let mut matches=flags.into_iter().filter(|name|name.starts_with(key));
    let matched=matches.next();
    if matches.next().is_none() {matched} else {None}
}

fn numeric(s:&str)->bool {
    let s=s.strip_prefix('-').unwrap_or(s);
    !s.is_empty() && s.bytes().all(|b|b.is_ascii_digit() || b==b'.')
}

fn decimal(s: &str) -> Result<i64> {
    let text=s.trim();
    let digits=text.strip_prefix('+').or_else(||text.strip_prefix('-')).unwrap_or(text);
    ensure!(!digits.is_empty() && !digits.starts_with('_') && !digits.ends_with('_') && !digits.contains("__") &&
        digits.bytes().all(|b|b.is_ascii_digit()||b==b'_'),"argument --limit: invalid int value");
    let clean=text.replace('_',"");
    // An arbitrarily large int is accepted by argparse as an int but outside
    // the bounded query range. A sentinel preserves that structured refusal.
    Ok(clean.parse().unwrap_or(if clean.starts_with('-') {i64::MIN} else {i64::MAX}))
}

fn parse(args: &[OsString]) -> Result<Parsed> {
    let mut values=json!({});
    let mut path=None;
    let mut raw=false;
    let mut literal=false;
    let mut index=0;
    while index<args.len() {
        let argument=&args[index];
        index+=1;
        if !literal {
            if argument==OsStr::new("--") {
                literal=true;
                continue;
            }
            if let Some(option)=argument.to_str().filter(|s|s.starts_with('-')&&*s!="-"&&!numeric(s)) {
                let (key,inline)=option.split_once('=').map_or((option,None),|(key,value)|(key,Some(value)));
                let flag=supported_flag(key).context("unrecognized argument")?;
                match flag {
                    "--help" if inline.is_none()=>return Ok(Parsed::Help),
                    "--json" if inline.is_none()=>{raw=true;continue;},
                    "--help"|"--json"=>bail!("unexpected value for a switch"),
                    _=>{}
                }
                let value=match inline {
                    Some(s)=>s,
                    None=>{
                        let next=args.get(index).and_then(|value|value.to_str())
                            .filter(|s|!s.starts_with('-')||*s=="-"||numeric(s))
                            .with_context(||format!("argument {flag}: expected one argument"))?;
                        index+=1;
                        next
                    }
                };
                match flag {
                    "--capability"=>values["capability_id"]=json!(value),
                    "--query"=>values["query"]=json!(value),
                    "--limit"=>values["limit"]=json!(decimal(value)?),
                    _=>bail!("unrecognized argument"),
                }
                continue;
            }
        }
        ensure!(path.is_none(),"expected exactly one package_dir");
        path=Some(PathBuf::from(argument.as_os_str()));
    }
    let path=path.context("the following arguments are required: package_dir")?;
    Ok(Parsed::Query(Args{path,values,json:raw}))
}

fn actual(args:&Args)->Result<Value> {
    // Reject namespace/device/share paths and traversal before resolving a
    // relative name. Absolute processing below is strictly lexical.
    for piece in args.path.components() {
        match piece {
            Component::ParentDir=>bail!("Knowledge directory must be an ordinary directory"),
            Component::Prefix(p) if !matches!(p.kind(), std::path::Prefix::Disk(_)) || !args.path.is_absolute()=>
                bail!("Knowledge directory must be an ordinary directory on a local drive"),
            Component::RootDir if !args.path.is_absolute()=>
                bail!("Knowledge directory must be an ordinary directory on a local drive"),
            _=>{}
        }
    }
    let absolute=std::path::absolute(&args.path).context("Knowledge directory must be an ordinary directory")?;
    let files=crate::knowledge_handles::read(&absolute)?;
    let checked=crate::knowledge_directory::validated_files(&files)?;
    crate::knowledge_query::slice(&checked,&args.values,&FOLD)
}

fn output<W:Write,S:Write>(args:&[OsString],stdout:&mut W,stderr:&mut S)->Result<i32> {
    let options=match parse(args) {
        Ok(Parsed::Help)=>{write!(stdout,"{USAGE}\n{HELP}\n")?;return Ok(0);},
        Ok(Parsed::Query(options))=>options,
        Err(error)=>{
            write!(stderr,"{USAGE}sub-nano-rust knowledge-query: error: {error}\n")?;
            return Ok(2);
        }
    };
    match actual(&options) {
        Ok(value)=>{
            serde_json::to_writer_pretty(&mut *stdout,&value)?;
            writeln!(stdout)?;
            Ok(0)
        }
        Err(error)=>{
            // Use the public reason only, never an absolute path or raw
            // content line from the rejected package.
            let message=error.to_string();
            if options.json {
                serde_json::to_writer(&mut *stdout,&json!({"schema_version":1,"error":"ValueError","message":message}))?;
                writeln!(stdout)?;
            } else {
                writeln!(stderr,"sub-nano-rust: {message}")?;
            }
            Ok(2)
        }
    }
}

pub(crate) fn run(args:Vec<OsString>)->i32 {
    let result=output(&args,&mut std::io::stdout().lock(),&mut std::io::stderr().lock());
    match result {
        Ok(code)=>code,
        Err(_)=>2,
    }
}
