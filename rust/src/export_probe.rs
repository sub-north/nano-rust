//! Test executable only. Never loaded by the application, even with its CLI feature.
use anyhow::{Context,Result,ensure};
use serde_json::{Value,json};
use std::{ffi::{OsStr,OsString},fs,io::{self,ErrorKind,Write},os::windows::fs::MetadataExt,path::{Path,PathBuf}};
use crate::knowledge_handles::hardened_export_tests::{ScratchPublisher,hold_probe_source,read_probe_input};
use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;

const PIN:&str="749b983b059d8ccc957b9e717709bb68a011b1b7";
const MAX:usize=32*1024*1024;
const EXISTING:&str="Knowledge output already exists; choose a new path";
const REGULAR:&str="Understanding input must be a regular, non-symlink JSON file";

struct Args { plan:PathBuf,output:PathBuf,machine:bool }

fn options(raw:Vec<OsString>)->Result<Args>{
    let mut input=raw.into_iter();
    ensure!(input.next().as_deref()==Some(OsStr::new("knowledge-export")),"Expected the test-only knowledge-export command");
    let mut plan=None;
    let mut output=None;
    let mut machine=false;
    while let Some(flag)=input.next(){
        match flag.to_str(){
            Some("--json") if !machine=>machine=true,
            Some("--plan") if plan.is_none()=>{
                let next=input.next().context("--plan requires a path")?;
                ensure!(!next.to_string_lossy().starts_with("--"),"--plan requires a path");
                plan=Some(PathBuf::from(next));
            },
            Some("--output") if output.is_none()=>{
                let next=input.next().context("--output requires a path")?;
                ensure!(!next.to_string_lossy().starts_with("--"),"--output requires a path");
                output=Some(PathBuf::from(next));
            },
            _=>anyhow::bail!("Unrecognized or repeated option in the test-only command"),
        }
    }
    Ok(Args{plan:plan.context("--plan is required")?,
        output:output.context("--output is required")?,machine})
}
fn path_env(name:&str)->Result<PathBuf>{
    let path=std::env::var_os(name).map(PathBuf::from).context("No allocated runner fixture")?;
    ensure!(path.is_absolute(),"No allocated runner fixture");
    Ok(path)
}
fn exact(a:&Path,b:&Path)->bool{a.as_os_str()==b.as_os_str()}
fn allocated(args:&Args)->Result<(PathBuf,PathBuf,usize)>{
    let runner=path_env("RUNNER_TEMP")?;
    let area=path_env("SUB_NANO_EXPORT_PROBE_AREA")?;
    let good=area.file_name().and_then(OsStr::to_str).and_then(|s|s.strip_prefix("nano-export-probe-"))
        .is_some_and(|s|(6..=40).contains(&s.len())&&s.bytes().all(|b|b.is_ascii_alphanumeric()||b==b'_'));
    ensure!(good&&area.parent().is_some_and(|value|exact(value,&runner)),
        "The test subprocess requires its allocated runner directory");
    let index=(0..4).find(|i|exact(&args.plan,&area.join(format!("plan-{i}.json"))))
        .context("Plan is outside the allocated runner fixture")?;
    let allowed=area.join("out").join(format!("package-{index}"));
    ensure!(exact(&args.output,&allowed),"Destination is outside the allocated runner fixture");
    Ok((runner,area,index))
}

fn public_source(runner:&Path,index:usize,row:&Value)->Result<PathBuf>{
    let source=PathBuf::from(row["root"].as_str().context("Missing pinned public test source")?);
    let reference=runner.join("nano-export-probe-inputs");
    let permitted=match index{
        0=>exact(&source,&path_env("SUB_NANO_EXPORT_PROBE_PUBLIC_REPO")?.join("upstream").join("examples").join("capability_project")),
        1=>exact(&source,&path_env("SUB_NANO_EXPORT_PROBE_PUBLIC_REPO")?.join("upstream").join("examples").join("structure_index").join("project")),
        2|3=>source.file_name()==Some(OsStr::new("word fixture"))&&source.parent().is_some_and(|parent|{
            parent.parent().is_some_and(|up|exact(up,&reference))&&
            parent.file_name().and_then(OsStr::to_str).and_then(|n|n.strip_prefix("subnano-selected-budget-"))
                .is_some_and(|n|(6..=40).contains(&n.len())&&n.bytes().all(|b|b.is_ascii_alphanumeric()||b==b'_'))
        }),
        _=>false,
    };
    ensure!(permitted,"Only the pinned public source fixture can be opened");
    Ok(source)
}
fn parse_file(area:&Path,name:&str)->Result<Value>{
    let raw=read_probe_input(area,name).map_err(|error|{
        if error.to_string()=="Understanding JSON input exceeds the 32 MiB limit"{error}
        else{anyhow::anyhow!(REGULAR)}
    })?;
    crate::strict_records::parse(&raw,MAX).map_err(|_|anyhow::anyhow!("Unsupported or malformed fixture JSON"))
}

fn action(args:&Args)->Result<String>{
    let (runner,area,index)=allocated(args)?;
    let submitted=parse_file(&area,&format!("plan-{index}.json"))?;
    ensure!(submitted.is_object(),"Knowledge export requires a frozen capability plan object");
    let writer=ScratchPublisher::open_probe_owned(&area.join("out"))
        .map_err(|_|anyhow::anyhow!("The allocated runner output parent must be ordinary local NTFS"))?;
    let leaf=format!("package-{index}");
    let target=writer.child(&leaf)?;
    match fs::symlink_metadata(&target){
        Ok(m) if m.file_attributes()&FILE_ATTRIBUTE_REPARSE_POINT!=0=>
            anyhow::bail!("Knowledge output must not traverse symlinks"),
        Ok(_)=>anyhow::bail!(EXISTING),
        Err(e) if e.kind()==ErrorKind::NotFound=>{},
        Err(_)=>anyhow::bail!("Could not inspect the allocated runner destination"),
    }
    let reference=parse_file(&area,"oracle.json")?;
    ensure!(reference["pin"]==PIN,"Unexpected pinned original");
    let rows=reference["compile_cases"].as_array().filter(|rows|rows.len()==4).context("Invalid pinned fixture inventory")?;
    let row=&rows[index];
    ensure!(submitted==row["compiled_plan"],"Plan does not match the verified frozen fixture");
    let source=public_source(&runner,index,row)?;
    let _held_source=hold_probe_source(&source).map_err(|_|anyhow::anyhow!("The pinned public source fixture must be ordinary local NTFS"))?;
    let (frozen,package)=super::compile_knowledge_tests::compile_with_trace(row,&reference["rules"],false)
        .map_err(|_|anyhow::anyhow!("Fresh source no longer supports the verified frozen fixture"))?;
    super::compile_knowledge_tests::exact_frozen_plan(&frozen,row)
        .map_err(|_|anyhow::anyhow!("Fresh source does not match the verified frozen fixture"))?;
    let checked=super::validated(&super::bytes(&package)?)?;
    let files=crate::knowledge_directory::artifact_bytes(&checked)?;
    let mut digests=serde_json::Map::new();
    for name in ["overview.md","capabilities.json","contracts.jsonl","relations.jsonl","evidence.jsonl","index.json"] {
        let body=files.get(name).context("Missing checked file")?;
        digests.insert(name.into(),json!(crate::snapshot::sha(body)));
    }
    let receipt=json!({
        "schema_version":1,"operation":"agent_knowledge_export",
        "output_dir":target.to_str().context("Invalid destination spelling")?,
        "index_path":target.join("index.json").to_str().context("Invalid index spelling")?,
        "package_sha256":package["package_sha256"],"index_sha256":digests["index.json"],
        "files":digests,"package":package
    });
    let rendered=serde_json::to_string_pretty(&receipt)?;
    writer.write(&leaf,&checked,|_|Ok(())).map_err(|error|{
        let label=error.to_string();
        if label.starts_with("Publication committed"){
            anyhow::anyhow!("Publication committed; test receipt identity could not be confirmed")
        }else if label.contains("already exists"){
            anyhow::anyhow!(EXISTING)
        }else{
            anyhow::anyhow!("Atomic publication refused within the allocated runner fixture")
        }
    })?;
    Ok(rendered)
}

fn stream(output:&str)->i32{
    // Python's original Windows TextIOWrapper uses native line endings.
    let windows=output.replace('\n',"\r\n");
    if io::stdout().lock().write_all(windows.as_bytes()).is_ok(){0}else{2}
}
fn error(message:&str,machine:bool)->i32{
    if machine {
        let json_message=serde_json::to_string(message).expect("String JSON");
        let _=stream(&format!("{{\"schema_version\": 1, \"error\": \"ValueError\", \"message\": {json_message}}}\n"));
    }else{
        let _=io::stderr().lock().write_all(format!("nanolize: {message}\r\n").as_bytes());
    }
    2
}

pub(crate) fn run(raw:Vec<OsString>)->i32{
    // Cargo's default test run never passes a command and never writes files.
    if raw.is_empty(){return 0;}
    let args=match options(raw){
        Ok(args)=>args,
        Err(e)=>{
            eprintln!("usage: knowledge_export_probe knowledge-export --plan PATH --output NEW_DIRECTORY [--json]");
            eprintln!("knowledge_export_probe: error: {e}");
            return 2;
        },
    };
    match action(&args){
        Ok(output)=>stream(&(output+"\n")),
        Err(e)=>error(&e.to_string(),args.machine),
    }
}
