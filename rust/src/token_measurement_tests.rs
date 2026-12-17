// Test-only port of the frozen measurement in NVIDIA Nanolize's code_size.py.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
use anyhow::{Context,Result,ensure};
use serde_json::{Value,json};
use std::{collections::{BTreeSet,BTreeMap},fs,io::Read,path::Path,sync::LazyLock};
use crate::frozen_inventory_tests::{basename,gate_patterns,listed,ownership_context};

const MAX_COMPARE_BYTES: u64=128*1024*1024;

fn acted(path:&str,rules:&Value)->bool{
    let lower=path.to_lowercase();
    let words=lower.split('/').collect::<Vec<_>>();
    let last=words.len()-1;
    listed(&rules["agent_files"],words[last])||
    words[..last].iter().any(|piece|listed(&rules["agents"],piece))||
    listed(&rules[if last==0 {"top_files"} else {"top_dirs"}],words[0])
}

static COOKIE:LazyLock<regex::Regex>=LazyLock::new(||
    regex::Regex::new(r"(?m)^[ \t\x0c]*#.*?coding[:=][ \t]*([-A-Za-z0-9_.]+)").expect("fixed cookie expression"));

fn raw_utf8(data:&[u8],python:bool)->Result<std::result::Result<&str,&'static str>>{
    let mut bytes=data;
    if python {
        let mut prefix=data.splitn(3,|b|*b==b'\n').take(2).collect::<Vec<_>>();
        if prefix.len()>1{
            let first=prefix[0].strip_prefix(b"\xef\xbb\xbf").unwrap_or(prefix[0]);
            if first.iter().find(|b|!matches!(**b,b' '|b'\t'|b'\x0c'|b'\r')).is_some_and(|b|*b!=b'#'){
                prefix.truncate(1);
            }
        }
        let prefix=prefix.iter().map(|line|String::from_utf8_lossy(line)).collect::<Vec<_>>().join("\n");
        if let Some(f)=COOKIE.captures(prefix.trim_start_matches('\u{feff}')){
            let cookie=f[1].to_ascii_lowercase().replace('_',"-");
            ensure!(matches!(cookie.as_str(),"utf-8"|"utf8"),
                "This token measurement subset only supports UTF-8 Python encoding cookies");
        }
        bytes=data.strip_prefix(b"\xef\xbb\xbf").unwrap_or(data);
    }
    let text=match std::str::from_utf8(bytes){Ok(t)=>t,Err(_)=>return Ok(Err("UnicodeDecodeError")),};
    if text.contains('\0'){return Ok(Err("UnicodeError"));}
    Ok(Ok(text))
}

fn physical_lines(data:&[u8])->usize{
    let (mut lines,mut index)=(0,0);
    while index<data.len(){
        match data[index]{
            b'\r'=>{
                lines+=1;
                if data.get(index+1)==Some(&b'\n'){index+=1;}
            },
            b'\n'=>lines+=1,
            _=>{},
        }
        index+=1;
    }
    lines+usize::from(data.last().is_some_and(|b|!matches!(*b,b'\r'|b'\n')))
}

fn validate(receipt:&Value,rules:&Value)->Result<()> {
    let limits=receipt["inventory"].as_object();
    let excluded=receipt["excluded_files"].as_object();
    let warnings=receipt["warnings"].as_array();
    ensure!(receipt["schema_version"].as_u64()==Some(1)&&receipt["metric"]=="tokens"
        &&receipt["tokenizer"]==rules["tokenizer"]&&receipt["complete"].is_boolean()
        &&limits.is_some()&&excluded.is_some()&&warnings.is_some(),
        "Missing or changed frozen source/configuration token policy");
    let mut totals=[0u64;2];
    for (name,item) in limits.unwrap(){
        let kind=match item["category"].as_str(){
            Some("source")=>0,Some("configuration")=>1,
            _=>anyhow::bail!("Invalid token inventory path/category"),
        };
        ensure!(!name.starts_with('/')&&!name.contains(['\\',':'])&&!name.split('/').any(|c|matches!(c,"."|".."|"")),
            "Invalid token inventory path/category");
        ensure!(["tokens","lines","bytes"].into_iter().all(|k|item[k].as_u64().is_some()),"Invalid token inventory count");
        ensure!(lower_hash(&item["sha256"]),"Missing token inventory source digest");
        totals[kind]=totals[kind].checked_add(item["tokens"].as_u64().unwrap()).context("Token inventory total overflow")?;
    }
    ensure!(receipt["source_tokens"].as_u64()==Some(totals[0])&&receipt["configuration_tokens"].as_u64()==Some(totals[1])
        &&receipt["total_tokens"].as_u64()==totals[0].checked_add(totals[1]),
        "Token inventory totals do not match frozen file observations");
    ensure!(receipt["complete"]!=true||warnings.unwrap().is_empty(),"Incomplete token observations cannot claim completeness");
    for (name,item) in excluded.unwrap(){
        ensure!(!name.starts_with('/')&&!name.contains(['\\',':'])&&!name.split('/').any(|c|matches!(c,"."|".."|""))
            &&item["bytes"].as_u64().is_some()&&lower_hash(&item["sha256"])
            &&(item["category"].as_str().is_some_and(|cat|listed(&rules["free_categories"],cat))
              ||item["category"]=="unmeasured"&&receipt["complete"]==false),"Invalid excluded or unmeasured token file");
    }
    Ok(())
}

fn lower_hash(value:&Value)->bool{
    value.as_str().is_some_and(|digest|digest.len()==64&&digest.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b)))
}

pub(crate) fn measure(root:&Path,repo:&crate::snapshot::Repo,rules:&Value,carried:&BTreeSet<&str>,original:Option<&Value>)->Result<Value>{
    measure_reading_source(root,repo,rules,carried,original,None)
}

pub(crate) fn measure_with_frozen_source_findings(
    root:&Path,repo:&crate::snapshot::Repo,rules:&Value,carried:&BTreeSet<&str>,
    proof:&crate::frozen_findings_tests::FreshFindings,
)->Result<Value>{
    measure_reading_source(root,repo,rules,carried,None,Some(proof))
}

fn measure_reading_source(
    root:&Path,repo:&crate::snapshot::Repo,rules:&Value,carried:&BTreeSet<&str>,original:Option<&Value>,
    proof:Option<&crate::frozen_findings_tests::FreshFindings>,
)->Result<Value>{
    use std::os::windows::fs::{MetadataExt,OpenOptionsExt};
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;
    ensure!(root.canonicalize()?==Path::new(&repo.root).canonicalize()?,"Token snapshot belongs to another repository");
    ensure!(repo.warnings.is_empty()||proof.is_some_and(|finding|finding.warnings_belong_to(repo)),"Native snapshot has findings outside the frozen measurement subset");
    ensure!(crate::discovery::WORDS["tokenizer"]==rules["tokenizer"],"Missing or changed frozen source/configuration token policy");
    let vocab=Path::new(env!("CARGO_MANIFEST_DIR")).join("../verification/fixtures/tokenizer/cl100k_base.tiktoken");
    let pinned=fs::read(&vocab).context("Missing vendored reference rank file")?;
    ensure!(crate::snapshot::sha(&pinned)==rules["tokenizer"]["ranks_sha256"].as_str().unwrap(),
        "Vendored reference rank file digest changed");
    if let Some(previous)=original{validate(previous,rules)?;}
    let (modules,ecosystems)=ownership_context(repo,rules)?;
    let decoder=tiktoken_rs::cl100k_base()?;
    let mut inventory=BTreeMap::new();
    let mut excluded=BTreeMap::new();
    let mut warnings=Vec::new();
    let (mut source,mut config)=(0usize,0usize);
    let mut rows=repo.rows.iter().collect::<Vec<_>>();
    rows.sort_by(|a,b|a.path.cmp(&b.path));
    for row in rows {
        let name=basename(&row.path);
        let is_source=listed(&rules["source"],&row.ext)||modules.contains(row.path.as_str());
        let category=if let Some(original)=original {
            let entry=&original["excluded_files"][&row.path];
            if entry["sha256"].as_str()==Some(row.sha.as_str()) &&
                entry["category"].as_str().is_some_and(|category|listed(&rules["free_categories"],category)){
                entry["category"].as_str().unwrap()
            }else if is_source{"source"}else{"configuration"}
        }else if carried.contains(row.path.as_str()) {"carried"}
        else if row.test {"test"}
        else if listed(&rules["launchers"],name) {"launcher_configuration"}
        else {
            let mut known_verifier=false;
            for owner in &ecosystems {
                if *owner!="python"&&gate_patterns(name,&rules["ecosystems"][*owner]["verifier"])?{
                    known_verifier=true;break;
                }
            }
            if known_verifier {"verifier_configuration"}
            else if is_source{if acted(&row.path,rules){"tool_file"}else{"source"}}
            else {
                let lowered=name.to_lowercase();
                let bare=if row.ext==".txt" {lowered.strip_suffix(".txt").unwrap_or(&lowered)}else{&lowered};
                if listed(&rules["document_suffixes"],&row.ext)||
                    matches!(row.ext.as_str(),"(none)"|".txt")&&listed(&rules["document_names"],bare){"documentation"}
                else if listed(&rules["binary_assets"],&row.ext){"binary_asset"}
                else {"configuration"}
            }
        };
        let binary_candidate=category=="binary_asset"&&original.is_none();
        let metadata=|category:&str| json!({"category":category,"sha256":row.sha,"bytes":row.bytes});
        if !matches!(category,"source"|"configuration")&&!binary_candidate{
            excluded.insert(row.path.clone(),metadata(category));
            continue;
        }
        ensure!((row.bytes as u64)<=MAX_COMPARE_BYTES,"Measured input lies outside the bounded comparison slice");
        let target=root.join(&row.path);
        let mut raw=Vec::new();
        let mut problem=None;
        match fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(&target) {
            Ok(handle)=>{
                let info=handle.metadata()?;
                if !info.is_file()||info.file_attributes()&0x400!=0 {problem=Some("ValueError");}
                else if handle.take(row.bytes as u64+1).read_to_end(&mut raw).is_err(){problem=Some("OSError");}
            },
            Err(_)=>problem=Some("OSError"),
        }
        if problem.is_none()&&(raw.len()!=row.bytes||crate::snapshot::sha(&raw)!=row.sha){
            problem=Some("ValueError");
        }
        let python=matches!(row.ext.as_str(),".py"|".pyi");
        let decoded=match problem{Some(fault)=>Err(fault),None=>raw_utf8(&raw,python)?};
        match decoded {
            Ok(text)=>{
                let measured_category=if binary_candidate{"configuration"}else{category};
                let tokens=decoder.encode_ordinary(text).len();
                if measured_category=="source"{source+=tokens;}else{config+=tokens;}
                inventory.insert(row.path.clone(),json!({"category":measured_category,"tokens":tokens,
                    "lines":physical_lines(&raw),"sha256":row.sha,"bytes":raw.len()}));
            },
            Err("UnicodeError"|"UnicodeDecodeError") if binary_candidate=>{
                excluded.insert(row.path.clone(),metadata("binary_asset"));
            },
            Err(fault)=>{
                warnings.push(format!("Token measurement unavailable for {}: {fault}",row.path));
                excluded.insert(row.path.clone(),metadata("unmeasured"));
            },
        }
    }
    let response=json!({"schema_version":1,"metric":"tokens","tokenizer":crate::discovery::WORDS["tokenizer"],
        "inventory":inventory,"excluded_files":excluded,"source_tokens":source,"configuration_tokens":config,
        "total_tokens":source+config,"complete":warnings.is_empty(),"warnings":warnings,
        "incomplete_counts_are_observed_subtotals":true});
    validate(&response,rules)?;
    ensure!(response["inventory"].as_object().unwrap().len()+response["excluded_files"].as_object().unwrap().len()==repo.rows.len(),
        "Frozen measurement did not cover every observed path");
    Ok(response)
}

fn controlled_path(row:&Value)->Result<&Path>{
    Ok(Path::new(row["root"].as_str().context("Missing controlled runner path")?))
}

fn measure_initial(rules:&Value,row:&Value)->Result<Value>{
    let root=controlled_path(row)?;
    let repo=crate::snapshot::read(root,".")?;
    let carried=row["carried"].as_array().context("Missing fixture carry")?.iter().map(|item|
        item.as_str().context("Invalid fixture carry path")).collect::<Result<BTreeSet<_>>>()?;
    measure(root,&repo,rules,&carried,None)
}

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_TOKEN_MEASUREMENT_ORACLE") else {return Ok(None);};
    let data=crate::strict_records::parse(&fs::read(path)?,16*1024*1024)?;
    ensure!(data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected source pin");
    Ok(Some(data))
}

fn compare(left:&Value,right:&Value)->Result<()>{
    let fields=["schema_version","metric","tokenizer","source_tokens","configuration_tokens","total_tokens",
        "complete","warnings","incomplete_counts_are_observed_subtotals"];
    let mismatch=fields.into_iter().filter(|field|left[*field]!=right[*field]).collect::<Vec<_>>();
    let mut rows=Vec::new();
    for k in ["inventory","excluded_files"]{
        let a=left[k].as_object().context("Missing native measurement map")?;
        let b=right[k].as_object().context("Missing original measurement map")?;
        let names=a.keys().chain(b.keys()).collect::<std::collections::BTreeSet<_>>();
        for name in names{
            if a.get(name)!=b.get(name){rows.push(format!("{k}: {name}"));}
        }
    }
    ensure!(left==right,"Measurement differs: fields={mismatch:?}, rows={rows:?}");
    Ok(())
}

#[test]
fn token_measurement_actual_original_baselines_match()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let cases=data["cases"].as_array().context("Missing real original measurements")?;
    let mut failures=Vec::new();
    for row in cases{
        match measure_initial(&data["rules"],row).and_then(|a|compare(&a,&row["expected"])){
            Ok(())=>println!("PASS exact original receipt: {}",row["case"]),
            Err(err)=>failures.push(format!("{} {err}",row["case"])),
        }
    }
    ensure!(failures.is_empty(),"{}",failures.join("\n"));
    Ok(())
}


#[test]
fn token_measurement_original_exclusions_and_changed_fingerprint_are_not_zero()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let rules=&data["rules"];
    let base=data["cases"].as_array().unwrap().last().unwrap();
    let original=measure_initial(rules,base)?;
    compare(&original,&base["expected"])?;
    let candidate=&data["candidate"];
    let path=controlled_path(candidate)?;
    let repo=crate::snapshot::read(path,".")?;
    let fresh=measure(path,&repo,rules,&BTreeSet::new(),Some(&original))?;
    compare(&fresh,&candidate["expected"])?;
    println!("PASS native-to-native candidate preserves exact unchanged exclusions and measures changed files; three new binaries leave incomplete totals");

    for which in ["invalid_total","invalid_policy"]{
        let mut forged=original.clone();
        if which=="invalid_total"{forged["total_tokens"]=json!(original["total_tokens"].as_u64().unwrap()+1);}
        else{forged["tokenizer"]["encoding"]=json!("different");}
        let problem=measure(path,&repo,rules,&BTreeSet::new(),Some(&forged)).expect_err("Invalid old receipt was trusted");
        ensure!(candidate[which].as_str()==Some(problem.to_string().as_str()),"Invalid frozen receipt error differs");
    }
    println!("PASS malformed frozen totals and altered tokenizer pin refused exactly");

    let changed=&data["changed"];
    let at=controlled_path(changed)?;
    let repo=crate::snapshot::read(at,".")?;
    ensure!(changed["file"]=="edited.txt","Unexpected test edit path");
    let edit=at.join("edited.txt");
    let initial=fs::read(&edit)?;
    ensure!(initial==changed["before"].as_str().context("Missing original fixture bytes")?.as_bytes(),
        "The runner snapshot-change fixture isn't in its original state");
    fs::write(&edit,changed["after"].as_str().context("Missing replacement fixture bytes")?)?;
    let measured=measure(at,&repo,rules,&BTreeSet::new(),None);
    fs::write(&edit,&initial)?;
    compare(&measured?,&changed["expected"])?;
    println!("PASS same-size file mutation after snapshot produces the exact incomplete receipt; runner test edit restored");
    Ok(())
}
