use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_STATIC_CUT_ORACLE") else {return Ok(None);};
    let result=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(result["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(result))
}

#[test]
fn static_cut_integrated_original_scope_receipts()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let rows=data["cases"].as_array().context("Missing actual static cut cases")?;
    ensure!(rows.len()==9,"Expected all eight previous inputs and one explicitly authored include case");
    let mut errors=Vec::new();
    for row in rows {
        match crate::selected_carry_budget_tests::projection(row,&data["rules"]).and_then(|out|{
            crate::selected_carry_budget_tests::matches_receipt(&out,row)?;
            Ok(out)
        }){
            Ok(out)=>println!("PASS exact fresh saved-plan chain including independent static cut: {}; C/C++ source rows={}",
                row["case"],out["scopes"]["includes"].as_object().map_or(0,|x|x.len())),
            Err(err)=>errors.push(format!("{}: {err:#}",row["case"])),
        }
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}

#[test]
fn static_cut_saved_self_edge_matches_original_refusal()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let item=data["saved_refusals"].as_array().context("Missing refusals")?.iter()
        .find(|row|row["case"]=="saved include cannot name its own source")
        .context("Missing actual upstream self-edge refusal")?;
    let index=item["base_case"].as_u64().context("Missing refusal input id")? as usize;
    let mut row=data["cases"][index].clone();
    row["saved_plan"]=item["saved_plan"].clone();
    let failure=crate::selected_carry_budget_tests::projection(&row,&data["rules"])
        .err().map(|error|error.to_string());
    ensure!(failure.as_deref()==item["upstream_error"].as_str(),
        "Expected exact source-inventory refusal from original, got {failure:?}");
    println!("PASS exact saved static-cut self-edge refusal");
    Ok(())
}

use std::collections::{BTreeMap,BTreeSet};
use serde_json::json;

const CUT_RULE:u64=2;
const CUT_MAX:u64=72_000;
const CPP_SUFFIXES:&[&str]=&[".c",".cc",".cpp",".cxx",".c++",".cu",".h",".hh",".hpp",".hxx",".h++",".inl",".ipp",".tcc",".cuh"];
// Derived from NVlabs Nanolize capabilities.py:_cut, understanding.py:include_target,
// and languages.json, pinned 749b983b05. The standard header list is upstream's.
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
const STANDARD_HEADERS:&str=r#"
assert.h complex.h ctype.h errno.h fenv.h float.h inttypes.h iso646.h limits.h locale.h math.h setjmp.h
signal.h stdalign.h stdarg.h stdatomic.h stdbit.h stdbool.h stdckdint.h stddef.h stdint.h stdio.h stdlib.h
stdnoreturn.h string.h tgmath.h threads.h time.h uchar.h wchar.h wctype.h
algorithm any array atomic barrier bit bitset charconv chrono codecvt compare complex concepts
condition_variable coroutine deque exception execution expected filesystem flat_map flat_set format
forward_list fstream functional future generator initializer_list iomanip ios iosfwd iostream istream
iterator latch limits list locale map mdspan memory memory_resource mutex new numbers numeric optional
ostream print queue random ranges ratio regex scoped_allocator semaphore set shared_mutex source_location
span spanstream sstream stack stacktrace stdexcept stdfloat stop_token streambuf string string_view
strstream syncstream system_error thread tuple type_traits typeindex typeinfo unordered_map unordered_set
utility valarray variant vector version
cassert cctype cerrno cfenv cfloat cinttypes climits clocale cmath csetjmp csignal cstdarg cstddef cstdint
cstdio cstdlib cstring ctime cuchar cwchar cwctype
ccomplex ciso646 cstdalign cstdbool ctgmath
"#;

fn whitespace(c:char)->bool{c.is_whitespace()||matches!(c,'\u{1c}'..='\u{1f}')}
fn directive(line:&str)->Option<(bool,String)>{
    let mut field=line.trim_start_matches(whitespace).strip_prefix('#')?;
    field=field.trim_start_matches(whitespace).strip_prefix("include")?.trim_start_matches(whitespace);
    let (quoted,closing,rest)=match field.as_bytes().first()? {
        b'"'=>(true,'"',&field[1..]),
        b'<'=>(false,'>',&field[1..]),
        _=>return None,
    };
    let (name,_)=rest.split_once(closing)?;
    if name.is_empty(){return None;}
    Some((quoted,name.trim_matches(whitespace).replace('\\',"/")))
}

// POSIX normalization for matching inventory names only. Never opens an include.
pub(crate) fn posix_norm(path:&str)->String{
    let absolute=path.starts_with('/');
    let prefix=if path.starts_with("//")&&!path.starts_with("///"){"//"}else if absolute{"/"}else{""};
    let mut components=Vec::new();
    for part in path.split('/') {
        match part {
            ""|"."=>{},
            ".." if components.last().is_some_and(|prev|*prev!="..")=>{components.pop();},
            ".." if absolute=>{},
            _=>components.push(part),
        }
    }
    if prefix.is_empty()&&components.is_empty(){".".to_string()}else{format!("{prefix}{}",components.join("/"))}
}

fn basename(path:&str)->&str{path.rsplit('/').next().unwrap_or(path)}

pub(crate) fn fresh_cut(repo:&crate::snapshot::Repo,source:&Value)->Result<Value>{
    let files=source.as_object().context("Missing native production inventory for static cut")?;
    let inventory=files.keys().map(String::as_str).collect::<BTreeSet<_>>();
    let mut by_basename:BTreeMap<&str,Vec<&str>>=BTreeMap::new();
    for path in &inventory {by_basename.entry(basename(path)).or_default().push(path);}
    let standard=STANDARD_HEADERS.split_whitespace().collect::<BTreeSet<_>>();
    let mut include_map=BTreeMap::new();
    for file in repo.rows.iter().filter(|file|inventory.contains(file.path.as_str())){
        let lower=basename(&file.path).to_ascii_lowercase();
        if !CPP_SUFFIXES.iter().any(|suffix|lower.ends_with(suffix)){continue;}
        let text=file.text.as_deref().context("This bounded static cut requires decodable captured C/C++ text")?;
        let dir=file.path.rsplit_once('/').map_or("",|(dir,_)|dir);
        let mut found=BTreeSet::new();
        for line in text.split(['\r','\n','\u{000b}','\u{000c}','\u{001c}','\u{001d}','\u{001e}','\u{0085}','\u{2028}','\u{2029}']){
            let Some((quoted,name))=directive(line) else {continue;};
            let basename_from_line=basename(&name);
            let adjacency=if quoted{
                let joined=if name.starts_with('/')||dir.is_empty(){name.clone()}else{format!("{dir}/{name}")};
                let beside=posix_norm(&joined);
                (basename(&beside)==basename_from_line).then(||inventory.get(beside.as_str()).copied()).flatten()
            }else{None};
            let target=adjacency.or_else(||{
                if standard.contains(name.as_str()){return None;}
                let canonical=posix_norm(&name);
                let mut trimmed=canonical.as_str();
                while let Some(tail)=trimmed.strip_prefix("../"){trimmed=tail;}
                let suffix=format!("/{trimmed}");
                let mut candidates=by_basename.get(basename_from_line)?.iter().copied()
                    .filter(|path|*path==trimmed||path.ends_with(&suffix));
                candidates.next().filter(|_|candidates.next().is_none())
            });
            if let Some(target)=target.filter(|target|*target!=file.path.as_str()){found.insert(target);}
        }
        if !found.is_empty(){include_map.insert(file.path.as_str(),found);}
    }
    let mut result=json!({"rule":CUT_RULE,"max_tokens":CUT_MAX});
    if !include_map.is_empty(){result["includes"]=json!(include_map);}
    Ok(result)
}

pub(crate) fn validate_saved(cut:&Value,source:&Value)->Result<()>{
    const RULE_SHAPE:&str="scopes names the rule a plan is cut by, the most tokens a scope holds (a whole number from 1) and what its C and C++ files include";
    let obj=cut.as_object().context(RULE_SHAPE)?;
    ensure!(obj.keys().all(|key|matches!(key.as_str(),"rule"|"max_tokens"|"includes"))
        &&cut["max_tokens"].as_u64().is_some_and(|n|n>=1),"{RULE_SHAPE}");
    ensure!(cut["rule"].as_u64()==Some(CUT_RULE),"Unsupported frozen static cut rule on test-only route");
    if let Some(includes)=obj.get("includes"){validate_edges(includes,source)?;}
    Ok(())
}

pub(crate) fn validate_edges(edges:&Value,source:&Value)->Result<()>{
    const EDGE_SHAPE:&str="file_imports names, for files of the inventory, the other files of the inventory they import";
    let names=source.as_object().context("Missing own native production inventory")?;
    let mapping=edges.as_object().context(EDGE_SHAPE)?;
        for (name,targets) in mapping {
            ensure!(names.contains_key(name),"{EDGE_SHAPE}");
            let targets=targets.as_array().filter(|rows|!rows.is_empty()).context(EDGE_SHAPE)?;
            let mut prior=None;
            for target in targets {
                let target=target.as_str().context(EDGE_SHAPE)?;
                ensure!(target!=name.as_str()&&names.contains_key(target)&&prior.is_none_or(|before|before<target),"{EDGE_SHAPE}");
                prior=Some(target);
            }
        }
    Ok(())
}
