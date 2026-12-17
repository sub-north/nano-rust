// Port of NVIDIA Nanolize knowledge.py's bounded text/host-location checks.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// The original regex strings are generated verbatim from the pinned Python
// source. Backtracking errors are refusals, not an unchecked fallback.

use anyhow::{Context, Result, ensure};
use fancy_regex::{Regex, RegexBuilder};
use serde_json::Value;
use std::{collections::BTreeSet, ffi::OsString, path::{Path, PathBuf}, sync::LazyLock};

static RULES: LazyLock<Value> = LazyLock::new(|| serde_json::from_str(
    include_str!("../../verification/fixtures/nvidia-knowledge-privacy-rules.json")
).expect("pinned NVIDIA knowledge privacy rules"));

fn rule(key: &str) -> &str {
    RULES[key].as_str().expect("pinned NVIDIA regex field")
}

fn pattern(value: &str) -> Result<Regex> {
    Ok(RegexBuilder::new(value).backtrack_limit(1_000_000).build()?)
}

const MAX_LOCATION_INPUT: usize = 8_000;

fn without_verbatim(path: &Path) -> Option<String> {
    let name = path.to_str()?;
    Some(if let Some(unc) = name.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else {
        name.strip_prefix(r"\\?\").unwrap_or(name).to_owned()
    })
}

fn resolved_existing_prefix(path: &Path) -> Option<PathBuf> {
    let absolute = std::path::absolute(path).ok()?;
    let mut parent = absolute.as_path();
    let mut suffix = Vec::<OsString>::new();
    loop {
        if let Ok(mut resolved) = parent.canonicalize() {
            while let Some(part) = suffix.pop() {
                resolved.push(part);
            }
            return Some(resolved);
        }
        suffix.push(parent.file_name()?.to_owned());
        parent = parent.parent()?;
    }
}

fn absolute_spelling(path: &str) -> bool {
    let bytes=path.as_bytes();
    Path::new(path).is_absolute() || path.starts_with('/') ||
        (bytes.get(1)==Some(&b':') && bytes.first().is_some_and(|b|b.is_ascii_alphabetic())
            && matches!(bytes.get(2),Some(b'/'|b'\\')))
}

fn spellings(path: &str) -> Vec<String> {
    if !absolute_spelling(path) {
        return Vec::new();
    }
    let mut found = BTreeSet::new();
    let original=path.trim_end_matches(['/', '\\']);
    if !original.is_empty() { found.insert(original.to_owned()); }
    if let Some(resolved) = resolved_existing_prefix(Path::new(path)).and_then(|p|without_verbatim(&p)) {
        let clean=resolved.trim_end_matches(['/', '\\']);
        if !clean.is_empty() { found.insert(clean.to_owned()); }
    }
    found.into_iter().collect()
}

fn path_depth(path: &str) -> usize {
    if path.starts_with('/') {
        return 1 + path.split('/').filter(|part| !part.is_empty()).count();
    }
    Path::new(path).components().count()
}

fn remember(root: &str, widen: bool, names: &mut Vec<String>, exact: &mut Vec<String>) {
    for name in spellings(root) {
        let depth=path_depth(&name);
        if depth>2 { exact.push(name.clone()); }
        if name.starts_with('/') && depth>1 && (widen || depth==2) {
            let top = name.split('/').find(|part| !part.is_empty()).unwrap();
            let portable = RULES["portable_directories"].as_array().unwrap().iter().any(|value|value==top);
            if !portable { names.push(regex::escape(top)); }
        }
    }
}

fn unquote_url(text: &str) -> String {
    let mut result = Vec::with_capacity(text.len());
    let bytes = text.as_bytes();
    let digit = |b| match b {
        b'0'..=b'9' => Some(b-b'0'), b'a'..=b'f' => Some(b-b'a'+10),
        b'A'..=b'F' => Some(b-b'A'+10), _ => None,
    };
    let mut i=0;
    while i<bytes.len() {
        if bytes[i]==b'%' && i+2<bytes.len() {
            if let (Some(hi),Some(lo))=(digit(bytes[i+1]),digit(bytes[i+2])) {
                result.push(hi*16+lo);
                i+=3;
                continue;
            }
        }
        result.push(bytes[i]);
        i+=1;
    }
    String::from_utf8_lossy(&result).into_owned()
}

pub(crate) fn local_location(
    input: &str, roots: &[&str], written_in: &[&str], temporary: bool,
) -> Result<Option<String>> {
    ensure!(input.chars().count()<=MAX_LOCATION_INPUT && roots.len()<=32 &&
        written_in.len()<=32 && roots.iter().chain(written_in.iter()).all(|r|r.len()<=4096),
        "Knowledge location inspection exceeds its input bound");
    let mut names=RULES["directory_patterns"].as_array().unwrap().iter()
        .map(|v|v.as_str().unwrap().to_owned()).collect::<Vec<_>>();
    if temporary { names.extend(["tmp".to_owned(),"var/tmp".to_owned()]); }
    let mut exact=Vec::new();
    for root in roots { remember(root,true,&mut names,&mut exact); }
    for root in written_in { remember(root,false,&mut names,&mut exact); }
    // Current-process aliases are looked up without reading the content of those directories.
    let home=std::env::var("USERPROFILE").or_else(|_|std::env::var("HOME")).ok();
    let cwd=std::env::current_dir().ok();
    for path in [home.as_deref(),cwd.as_ref().and_then(|p|p.to_str())].into_iter().flatten() {
        exact.extend(spellings(path).into_iter().filter(|p|path_depth(p)>2));
    }

    let input=regex::Regex::new(r"(?i)\bfile://[\w.-]+/")?.replace_all(input,"file:///");
    let exact=if exact.is_empty() { None } else {
        let mut seen=BTreeSet::new();
        let alternatives=exact.into_iter().filter(|p|seen.insert(p.clone())).map(|p|
            format!("(?:{})(?![\\w-]){}",regex::escape(&p),rule("rest"))
        ).collect::<Vec<_>>().join("|");
        Some(pattern(&alternatives)?)
    };
    let mut found=Vec::<(usize,String)>::new();
    if let Some(exact)=&exact {
        if let Some(hit)=exact.find(&input)? { found.push((hit.start(),hit.as_str().to_owned())); }
    }
    let file_url=pattern(rule("file_url"))?;
    let mut masked=String::with_capacity(input.len());
    let mut begin=0;
    for matched in file_url.find_iter(&input) {
        let url=matched?;
        masked.push_str(&input[begin..url.start()]);
        masked.push_str("file:");
        masked.extend(std::iter::repeat_n(' ',url.as_str().len().saturating_sub(5)));
        begin=url.end();
    }
    masked.push_str(&input[begin..]);
    let mut distinct=BTreeSet::new();
    names.retain(|name|distinct.insert(name.clone()));
    let locations=rule("locations_template").replace("__HOST_DIRECTORY_PATTERNS__",&names.join("|"));
    if let Some(hit)=pattern(&locations)?.find(&masked)? {
        found.push((hit.start(),hit.as_str().to_owned()));
    }
    if let Some(exact)=&exact {
        for matched in file_url.find_iter(&input) {
            let url=matched?;
            if let Some(hit)=exact.find(&unquote_url(url.as_str()))? {
                found.push((url.start(),hit.as_str().to_owned()));
            }
        }
    }
    Ok(found.into_iter().min_by_key(|(start,_)|*start).map(|(_,word)|word))
}

pub(crate) fn check_text(text: &str, label: &str) -> Result<()> {
    ensure!(local_location(text,&[],&[],false)?.is_none(), "{label} contains an absolute location");
    let implementation=regex::Regex::new(rule("implementation"))?;
    let opaque=regex::Regex::new(r"\b[A-Za-z0-9+/]{200,}={0,2}\b")?;
    let function=regex::Regex::new(r"\b(?:def\s+\w+\([^\n]*\)\s*:|function\s*\([^\n]*\)\s*\{)")?;
    ensure!(!implementation.is_match(text) && !opaque.is_match(text) && !function.is_match(text)
        && !text.contains("Traceback (most recent call last)"), "{label} contains implementation-like content");
    Ok(())
}

// The pinned Python Unicode classes matter at word boundaries: a combining
// mark after an ASCII word is not necessarily a Python word character.
static EVIDENCE_DESCRIPTION: LazyLock<std::result::Result<Regex, fancy_regex::Error>> =
    LazyLock::new(|| {
        let data: Value = serde_json::from_str(include_str!(
            "../../verification/fixtures/nvidia-knowledge-evidence-privacy-rules.json"
        )).expect("pinned NVIDIA evidence rules");
        RegexBuilder::new(data["evidence_description"].as_str().expect("pinned evidence description rule"))
            .backtrack_limit(1_000_000)
            .build()
    });

pub(crate) fn check_evidence_description(text: &str) -> Result<()> {
    let pattern = EVIDENCE_DESCRIPTION.as_ref()
        .map_err(|err| anyhow::anyhow!("Invalid pinned evidence description rule: {err}"))?;
    ensure!(!pattern.is_match(text)?, "Evidence descriptions cannot contain source paths or raw symbol identifiers");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_detection_matches_pinned_python_oracle() -> Result<()> {
        let cases: Value=serde_json::from_str(include_str!(
            "../../verification/fixtures/nvidia-knowledge-privacy-reference.json"
        ))?;
        for row in cases["locations"].as_array().context("oracle location rows")? {
            let inputs=row["roots"].as_array().unwrap().iter().map(|v|v.as_str().unwrap()).collect::<Vec<_>>();
            let native=local_location(row["text"].as_str().unwrap(),&inputs,&[],
                row["temporary"].as_bool().unwrap());
            let native=native.with_context(||format!("Native matcher failed for {}",row["name"]))?;
            assert_eq!(native.as_deref(),row["match"].as_str(),"{}",row["name"]);
        }
        Ok(())
    }
}
