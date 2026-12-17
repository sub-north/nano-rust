
use anyhow::{Context,Result,ensure};
use serde_json::{Value,json};
use std::collections::BTreeSet;

// Narrow port of NVlabs Nanolize repository.py:blocking and capabilities.py:
// frozen_findings/selection_use/held_findings, pinned at 749b983b05.
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
pub(crate) struct FreshFindings{
    found:Vec<Value>,
    snapshot_warnings:Vec<String>,
}
impl FreshFindings {
    // No caller-supplied warning exemptions. A SyntaxError must come from the
    // existing real static parser, exactly describe a captured production
    // Python entry, and account for every warning in the native snapshot.
    pub(crate) fn inspect(repo:&crate::snapshot::Repo, source:&Value)->Result<Self>{
        let mut found=Vec::new();
        let mut snapshot_warnings=Vec::new();
        for file in &repo.rows{
            if !matches!(file.ext.as_str(),".py"|".pyi")||file.facts.is_some()
                ||source.get(&file.path).is_none()||file.test{continue;}
            let text=file.text.as_deref().context("Historical finding is outside the bounded decodable Python subset")?;
            ensure!(crate::syntax::parse(&text.replace("\r\n","\n"),&file.path).err().as_deref()==Some("SyntaxError"),
                "Historical source finding did not independently reproduce a Python SyntaxError");
            let message=format!("Python analysis unavailable for {}: SyntaxError",file.path);
            snapshot_warnings.push(message.clone());
            found.push(json!({"code":"unparsable","path":file.path,"kind":"source","blocking":true,
                "message":message,"sha256":file.sha}));
        }
        ensure!(snapshot_warnings==repo.warnings,
            "Native snapshot has findings outside the frozen production Python SyntaxError subset");
        Ok(Self{found,snapshot_warnings})
    }
    pub(crate) fn warnings_belong_to(&self, repo:&crate::snapshot::Repo)->bool{
        self.snapshot_warnings==repo.warnings
    }
    pub(crate) fn bind_snapshot(&self,measured:&Value,saved:&Value)->Result<()>{
        ensure!(measured["complete"]==true,"Historical source findings need complete independent token reads");
        for finding in &self.found{
            let path=finding["path"].as_str().context("Invalid fresh finding path")?;
            let row=&measured["inventory"][path];
            ensure!(row["category"]=="source"&&row["sha256"]==finding["sha256"],
                "Parsed source finding does not match independent measured bytes");
        }
        if let Some(saved_findings)=saved.get("findings"){
            ensure!(!self.found.is_empty()&&*saved_findings==json!(self.found),
                "Saved frozen findings differ from independently read source");
        }else{
            ensure!(self.found.is_empty(),"Saved frozen findings differ from independently read source");
        }
        Ok(())
    }
    pub(crate) fn apply(&self,plan:&mut Value, measured:&Value)->Result<()>{
        let set=|input:&Value|->Result<BTreeSet<String>>{
            input.as_array().context("Missing fresh selection list")?.iter()
                .map(|item|item.as_str().map(str::to_owned).context("Invalid fresh selection name")).collect()
        };
        let retained=set(&plan["selection"]["retained_files"])?;
        let carried=set(&plan["carried_paths_measured"])?;
        // Syntax blockers in a source inventory only: the original consults
        // the actual retained files and carried ownership before non-source
        // test/dependency and check-name fallbacks; those are not ported here.
        let held=self.found.iter().filter(|finding|{
            let name=finding["path"].as_str().unwrap();
            retained.contains(name)||carried.contains(name)
        }).cloned().collect::<Vec<_>>();
        let mut warnings=self.snapshot_warnings.clone();
        for value in measured["warnings"].as_array().context("Missing independent token warnings")?{
            let message=value.as_str().context("Invalid token warning")?.to_owned();
            if !warnings.contains(&message){warnings.push(message);}
        }
        if !self.found.is_empty(){plan["findings"]=json!(self.found);}
        plan["replay_held_findings"]=json!(held);
        plan["warnings"]=json!(warnings);
        plan["complete"]=json!(measured["complete"]==true&&held.is_empty());
        Ok(())
    }
}
