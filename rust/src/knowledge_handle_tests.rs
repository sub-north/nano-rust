// Windows-native intake tests for NVIDIA's pinned non-linked directory contract.
// The source package fixture is the public bundled example and contains no user records.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use std::{collections::BTreeMap, fs, os::windows::fs::{symlink_dir,symlink_file}, path::{Path,PathBuf}};

const RAW: &str = include_str!("../../verification/fixtures/nvidia-public-knowledge-directory.json");
const NAMES: [&str;6] = ["index.json","overview.md","capabilities.json","contracts.jsonl","relations.jsonl","evidence.jsonl"];

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let root=std::env::temp_dir().join(format!("subnano-public-package-test-{:032x}",rand::random::<u128>()));
        fs::create_dir(&root).expect("exclusive fixture root");
        fs::create_dir(root.join("package")).expect("fixture package");
        let body:BTreeMap<String,String>=serde_json::from_str(RAW).unwrap();
        for (name,bytes) in body {
            assert!(NAMES.contains(&name.as_str()));
            fs::write(root.join("package").join(name),bytes).unwrap();
        }
        Self(root)
    }

    fn package(&self)->PathBuf { self.0.join("package") }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for name in NAMES {
            let _=fs::remove_file(self.package().join(name));
        }
        let _=fs::remove_file(self.0.join("outside.jsonl"));
        let _=fs::remove_dir(self.0.join("shortcut"));
        let _=fs::remove_dir(self.package());
        let _=fs::remove_dir(&self.0);
    }
}

// Red baseline: the byte verifier can pass forged transport intake when reads
// follow paths and lose handle metadata. This code is test-only, never an API.
fn intake(root:&Path)->Result<()> {
    let mut bytes=BTreeMap::new();
    for entry in fs::read_dir(root)? {
        let entry=entry?;
        bytes.insert(entry.file_name().to_string_lossy().into_owned(),fs::read(entry.path())?);
    }
    crate::knowledge_directory::verify_files(&bytes)
}

#[test]
fn ordinary_fixed_file_package_passes_through_real_windows_handles() {
    let f=Fixture::new();
    intake(&f.package()).unwrap();
}

#[test]
fn rejects_existing_external_hardlink_even_when_bytes_match() {
    let f=Fixture::new();
    fs::hard_link(f.package().join("contracts.jsonl"),f.0.join("outside.jsonl")).unwrap();
    let error=intake(&f.package()).expect_err("Hardlinked member accepted");
    assert!(error.to_string().contains("ordinary non-linked file"),"{error:#}");
}

#[test]
fn rejects_symlink_file_even_when_the_target_bytes_match() {
    let f=Fixture::new();
    let member=f.package().join("contracts.jsonl");
    let outside=f.0.join("outside.jsonl");
    fs::rename(&member,&outside).unwrap();
    symlink_file(&outside,&member).expect("Windows CI must permit this public fixture symlink");
    let error=intake(&f.package()).expect_err("Symlink member accepted");
    assert!(error.to_string().contains("ordinary non-linked file"),"{error:#}");
}

#[test]
fn rejects_symlink_directory_even_when_the_package_is_valid() {
    let f=Fixture::new();
    let path=f.0.join("shortcut");
    symlink_dir(f.package(),&path).expect("Windows CI must permit this public fixture symlink");
    let error=intake(&path).expect_err("Symlink directory accepted");
    assert!(error.to_string().contains("ordinary directory"),"{error:#}");
}
