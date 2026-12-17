"""Build a disposable Linux test harness from exact pinned Rust source blobs.

Only explicit read-adapter substitutions are made in the scratch copy.
The actual application, its build path, and all writers are untouched.
"""
import argparse
import hashlib
from pathlib import Path
import re
import shutil


def edit(root, name, replacements):
    path = root / name
    data = path.read_text(encoding="utf-8")
    for original, updated in replacements:
        if data.count(original) != 1:
            raise ValueError(f"Anchored platform edit no longer unique: {name}")
        data = data.replace(original, updated, 1)
    path.write_text(data, encoding="utf-8")
    print(f"PASS bounded scratch-only platform adapter: {name}")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--repo", required=True, type=Path)
    args.add_argument("--scratch", required=True, type=Path)
    a = args.parse_args()
    repo, root = a.repo.resolve(), a.scratch.resolve()
    if root.is_relative_to(repo) or root.exists():
        raise ValueError("Require a new isolated runner scratch outside the code checkout")
    root.mkdir()
    # Copy code and packaged data, not a compiled application, Git tree or
    # credentials. Existing official vendored assets are read-only inputs.
    src = root / "rust"
    shutil.copytree(repo / "rust", src, ignore=shutil.ignore_patterns("target"))
    (root / "upstream").symlink_to(repo / "upstream", target_is_directory=True)
    (root / "verification").symlink_to(repo / "verification", target_is_directory=True)

    cargo = src / "Cargo.lock"
    lock = cargo.read_text(encoding="utf-8")
    version = re.search(r'^\[\[package\]\]\nname = "libc"\nversion = "([^"]+)"$', lock, re.M)[1]
    edit(src, "Cargo.lock", [
        ('name = "sub-nano-rust"\nversion = "1.0.0"\ndependencies = [\n "anyhow",\n "axum",\n "encoding_rs",\n "fancy-regex",\n "ignore",',
         'name = "sub-nano-rust"\nversion = "1.0.0"\ndependencies = [\n "anyhow",\n "axum",\n "encoding_rs",\n "fancy-regex",\n "ignore",\n "libc",')
    ])
    edit(src, "Cargo.toml", [
        ('publish = false', 'publish = false\nautobins = false\nautoexamples = false'),
        ('[dependencies]\n', f'[dependencies]\nlibc = "={version}"\n'),
        ('[[test]]\nname = "knowledge_export_probe"\npath = "src/main.rs"\nharness = false\nrequired-features = ["oracle-export-probe"]',
         '[[test]]\nname = "linux_readonly_replay"\npath = "src/linux_readonly_replay.rs"')
    ])
    (src / "build.rs").write_text("fn main() {}\n", encoding="utf-8")
    edit(src, "src/snapshot.rs", [
        ('    os::windows::{fs::MetadataExt, process::CommandExt},\n', ''),
        ('    let out = Command::new("git")', '    let mut read_only_git = Command::new("git");\n    let out = read_only_git'),
        ('        .creation_flags(0x08000000)\n', ''),
        ('fs::symlink_metadata(&segment)?.file_attributes() & 0x400 == 0', '!fs::symlink_metadata(&segment)?.file_type().is_symlink()'),
        ('meta.file_attributes() & 0x400 != 0', 'meta.file_type().is_symlink()'),
    ])
    edit(src, "src/live_ownership_tests.rs", [
        ('    use std::os::windows::fs::MetadataExt;\n', ''),
        ('info.file_attributes()&0x400==0', '!info.file_type().is_symlink()'),
    ])
    live_path = '''        let clean=input.replace('\\\\',"/");
        if clean.as_bytes().get(1)==Some(&b':') && clean.as_bytes().get(2)==Some(&b'/') &&
            clean.as_bytes()[0].is_ascii_alphabetic() {
            Some(format!("{}{}",(clean.as_bytes()[0] as char).to_ascii_uppercase(),&clean[1..]))
        }else{None}'''
    posix_path = '''        if input.starts_with('/') && !input.contains(['\\\\','\\0']) &&
            !input.split('/').any(|part|matches!(part,"."|"..")) {
            Some(input.to_owned())
        } else {None}'''
    edit(src, "src/selected_carry_budget_tests.rs", [
        ('use std::{collections::{BTreeMap,BTreeSet},os::windows::fs::MetadataExt};',
         'use std::collections::{BTreeMap,BTreeSet};'),
        ('info.file_attributes()&0x400==0', '!info.file_type().is_symlink()'),
        (live_path, posix_path),
    ])
    edit(src, "src/token_measurement_tests.rs", [
        ('    use std::os::windows::fs::{MetadataExt,OpenOptionsExt};\n    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;\n',
         '    use std::os::unix::fs::OpenOptionsExt;\n'),
        ('.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(&target)', '.custom_flags(libc::O_NOFOLLOW|libc::O_NONBLOCK).open(&target)'),
        ('!info.is_file()||info.file_attributes()&0x400!=0', '!info.is_file()'),
    ])
    p = src / "src" / "knowledge_envelope.rs"
    with p.open("a", encoding="utf-8") as handle:
        handle.write('\n#[cfg(all(test,target_os="linux"))]\n#[path = "linux_replay_cases.rs"]\nmod linux_replay_cases;\n')
    for key in ["linux_readonly_replay.rs", "linux_replay_cases.rs"]:
        shutil.copyfile(repo/"verification"/key,src/"src"/key)

    core = ("analysis.rs", "discovery.rs", "node.rs", "planner.rs", "viewer.rs", "syntax.rs",
            "strict_records.rs", "compile_knowledge_tests.rs", "build_knowledge_tests.rs",
            "knowledge_directory.rs", "knowledge_query.rs", "knowledge_privacy.rs")
    for name in core:
        pinned = (repo / "rust/src" / name).read_bytes()
        isolated = (src / "src" / name).read_bytes()
        if pinned != isolated:
            raise ValueError(f"Nonplatform algorithm changed in staging: {name}")
        print(f"PASS exact algorithm bytes {name} / {hashlib.sha256(pinned).hexdigest()}")
    # Exclude the newly appended test registration from the envelope; its
    # actual validation logic and data limits must still be byte-identical.
    envelope = (repo/"rust/src/knowledge_envelope.rs").read_bytes()
    if not (src/"src/knowledge_envelope.rs").read_bytes().startswith(envelope):
        raise ValueError("Knowledge envelope validation bytes changed")
    for path in (src/"src").glob("*.rs"):
        if path.name in {"snapshot.rs","live_ownership_tests.rs","selected_carry_budget_tests.rs",
                         "token_measurement_tests.rs","knowledge_envelope.rs",
                         "linux_readonly_replay.rs","linux_replay_cases.rs"}:
            continue
        if path.read_bytes()!=(repo/"rust/src"/path.name).read_bytes():
            raise ValueError(f"Unexpected change in staged Rust source: {path.name}")
    print(f"PASS scratch-only Cargo test target; original app untouched; libc lock {version}")


if __name__ == "__main__":
    main()
