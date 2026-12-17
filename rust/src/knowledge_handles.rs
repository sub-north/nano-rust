// Native guarded intake for NVIDIA Nanolize's fixed knowledge archive.
// Original directory contract: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// Windows guarded local-volume adapter. No provider, shell, or network fallback.
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs::{self, File, OpenOptions},
    io::Read,
    mem::MaybeUninit,
    os::windows::{ffi::OsStringExt, fs::OpenOptionsExt, io::AsRawHandle},
    path::{Component, Path, PathBuf, Prefix},
};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
    FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ, FILE_TYPE_DISK, GetFileInformationByHandle, GetFileType,
    GetFinalPathNameByHandleW, GetDriveTypeW,
};

const NAMES: [&str;6] = ["index.json","overview.md","capabilities.json","contracts.jsonl","relations.jsonl","evidence.jsonl"];
const MAX_BYTES: usize=16*1024*1024;

fn identity(handle: &File) -> Result<BY_HANDLE_FILE_INFORMATION> {
    let mut result=MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::uninit();
    // SAFETY: the borrowed handle stays open; Win32 writes only the initialized
    // BY_HANDLE_FILE_INFORMATION footprint when the function reports success.
    let ok=unsafe{GetFileInformationByHandle(handle.as_raw_handle(),result.as_mut_ptr())};
    if ok==0 { return Err(std::io::Error::last_os_error().into()); }
    // SAFETY: the API succeeded on a pointer to storage for the documented struct.
    Ok(unsafe{result.assume_init()})
}

fn name(handle: &File) -> Result<PathBuf> {
    let mut buffer=vec![0u16;32768];
    // SAFETY: Win32 receives an open borrowed handle and a buffer valid for
    // exactly its given UTF-16 capacity. DOS normalized names are requested.
    let count=unsafe{GetFinalPathNameByHandleW(handle.as_raw_handle(),buffer.as_mut_ptr(),buffer.len() as u32,0)};
    if count==0 { return Err(std::io::Error::last_os_error().into()); }
    ensure!((count as usize)<buffer.len(),"Knowledge handle path exceeds the size limit");
    Ok(PathBuf::from(OsString::from_wide(&buffer[..count as usize])))
}

fn disk(handle:&File) -> bool {
    // SAFETY: Win32 only queries metadata of the open, borrowed handle.
    (unsafe{GetFileType(handle.as_raw_handle())})==FILE_TYPE_DISK
}

fn open_directory(path:&Path) -> Result<File> {
    let f=OpenOptions::new().read(true).access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_READ).custom_flags(FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path).context("Cannot open an ordinary directory")?;
    let meta=identity(&f).context("Cannot inspect ordinary directory handle")?;
    ensure!(disk(&f) && meta.dwFileAttributes&FILE_ATTRIBUTE_REPARSE_POINT==0
        && meta.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY!=0,
        "Knowledge directory must be an ordinary directory");
    Ok(f)
}

fn open_member(path:&Path) -> Result<(File,BY_HANDLE_FILE_INFORMATION)> {
    let f=OpenOptions::new().read(true).share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(path)
        .context("Knowledge member must be an ordinary non-linked file")?;
    let meta=identity(&f).context("Cannot inspect ordinary non-linked file handle")?;
    ensure!(disk(&f) && meta.dwFileAttributes&(FILE_ATTRIBUTE_REPARSE_POINT|FILE_ATTRIBUTE_DIRECTORY)==0
        && meta.nNumberOfLinks==1,
        "Knowledge member must be an ordinary non-linked file");
    Ok((f,meta))
}

fn dos_device_component(name:&str) -> bool {
    // DOS device spellings remain reserved with extensions. Windows also
    // recognises the three superscript digits for COM/LPT names.
    let start=name.split('.').next().unwrap_or_default().trim_end_matches(' ').to_ascii_uppercase();
    matches!(start.as_str(),"CON"|"PRN"|"AUX"|"NUL"|"CONIN$"|"CONOUT$")
        || start.strip_prefix("COM").or_else(||start.strip_prefix("LPT"))
            .is_some_and(|n|matches!(n,"1"|"2"|"3"|"4"|"5"|"6"|"7"|"8"|"9"|"¹"|"²"|"³"))
}

fn validate_path(path:&Path) -> Result<()> {
    let mut components=path.components();
    let Some(Component::Prefix(prefix))=components.next() else { anyhow::bail!("Knowledge directory must be an ordinary directory on a local drive"); };
    let Prefix::Disk(letter)=prefix.kind() else { anyhow::bail!("Knowledge directory must be an ordinary directory on a local drive"); };
    ensure!(matches!(components.next(),Some(Component::RootDir)),
        "Knowledge directory must be an ordinary directory on a local drive");
    let volume=[u16::from(letter),u16::from(b':'),u16::from(b'\\'),0];
    // SAFETY: a terminated ASCII drive root is live for this call. A remote,
    // removable, optical, RAM or unknown drive cannot reach any file APIs.
    // DRIVE_FIXED is 3 per the documented GetDriveTypeW contract.
    ensure!(unsafe{GetDriveTypeW(volume.as_ptr())}==3,
        "Knowledge directory must be an ordinary directory on a local drive");
    for component in components {
        let Component::Normal(name)=component else { anyhow::bail!("Knowledge directory must be an ordinary directory"); };
        let name=name.to_str().context("Invalid directory name")?;
        ensure!(name.chars().all(|c|c>=' ' && !r#":*?"<>|"#.contains(c)) &&
            !name.ends_with(['.',' ']) && !dos_device_component(name),"Knowledge directory must be an ordinary directory");
    }
    Ok(())
}

fn list(path:&Path) -> Result<BTreeSet<OsString>> {
    let mut entries=BTreeSet::new();
    for entry in fs::read_dir(path)? {
        entries.insert(entry?.file_name());
        ensure!(entries.len()<=NAMES.len(),"Knowledge directory has missing or unexpected files");
    }
    Ok(entries)
}

pub(crate) fn read(root:&Path) -> Result<BTreeMap<String,Vec<u8>>> {
    validate_path(root)?;
    let ancestors=root.ancestors().collect::<Vec<_>>();
    let mut directories=Vec::new();
    let mut previous=Option::<PathBuf>::None;
    // Hold every validated directory handle with read sharing but without
    // delete sharing. Check the actual normalized handle ancestry as well.
    for entry in ancestors.into_iter().rev() {
        let handle=open_directory(entry)?;
        let actual=name(&handle)?;
        if let Some(parent)=previous.as_deref() {
            ensure!(actual.parent()==Some(parent),"Knowledge directory must be an ordinary directory");
        }
        previous=Some(actual);
        directories.push(handle);
    }
    let root=previous.context("Knowledge directory must be an ordinary directory")?;
    let expected=NAMES.iter().map(|name|OsString::from(*name)).collect::<BTreeSet<_>>();
    ensure!(list(&root)?==expected,"Knowledge directory has missing or unexpected files");
    let mut locked=Vec::new();
    let mut result=BTreeMap::new();
    let mut total=0usize;
    for member in NAMES {
        let (mut file,before)=open_member(&root.join(member))?;
        let actual=name(&file)?;
        ensure!(actual.parent()==Some(root.as_path()) &&
            actual.file_name().is_some_and(|part|part==member),
            "Knowledge member must be an ordinary non-linked file");
        let size=((before.nFileSizeHigh as u64)<<32)|(before.nFileSizeLow as u64);
        ensure!(size<=(MAX_BYTES-total) as u64,"Knowledge package exceeds the size limit");
        let mut body=Vec::new();
        (&mut file).take(size+1).read_to_end(&mut body)?;
        let after=identity(&file)?;
        ensure!(body.len() as u64==size &&
            before.nFileSizeHigh==after.nFileSizeHigh && before.nFileSizeLow==after.nFileSizeLow &&
            before.dwVolumeSerialNumber==after.dwVolumeSerialNumber &&
            before.nFileIndexHigh==after.nFileIndexHigh && before.nFileIndexLow==after.nFileIndexLow &&
            before.ftLastWriteTime.dwHighDateTime==after.ftLastWriteTime.dwHighDateTime &&
            before.ftLastWriteTime.dwLowDateTime==after.ftLastWriteTime.dwLowDateTime &&
            after.nNumberOfLinks==1 && after.dwFileAttributes&FILE_ATTRIBUTE_REPARSE_POINT==0,
            "Knowledge member changed or ceased to be an ordinary non-linked file");
        total+=body.len();
        result.insert(member.to_owned(),body);
        locked.push(file);
    }
    ensure!(list(&root)?==expected,"Knowledge directory has missing or unexpected files");
    // Keep directory and member handles alive through the final inventory check.
    drop(locked);
    drop(directories);
    Ok(result)
}

#[cfg(all(test,windows))]
#[path = "hardened_export_tests.rs"]
pub(crate) mod hardened_export_tests;
