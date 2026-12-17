// Read-only Linux boundary for the same fixed knowledge package as the
// Windows handle adapter. This module is never compiled into the default app.
use anyhow::{Context,Result,ensure,bail};
use std::{
    collections::{BTreeMap,BTreeSet}, ffi::{CStr,CString,OsStr},
    fs::{self, File, Metadata}, io::{self,Read}, mem::MaybeUninit,
    os::{fd::{AsRawFd,FromRawFd},unix::{ffi::OsStrExt,fs::MetadataExt}},
    path::{Component,Path}, ptr::NonNull,
};
use crate::knowledge_directory::{FILES,MAX_BYTES};

const DIR_FLAGS:libc::c_int=libc::O_RDONLY|libc::O_DIRECTORY|libc::O_NOFOLLOW|libc::O_CLOEXEC;
const PIN_FLAGS:libc::c_int=libc::O_PATH|libc::O_NOFOLLOW|libc::O_CLOEXEC;
const READ_FLAGS:libc::c_int=libc::O_RDONLY|libc::O_NONBLOCK|libc::O_CLOEXEC;
const DIRECTORY:&str="Knowledge directory must be an ordinary directory";
const MEMBER:&str="Knowledge member must be an ordinary non-linked file";
const INVENTORY:&str="Knowledge directory has missing or unexpected files";
const CHANGED:&str="Knowledge directory changed during guarded intake";

fn open_at(parent:libc::c_int,name:&OsStr,flags:libc::c_int)->io::Result<File>{
    let c=CString::new(name.as_bytes())?;
    // SAFETY: initialized NUL-terminated name; callers hold the directory
    // descriptor across the call. No O_CREAT flag or variadic mode is used.
    let descriptor=unsafe {libc::openat(parent,c.as_ptr(),flags)};
    if descriptor<0{return Err(io::Error::last_os_error());}
    // SAFETY: openat returned a fresh fd and ownership is transferred once.
    Ok(unsafe {File::from_raw_fd(descriptor)})
}
fn open_child(root:&File,name:&OsStr,flags:libc::c_int)->io::Result<File>{
    open_at(root.as_raw_fd(),name,flags)
}

#[derive(Debug,Clone,Copy,Eq,PartialEq)]
struct Stamp{
    dev:u64,ino:u64,mode:u32,links:u64,bytes:u64,
    modified:(i64,i64),changed:(i64,i64),
}
impl Stamp{
    fn of(info:&Metadata)->Self{
        Self{dev:info.dev(),ino:info.ino(),mode:info.mode(),links:info.nlink(),bytes:info.size(),
            modified:(info.mtime(),info.mtime_nsec()),changed:(info.ctime(),info.ctime_nsec())}
    }
    fn identity(self)->(u64,u64){(self.dev,self.ino)}
}
fn stamp(file:&File)->io::Result<Stamp>{Ok(Stamp::of(&file.metadata()?))}

struct Ancestors(Vec<File>);
impl Ancestors{
    fn open(path:&Path)->Result<Self>{
        ensure!(path.is_absolute()&&path.as_os_str().as_bytes().len()<=4096&&
            !path.as_os_str().as_bytes().starts_with(b"//"),DIRECTORY);
        let mut parts=path.components();
        ensure!(parts.next()==Some(Component::RootDir),DIRECTORY);
        let mut handles=vec![open_at(libc::AT_FDCWD,OsStr::new("/"),DIR_FLAGS).context(DIRECTORY)?];
        for part in parts {
            let Component::Normal(name)=part else {bail!(DIRECTORY)};
            ensure!(handles.len()<=64,DIRECTORY);
            let next=open_child(handles.last().context(DIRECTORY)?,name,DIR_FLAGS).context(DIRECTORY)?;
            handles.push(next);
        }
        Ok(Self(handles))
    }
    fn root(&self)->Result<&File>{self.0.last().context(DIRECTORY)}
    fn verify_binding(&self,path:&Path)->Result<()>{
        let rebound=Self::open(path).context(CHANGED)?;
        ensure!(rebound.0.len()==self.0.len(),CHANGED);
        for (old,new) in self.0.iter().zip(&rebound.0){
            ensure!(stamp(old).context(CHANGED)?.identity()==stamp(new).context(CHANGED)?.identity(),CHANGED);
        }
        Ok(())
    }
}

struct Stream(NonNull<libc::DIR>);
impl Stream{
    fn open(root:&File)->Result<Self>{
        let independent=open_child(root,OsStr::new("."),DIR_FLAGS).context(INVENTORY)?;
        // SAFETY: this fresh directory fd is owned by us and remains valid
        // until fdopendir either fails or takes ownership.
        let stream=unsafe {libc::fdopendir(independent.as_raw_fd())};
        let stream=NonNull::new(stream).context(INVENTORY)?;
        std::mem::forget(independent);
        Ok(Self(stream))
    }
}
impl Drop for Stream{
    fn drop(&mut self){
        // SAFETY: the owned stream is closed exactly once, including its fd.
        unsafe {libc::closedir(self.0.as_ptr());}
    }
}
fn list(root:&File)->Result<BTreeSet<Vec<u8>>>{
    let stream=Stream::open(root)?;
    let mut names=BTreeSet::new();
    loop {
        // SAFETY: this is our own DIR stream and thread-local Linux errno.
        // POSIX uses null on both EOF and errors; clear and test errno.
        let entry=unsafe {
            *libc::__errno_location()=0;
            libc::readdir(stream.0.as_ptr())
        };
        if entry.is_null(){
            // SAFETY: current thread-local errno from the preceding readdir.
            ensure!(unsafe{*libc::__errno_location()}==0,INVENTORY);
            break;
        }
        // SAFETY: d_name is a nul-terminated string from this stream and
        // stays valid until the next readdir on it. Copy it before continuing.
        let name=unsafe {CStr::from_ptr((*entry).d_name.as_ptr())}.to_bytes();
        if matches!(name,b"."|b".."){continue;}
        ensure!(names.insert(name.to_vec())&&names.len()<=FILES.len()+1,INVENTORY);
    }
    Ok(names)
}
fn descriptors()->Result<File>{
    // The only intentionally followed links are the Linux kernel's own
    // procfs self/fd links, never names from a package or the CLI. Verify
    // the filesystem before using that descriptor to reopen our own pin.
    let proc=File::open("/proc/self/fd").context("Linux held-file intake requires procfs")?;
    let mut buffer=MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: fstatfs receives one live fd and writable statfs storage.
    let status=unsafe{libc::fstatfs(proc.as_raw_fd(),buffer.as_mut_ptr())};
    ensure!(status==0,"Linux held-file intake requires procfs");
    // SAFETY: successful fstatfs initialized the structure.
    let actual=unsafe{buffer.assume_init()};
    ensure!(actual.f_type==libc::PROC_SUPER_MAGIC,"Linux held-file intake requires procfs");
    Ok(proc)
}
fn pin(root:&File,name:&OsStr,device:u64)->Result<(File,Stamp)>{
    let pin=open_child(root,name,PIN_FLAGS).context(MEMBER)?;
    let info=pin.metadata().context(MEMBER)?;
    let bound=Stamp::of(&info);
    // O_PATH obtains a reference but does not open a device or FIFO for
    // I/O. A symlink pin is itself a symlink and is rejected right here.
    ensure!(info.is_file()&&bound.links==1&&bound.dev==device,MEMBER);
    Ok((pin,bound))
}
fn reopen(proc:&File,pinned:&File,before:Stamp)->Result<File>{
    let fd=pinned.as_raw_fd().to_string();
    let reader=open_child(proc,OsStr::new(&fd),READ_FLAGS).context(MEMBER)?;
    ensure!(stamp(&reader).context(MEMBER)?==before,MEMBER);
    Ok(reader)
}

pub(crate) fn read(root:&Path)->Result<BTreeMap<String,Vec<u8>>>{
    let held=Ancestors::open(root)?;
    let directory=held.root()?;
    let directory_stamp=stamp(directory).context(DIRECTORY)?;
    let expected=FILES.iter().copied().chain(["index.json"]).collect::<Vec<_>>();
    let wire_names=expected.iter().map(|name|name.as_bytes().to_vec()).collect::<BTreeSet<_>>();
    ensure!(list(directory)?==wire_names,INVENTORY);
    let proc=descriptors()?;

    let mut total=0usize;
    let mut members=Vec::new();
    let mut files=BTreeMap::new();
    for name in expected {
        let leaf=OsStr::new(name);
        let (pinned,before)=pin(directory,leaf,directory_stamp.dev)?;
        ensure!(before.bytes<=(MAX_BYTES-total) as u64,"Knowledge package exceeds the size limit");
        let mut reader=reopen(&proc,&pinned,before)?;
        let mut bytes=Vec::new();
        (&mut reader).take(before.bytes+1).read_to_end(&mut bytes).context(MEMBER)?;
        ensure!(bytes.len() as u64==before.bytes&&stamp(&reader).context(MEMBER)?==before,MEMBER);
        total+=bytes.len();
        files.insert(name.to_owned(),bytes);
        members.push((leaf,pinned,reader,before));
    }
    ensure!(list(directory)?==wire_names,INVENTORY);
    for (leaf,pinned,reader,before) in &members{
        let (_,current)=pin(directory,leaf,directory_stamp.dev).context(CHANGED)?;
        ensure!(current==*before&&stamp(pinned).context(CHANGED)?==*before&&
            stamp(reader).context(CHANGED)?==*before,CHANGED);
    }
    ensure!(stamp(directory).context(CHANGED)?==directory_stamp,CHANGED);
    held.verify_binding(root)?;
    Ok(files)
}

#[cfg(test)]
mod tests{
    use super::*;
    struct Fixture(std::path::PathBuf);
    impl Fixture{
        fn make()->Result<Self>{
            let p=std::env::temp_dir().join(format!("nano-held-input-{}-{}",std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()));
            fs::create_dir(&p)?;
            Ok(Self(p))
        }
    }
    impl Drop for Fixture{
        fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}
    }
    #[test]
    fn held_linux_got_the_old_file_after_name_replacement()->Result<()>{
        let fixture=Fixture::make()?;
        let held=Ancestors::open(&fixture.0)?;
        let root=held.root()?;
        fs::write(fixture.0.join("member"),"original")?;
        let device=stamp(root)?.dev;
        let (old,before)=pin(root,OsStr::new("member"),device)?;
        // Open the already pinned ordinary file before simulating replacement.
        let mut reader=reopen(&descriptors()?,&old,before)?;
        fs::rename(fixture.0.join("member"),fixture.0.join("old"))?;
        fs::write(fixture.0.join("member"),"attacker-selected different file")?;
        let (_,after)=pin(root,OsStr::new("member"),device)?;
        let mut text=String::new();
        reader.read_to_string(&mut text)?;
        ensure!(after.identity()!=before.identity()&&text=="original","Held reader followed a replacement name");
        println!("PASS held reader preserved original file identity; rebind detects the replacement");
        Ok(())
    }
    #[test]
    fn held_linux_directory_path_rebind_detects_replaced_ancestor()->Result<()>{
        let fixture=Fixture::make()?;
        let ancestor=fixture.0.join("parent");
        let entered=ancestor.join("child");
        fs::create_dir_all(&entered)?;
        let held=Ancestors::open(&entered)?;
        fs::rename(&ancestor,fixture.0.join("former"))?;
        fs::create_dir_all(&entered)?;
        let problem=held.verify_binding(&entered).expect_err("Ancestor replacement went undetected");
        ensure!(problem.to_string()==CHANGED,"Inexact held-directory failure classification");
        println!("PASS retained ancestor descriptors detect a replaced directory chain");
        Ok(())
    }
}
