//! Test-only hardening evidence for runner-private Windows export.
use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::{
    collections::{BTreeMap,BTreeSet}, ffi::OsString, fs::{self,File,OpenOptions},
    io::{Read,Seek,Write,ErrorKind}, mem::{offset_of,size_of},
    os::windows::{ffi::OsStrExt,fs::{MetadataExt,OpenOptionsExt},io::AsRawHandle},
    path::{Path,PathBuf}, ptr, sync::mpsc, time::Duration,
};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION,DELETE,FILE_ATTRIBUTE_DIRECTORY,FILE_ATTRIBUTE_REPARSE_POINT,
    FILE_DISPOSITION_INFO,FILE_FLAG_BACKUP_SEMANTICS,FILE_FLAG_OPEN_REPARSE_POINT,FILE_READ_ATTRIBUTES,
    FILE_RENAME_INFO,FILE_SHARE_DELETE,FILE_SHARE_READ,FileDispositionInfo,FileRenameInfo,
    GetVolumeInformationByHandleW,SetFileInformationByHandle,
};

fn fixture()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_HARDENED_EXPORT_ORACLE") else{return Ok(None);};
    let reference=crate::strict_records::parse(&fs::read(path)?,16*1024*1024)?;
    ensure!(reference["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected original pin");
    Ok(Some(reference))
}


// Experimental test-only scope: local NTFS and exclusively runner-owned,
// ordinary parent tree. No public command or production durability promise.
type FileId=(u32,u32,u32);
fn id(meta:&BY_HANDLE_FILE_INFORMATION)->FileId{
    (meta.dwVolumeSerialNumber,meta.nFileIndexHigh,meta.nFileIndexLow)
}

struct Parent{
    held:Vec<File>,
    input:PathBuf,
    canonical:PathBuf,
    key:FileId,
}
impl Parent{
    fn open(input:&Path)->Result<Self>{
        super::validate_path(input)?;
        let mut held=Vec::new();
        let mut previous:Option<PathBuf>=None;
        for ancestor in input.ancestors().collect::<Vec<_>>().into_iter().rev(){
            let handle=super::open_directory(ancestor)?;
            let current=super::name(&handle)?;
            if let Some(parent)=previous.as_deref(){
                ensure!(current.parent()==Some(parent),"Fixture publication must hold each real ancestor");
            }
            previous=Some(current);
            held.push(handle);
        }
        let last=held.last().context("Missing held runner parent")?;
        let mut filesystem=[0u16;32];
        // SAFETY: borrowed root directory handle and one bounded writable UTF-16
        // buffer; optional Win32 outputs not requested use null pointers.
        let ok=unsafe{GetVolumeInformationByHandleW(last.as_raw_handle(),ptr::null_mut(),0,
            ptr::null_mut(),ptr::null_mut(),ptr::null_mut(),filesystem.as_mut_ptr(),filesystem.len() as u32)};
        if ok==0{return Err(std::io::Error::last_os_error().into());}
        let end=filesystem.iter().position(|&u|u==0).unwrap_or(filesystem.len());
        ensure!(String::from_utf16_lossy(&filesystem[..end])=="NTFS","Only local NTFS runner publication is tested");
        let key=id(&super::identity(last)?);
        Ok(Self{held,input:input.to_owned(),canonical:previous.context("Missing canonical held directory")?,key})
    }
    fn check(&self)->Result<()>{
        let last=self.held.last().context("Missing held runner parent")?;
        ensure!(id(&super::identity(last)?)==self.key&&super::name(last)?==self.canonical,
            "Held runner parent identity changed");
        Ok(())
    }
    fn leaf(&self,name:&str)->Result<PathBuf>{
        ensure!((1..=80).contains(&name.len())&&name.bytes().all(|v|v.is_ascii_alphanumeric()||matches!(v,b'-'|b'_'))
            && !super::dos_device_component(name),"Publication requires one plain name in the owned runner directory");
        Ok(self.input.join(name))
    }
}

fn open_delete(path:&Path,directory:bool)->Result<File>{
    let flags=FILE_FLAG_OPEN_REPARSE_POINT|if directory{FILE_FLAG_BACKUP_SEMANTICS}else{0};
    let handle=OpenOptions::new().access_mode(DELETE|FILE_READ_ATTRIBUTES).share_mode(FILE_SHARE_READ)
        .custom_flags(flags).open(path)?;
    let meta=super::identity(&handle)?;
    ensure!(super::disk(&handle)&&meta.dwFileAttributes&FILE_ATTRIBUTE_REPARSE_POINT==0
        &&(meta.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY!=0)==directory
        &&(directory||meta.nNumberOfLinks==1),"Fixture rollback requires the ordinary original object");
    Ok(handle)
}
fn remove_held(handle:&File)->Result<()>{
    let request=FILE_DISPOSITION_INFO{DeleteFile:true};
    // SAFETY: the live handle owns DELETE access to the exact checked object;
    // the request and its size match the Win32 file information class.
    let ok=unsafe{SetFileInformationByHandle(handle.as_raw_handle(),FileDispositionInfo,
        ptr::from_ref(&request).cast(),size_of::<FILE_DISPOSITION_INFO>() as u32)};
    if ok==0{return Err(std::io::Error::last_os_error().into());}
    Ok(())
}

struct Stage{
    directory:File,
    path:PathBuf,
    key:FileId,
    created:BTreeMap<String,FileId>,
}
impl Stage{
    fn new(parent:&Parent)->Result<Self>{
        let leaf=format!("stage-{:032x}",rand::random::<u128>());
        let expected=parent.canonical.join(&leaf);
        fs::create_dir(&expected)?;
        // Do not touch a possibly replaced name if an initial stage handle
        // cannot be acquired. The test runner owns this fresh parent.
        let directory=open_delete(&expected,true)?;
        let key=id(&super::identity(&directory)?);
        ensure!(super::name(&directory)?==expected&&key.0==parent.key.0,
            "Stage must hold its exact owned path and local volume");
        Ok(Self{directory,path:expected,key,created:BTreeMap::new()})
    }
    fn member(&mut self,leaf:&str,body:&[u8])->Result<Vec<u8>>{
        ensure!(super::NAMES.contains(&leaf),"Refused an unknown fixture member name");
        let target=self.path.join(leaf);
        let mut file=OpenOptions::new().read(true).write(true).create_new(true).share_mode(0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(&target)?;
        let info=super::identity(&file)?;
        ensure!(super::disk(&file)&&info.nNumberOfLinks==1&&info.dwFileAttributes&
            (FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT)==0&&super::name(&file)?==target
            &&info.dwVolumeSerialNumber==self.key.0,"Staged member is not the expected ordinary local file");
        self.created.insert(leaf.into(),id(&info));
        file.write_all(body)?;
        file.sync_all()?;
        file.rewind()?;
        let mut observed=Vec::new();
        (&mut file).take(body.len() as u64+1).read_to_end(&mut observed)?;
        ensure!(observed==body&&id(&super::identity(&file)?)==id(&info),"Staged write did not round-trip identical bytes");
        Ok(observed)
    }
    fn rollback(self)->Result<()>{
        ensure!(super::name(&self.directory)?==self.path&&id(&super::identity(&self.directory)?)==self.key,
            "Refusing rollback of a changed staging directory");
        for (leaf,key) in self.created{
            let file=open_delete(&self.path.join(&leaf),false)?;
            ensure!(id(&super::identity(&file)?)==key&&super::name(&file)?==self.path.join(&leaf),
                "Refusing to delete a changed member during rollback");
            remove_held(&file)?;
        }
        // A foreign member would leave this directory nonempty: never recurse
        // or delete anything not recorded by this writer.
        ensure!(super::list(&self.path)?.is_empty(),"Fixture rollback found an unowned staged member");
        remove_held(&self.directory)?;
        drop(self.directory);
        ensure!(fs::symlink_metadata(&self.path).is_err_and(|e|e.kind()==ErrorKind::NotFound),
            "Private staging directory remains after controlled rollback");
        Ok(())
    }
}

fn rename_without_replacement(stage:&File,target:&Path)->Result<()>{
    let mut utf16=target.as_os_str().encode_wide().collect::<Vec<_>>();
    ensure!(utf16.len()<=32760,"Fixture publication name exceeds Win32 bound");
    let path_len=(utf16.len()*2) as u32;
    utf16.push(0);
    let offset=offset_of!(FILE_RENAME_INFO,FileName);
    let used=(offset+utf16.len()*2).max(size_of::<FILE_RENAME_INFO>());
    let mut aligned=vec![0u64;used.div_ceil(8)];
    let info=aligned.as_mut_ptr().cast::<FILE_RENAME_INFO>();
    // SAFETY: storage is aligned to eight bytes (at least the Win32 ABI
    // alignment) and large enough for header plus the entire UTF-16 name.
    // Source is the still-held staged directory. Target is an absolute
    // sibling resolved from the still-held ordinary parent and ancestors.
    // FileRenameInfo with zero ReplaceIfExists has no replace/copy fallback.
    let ok=unsafe{
        (*info).Anonymous.Flags=0;
        (*info).RootDirectory=ptr::null_mut();
        (*info).FileNameLength=path_len;
        utf16.as_ptr().copy_to_nonoverlapping(ptr::addr_of_mut!((*info).FileName).cast::<u16>(),utf16.len());
        SetFileInformationByHandle(stage.as_raw_handle(),FileRenameInfo,info.cast(),used as u32)
    };
    if ok==0{return Err(std::io::Error::last_os_error().into());}
    Ok(())
}

#[derive(Clone,Copy)]
pub(crate) enum Phase{Member(usize),BeforePublish,Committed}
struct Receipt{path:PathBuf,key:FileId}
fn publish(parent:&Parent,leaf:&str,package:&crate::knowledge_envelope::ValidatedPackage,
           mut on_stage:impl FnMut(Phase)->Result<()>)->Result<Receipt>{
    let target=parent.leaf(leaf)?;
    let expected=parent.canonical.join(leaf);
    parent.check()?;
    match fs::symlink_metadata(&target){
        Ok(meta) if meta.file_attributes()&FILE_ATTRIBUTE_REPARSE_POINT!=0=>anyhow::bail!("Fixture export destination is a reparse point"),
        Ok(_)=>anyhow::bail!("Fixture export destination already exists"),
        Err(err) if err.kind()==ErrorKind::NotFound=>{},
        Err(err)=>return Err(err.into()),
    }
    let files=crate::knowledge_directory::artifact_bytes(package)?;
    let mut stage=Stage::new(parent)?;
    let operation=(||->Result<()>{
        let mut observed=BTreeMap::new();
        for (i,(member,bytes)) in files.iter().enumerate(){
            observed.insert(member.clone(),stage.member(member,bytes)?);
            on_stage(Phase::Member(i+1))?;
        }
        let inventory=super::list(&stage.path)?;
        ensure!(inventory==super::NAMES.iter().map(OsString::from).collect::<BTreeSet<_>>(),
            "Unexpected staged runner file before publication");
        ensure!(crate::knowledge_directory::validated_files(&observed)?.validated_records()==package.validated_records(),
            "Staged output differs from the exact verified package");
        parent.check()?;
        on_stage(Phase::BeforePublish)?;
        parent.check()?;
        rename_without_replacement(&stage.directory,&expected)
    })();
    if let Err(err)=operation {
        return match stage.rollback(){
            Ok(())=>Err(err),
            Err(cleanup)=>Err(err.context(format!("Private stage cleanup not proved: {cleanup}"))),
        };
    }
    // Commit is irrevocable here. If the post-commit identity check cannot
    // be made, report it honestly and do not remove the named result.
    on_stage(Phase::Committed).context("Publication committed; late receipt acknowledgment failed")?;
    let published=OpenOptions::new().access_mode(FILE_READ_ATTRIBUTES).share_mode(FILE_SHARE_READ|FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT).open(&target)
        .context("Publication committed; final identity could not be reopened")?;
    let found=super::identity(&published)?;
    ensure!(id(&found)==stage.key&&super::name(&published)?==expected&&found.dwFileAttributes&FILE_ATTRIBUTE_REPARSE_POINT==0,
        "Publication committed; matching final identity could not be confirmed");
    Ok(Receipt{path:target,key:stage.key})
}
// Available only in cfg(test), and only from a runner area that the test
// created, never from a user or a public CLI operation.
pub(crate) struct ScratchPublisher(Parent);
impl ScratchPublisher{
    pub(crate) fn new(area:&crate::knowledge_artifact_tests::RunnerArea,child:&str)->Result<Self>{
        let owned=area.child(child)?;
        fs::create_dir(&owned)?;
        Ok(Self(Parent::open(&owned)?))
    }
    pub(crate) fn child(&self,name:&str)->Result<PathBuf>{self.0.leaf(name)}
    pub(crate) fn write(
        &self,name:&str,checked:&crate::knowledge_envelope::ValidatedPackage,hook:impl FnMut(Phase)->Result<()>,
    )->Result<PathBuf>{
        let receipt=publish(&self.0,name,checked,hook)?;
        let current=super::open_directory(&receipt.path)?;
        ensure!(id(&super::identity(&current)?)==receipt.key,
            "Publication committed; post-return file identity could not be confirmed");
        Ok(receipt.path)
    }
    pub(crate) fn assert_no_stage(&self)->Result<()>{
        self.0.check()?;
        ensure!(!fs::read_dir(&self.0.input)?.any(|entry|entry.map_or(true,|e|
            e.file_name().to_string_lossy().starts_with("stage-"))),"A private staged fixture remained");
        Ok(())
    }
}
fn accepted(oracle:&Value)->Result<crate::knowledge_envelope::ValidatedPackage>{
    crate::knowledge_envelope::validated(&crate::knowledge_envelope::bytes(&oracle["package"])?)
}
fn read_checks(receipt:&Receipt,oracle:&Value)->Result<()>{
    let handle=super::open_directory(&receipt.path)?;
    ensure!(id(&super::identity(&handle)?)==receipt.key,"Subsequent final read does not match the renamed source identity");
    let read=super::read(&receipt.path)?;
    let hashes=oracle["hashes"].as_object().context("Missing original file hashes")?;
    ensure!(read.len()==6&&read.iter().all(|(name,b)|hashes.get(name).and_then(Value::as_str)
        ==Some(crate::snapshot::sha(b).as_str())),"Local published files differ from original exact hashes");
    let validated=crate::knowledge_directory::validated_files(&read)?;
    ensure!(validated.validated_records()==&oracle["package"],"Published package differs from pinned original");
    Ok(())
}
fn absent(path:&Path)->bool{fs::symlink_metadata(path).is_err_and(|e|e.kind()==ErrorKind::NotFound)}

#[test]
fn hardened_export_incomplete_publication_never_escapes_runner_stage()->Result<()>{
    let Some(oracle)=fixture()? else{return Ok(());};
    ensure!(oracle["retained_partial_members"].as_array().is_some_and(|x|x.len()==2),
        "Expected original caught-partial witness");
    let checked=accepted(&oracle)?;
    let area=crate::knowledge_artifact_tests::RunnerArea::new()?;
    let root=area.child("private-parent")?;
    fs::create_dir(&root)?;
    let parent=Parent::open(&root)?;
    let destination=parent.leaf("blocked-output")?;
    let err=publish(&parent,"blocked-output",&checked,|phase|{
        ensure!(absent(&destination),"Staging exposed an incomplete final output");
        if matches!(phase,Phase::Member(2)){anyhow::bail!("Injected ordinary runner writer failure");}
        Ok(())
    }).err().context("Injected mid-write fixture unexpectedly committed")?;
    ensure!(err.to_string()=="Injected ordinary runner writer failure","Private rollback did not complete: {err}");
    ensure!(absent(&destination)&&fs::read_dir(&root)?.count()==0,"Caught failure exposed output or left private staging residue");
    let receipt=publish(&parent,"new-output",&checked,|phase|{
        if matches!(phase,Phase::Member(_)|Phase::BeforePublish){ensure!(absent(&root.join("new-output")),"Final name visible before commit");}
        Ok(())
    })?;
    read_checks(&receipt,&oracle)?;
    ensure!(fs::read_dir(&root)?.count()==1,"Success left an extra staged path");
    println!("PASS local NTFS: six files hidden at final name until checked publication; exact readback and same source file identity");
    println!("PASS caught failure after two files leaves no destination and no stage; original retained two exposed files");
    Ok(())
}

#[test]
fn hardened_export_exclusive_concurrent_commit_and_reparse_refusal()->Result<()>{
    let Some(oracle)=fixture()? else{return Ok(());};
    let checked=accepted(&oracle)?;
    let area=crate::knowledge_artifact_tests::RunnerArea::new()?;
    let root=area.child("private-parent")?;
    fs::create_dir(&root)?;
    let parent=Parent::open(&root)?;
    let leaf="race-output";
    let destination=parent.leaf(leaf)?;
    let results=std::thread::scope(|scope|->Result<Vec<Result<Receipt>>>{
        let (ready_send,ready_recv)=mpsc::channel();
        let mut writers=Vec::new();
        let mut starts=Vec::new();
        for _ in 0..2{
            let (start_send,start_recv)=mpsc::channel();
            starts.push(start_send);
            let ready=ready_send.clone();
            let args=(&parent,&checked);
            writers.push(scope.spawn(move ||publish(args.0,leaf,args.1,|phase|{
                if matches!(phase,Phase::BeforePublish){
                    ready.send(())?;
                    start_recv.recv_timeout(Duration::from_secs(20))?;
                }
                Ok(())
            })));
        }
        drop(ready_send);
        for _ in 0..2{ready_recv.recv_timeout(Duration::from_secs(20)).context("Both writers did not reach complete private staging")?;}
        ensure!(absent(&destination),"Final path appeared while both presentations were still staged");
        for sender in starts{sender.send(())?;}
        writers.into_iter().map(|writer|writer.join().map_err(|_|anyhow::anyhow!("Fixture publication thread panicked"))).collect()
    })?;
    let mut success=Vec::new();
    let mut refused=0;
    for outcome in results{
        match outcome{
            Ok(saved)=>success.push(saved),
            Err(err)=>{
                ensure!(err.downcast_ref::<std::io::Error>().is_some(),"Losing fixture did not roll back cleanly: {err}");
                refused+=1;
            }
        }
    }
    ensure!(success.len()==1&&refused==1&&fs::read_dir(&root)?.count()==1,
        "Exactly one same-name commit should succeed without leaving a stage");
    read_checks(&success[0],&oracle)?;
    let err=publish(&parent,leaf,&checked,|_|Ok(())).err().context("Repeat publication unexpectedly replaced committed output")?;
    ensure!(err.to_string()=="Fixture export destination already exists","Wrong repeat collision outcome");
    read_checks(&success[0],&oracle)?;

    let link=root.join("reparse");
    std::os::windows::fs::symlink_dir(&destination,&link)?;
    let err=publish(&parent,"reparse",&checked,|_|Ok(())).err().context("Reparse target unexpectedly accepted")?;
    ensure!(err.to_string()=="Fixture export destination is a reparse point"&&Parent::open(&link).is_err(),
        "Writer did not reject reparse destination and parent before writes");
    fs::remove_dir(&link)?;
    let blocked=root.join("other-parent-name");
    match fs::rename(&root,&blocked){
        Ok(())=>{
            fs::rename(&blocked,&root)?;
            anyhow::bail!("A held runner parent could be renamed during publication");
        }
        Err(_)=>parent.check()?,
    }
    ensure!(publish(&parent,"../outside",&checked,|_|Ok(())).is_err()&&fs::read_dir(&root)?.count()==1,
        "Unowned path or temporary stage escaped isolation");
    println!("PASS concurrent same-name contenders: one commit, one no-overwrite, winning file identity unchanged");
    println!("PASS caught collision cleanup, reparse destination/parent refused, ancestor rename held, no traversal");
    Ok(())
}

#[cfg(feature="oracle-export-probe")]
pub(crate) struct HeldProbeSource { _root: Parent }
#[cfg(feature="oracle-export-probe")]
pub(crate) fn hold_probe_source(root:&Path)->Result<HeldProbeSource>{
    Ok(HeldProbeSource{_root:Parent::open(root)?})
}
#[cfg(feature="oracle-export-probe")]
pub(crate) fn read_probe_input(root:&Path,member:&str)->Result<Vec<u8>>{
    let parent=Parent::open(root)?;
    ensure!(member=="oracle.json"||matches!(member,"plan-0.json"|"plan-1.json"|"plan-2.json"|"plan-3.json"),
        "Unknown fixed subprocess input");
    let (mut file,meta)=super::open_member(&parent.canonical.join(member))?;
    let actual=super::name(&file)?;
    ensure!(actual.parent()==Some(parent.canonical.as_path())&&actual.file_name().is_some_and(|part|part==member),
        "Subprocess input escaped its held parent");
    let size=((meta.nFileSizeHigh as u64)<<32)|u64::from(meta.nFileSizeLow);
    ensure!(size<=32*1024*1024,"Understanding JSON input exceeds the 32 MiB limit");
    let mut bytes=Vec::new();
    (&mut file).take(size+1).read_to_end(&mut bytes)?;
    let after=super::identity(&file)?;
    ensure!(bytes.len() as u64==size&&id(&meta)==id(&after)&&after.nNumberOfLinks==1&&
        meta.ftLastWriteTime.dwHighDateTime==after.ftLastWriteTime.dwHighDateTime&&
        meta.ftLastWriteTime.dwLowDateTime==after.ftLastWriteTime.dwLowDateTime,
        "Subprocess input changed before it was consumed");
    parent.check()?;
    Ok(bytes)
}
#[cfg(feature="oracle-export-probe")]
impl ScratchPublisher{
    pub(crate) fn open_probe_owned(path:&Path)->Result<Self>{
        // The test subprocess binds this parent to its preallocated exact
        // runner-owned child first; we still hold every ordinary ancestor.
        Ok(Self(Parent::open(path)?))
    }
}
