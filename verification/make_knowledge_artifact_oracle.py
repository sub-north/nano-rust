"""Trace original six-file serialization from independently generated public inputs."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--oracle",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.repo.resolve()/"upstream/src"))
    from nanolize.knowledge import read_knowledge_package, write_knowledge_package
    from nanolize.records import canonical
    known=("index.json","overview.md","capabilities.json","contracts.jsonl","relations.jsonl","evidence.jsonl")
    source=json.loads(args.oracle.read_text(encoding="utf-8"))
    packages=[("public",source["package"]),*(source["rich_packages"].items())]
    expected=[]
    with TemporaryDirectory(prefix="subnano-artifact-") as area:
        for title,package in packages:
            target=Path(area)/title
            receipt=write_knowledge_package(package,target)
            actual=read_knowledge_package(target)
            assert actual==package
            assert set(p.name for p in target.iterdir())==set(known)
            files={name:(target/name).read_bytes().decode("utf-8") for name in known}
            expected.append({"case":title,"package":package,"file_utf8":files,
                             "file_sha256":receipt["files"],"index_sha256":receipt["index_sha256"]})
            print(f"PASS pinned original six-file byte receipt and readback: {title}")
        hold=Path(area)/"already present"
        hold.mkdir()
        mark=hold/"unrelated"
        mark.write_bytes(b"unchanged")
        try: write_knowledge_package(source["package"],hold)
        except FileExistsError: pass
        else: raise AssertionError("pinned writer overwrote an existing directory")
        assert mark.read_bytes()==b"unchanged" and list(hold.iterdir())==[mark]
        print("PASS pinned original preserves a populated pre-existing destination")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(canonical({"upstream_commit":source["upstream_commit"],"cases":expected})+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
