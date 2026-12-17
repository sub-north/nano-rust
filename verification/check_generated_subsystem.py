"""Read only a generated Windows executable header; do not run or modify it.

PE optional-header fields and subsystem codes:
https://learn.microsoft.com/en-us/windows/win32/debug/pe-format
"""
import argparse
from pathlib import Path
import struct

parser=argparse.ArgumentParser()
parser.add_argument("binary",type=Path)
parser.add_argument("mode",choices=["gui","console"])
args=parser.parse_args()
expected={"gui":2,"console":3}[args.mode]
with args.binary.open("rb") as raw:
    assert raw.read(2)==b"MZ","Generated file has no DOS header"
    raw.seek(0x3c)
    start,=struct.unpack("<I",raw.read(4))
    assert 64<=start<=65536,"Generated PE header is outside the expected span"
    raw.seek(start)
    header=raw.read(24)
    assert header[:4]==b"PE\0\0","Generated file has no PE signature"
    length,=struct.unpack_from("<H",header,20)
    assert length>=70,"Generated PE has no expected subsystem field"
    optional=raw.read(70)
    kind,=struct.unpack_from("<H",optional)
    assert kind in (0x10b,0x20b),f"Unexpected generated optional header: {kind:#x}"
    subsystem,=struct.unpack_from("<H",optional,68)
    assert subsystem==expected,f"Expected {args.mode} subsystem {expected}, got {subsystem}"
    print(f"PASS {args.binary.name} is a Windows {args.mode} executable (PE subsystem {subsystem})")
