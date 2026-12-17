# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a tiny, dependency-free wheel of the sample package from the candidate's actual source bytes.

This fixture deliberately avoids a downloadable build backend. It is a real
wheel installed by pip, not a stand-in that copies modules into site-packages.
"""
import base64
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path


root, output = (Path(value).resolve() for value in sys.argv[1:])
if output.is_relative_to(root):
    raise ValueError("Build output must be outside the candidate checkout")
output.mkdir(parents=True, exist_ok=True)
distribution = "nanolize_shapes-1.0.0"
info = distribution + ".dist-info"
entries = {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted((root / "shapes").rglob("*.py"))}
if "shapes/__init__.py" not in entries:
    raise ValueError("The candidate holds no shapes package")
source_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()}
entries[info + "/METADATA"] = (
    "Metadata-Version: 2.1\nName: nanolize-shapes\nVersion: 1.0.0\n"
    "Summary: Offline nanolize delivery fixture\nRequires-Python: >=3.11\n\n"
).encode()
entries[info + "/WHEEL"] = (
    "Wheel-Version: 1.0\nGenerator: nanolize-offline-delivery-example\n"
    "Root-Is-Purelib: true\nTag: py3-none-any\n"
).encode()
record = io.StringIO(newline="")
writer = csv.writer(record, lineterminator="\n")
for name, data in sorted(entries.items()):
    sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    writer.writerow((name, "sha256=" + sha, len(data)))
writer.writerow((info + "/RECORD", "", ""))
entries[info + "/RECORD"] = record.getvalue().encode()
wheel = output / (distribution + "-py3-none-any.whl")
with zipfile.ZipFile(wheel, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for name, data in sorted(entries.items()):
        member = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
        member.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(member, data)
print(json.dumps({"wheel": wheel.name, "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                  "candidate_source_sha256": source_hashes, "network_used": False}, sort_keys=True))
