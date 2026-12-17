"""Create ephemeral oracle input from Python's full default Unicode case fold.

This is reference test data, not a Rust runtime dependency.
Unicode 15.0.0 C+F data: https://www.unicode.org/Public/15.0.0/ucd/CaseFolding.txt
Unicode data licence: https://www.unicode.org/license.txt
"""
import json
import pathlib
import sys
import unicodedata

if unicodedata.unidata_version != "15.0.0":
    sys.exit("The pinned knowledge comparison requires Unicode 15.0.0")
data = {chr(i): chr(i).casefold() for i in range(0x110000) if chr(i) != chr(i).casefold()}
if len(data) != 1530:
    sys.exit("Full default Unicode 15.0.0 case-fold mapping is incomplete")
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    "unicode": unicodedata.unidata_version,
    "license": "https://www.unicode.org/license.txt",
    "mapping": data,
}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))+"\n", encoding="utf-8")
print(f"PASS generated {len(data)} full Unicode 15.0.0 case-fold mappings from the pinned runtime")
