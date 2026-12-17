"""Lock down the real native stdin JSON boundary before implementing knowledge packages."""
import json
from pathlib import Path
import subprocess
import sys

repo=Path(__file__).resolve().parents[1]
exe=repo/"rust/target/release/sub-nano-rust.exe"
fixture=repo/"upstream/examples/capability_project"
sys.path.insert(0,str(repo/"upstream/src"))
from nanolize.records import loads_strict
from nanolize.analysis import inspect_repository

def native(body):
    return subprocess.run([str(exe),"--json"],input=body,capture_output=True,timeout=30)

def main():
    path=json.dumps(str(fixture))
    duplicates=(
        ("duplicate top-level routing field", '{"action":"bad","action":"inspect","path":'+path+'}'),
        ("duplicate nested package-like member", '{"action":"inspect","path":'+path+',"manifest":{"binding":1,"binding":2}}'),
    )
    for label, text in duplicates:
        try:
            loads_strict(text)
        except ValueError as err:
            assert "Duplicate JSON object key" in str(err), err
        else:
            raise AssertionError(f"Python unexpectedly accepted {label}")
        result=native(text.encode("utf-8"))
        assert result.returncode == 1 and b"Duplicate JSON object key" in result.stderr, (label, result.returncode, result.stderr)
        print(f"PASS {label} refused before dispatch")
    good=native(json.dumps({"action":"inspect","path":str(fixture),"limit":3}).encode("utf-8"))
    assert good.returncode == 0 and json.loads(good.stdout) == inspect_repository(fixture, limit=3)
    print("PASS real upstream example still uses the native scanner")
    for invalid in (b'{"action":"inspect","other":NaN}', b'{"action":"inspect"}{}', b'\xff'):
        checked=native(invalid)
        assert checked.returncode == 1 and not checked.stdout
        print("PASS rejected invalid or non-finite JSON")
    too_large=native(b" " * (32 * 1024 * 1024 + 1))
    assert too_large.returncode == 1 and b"size bound" in too_large.stderr
    print("PASS input larger than 32 MiB is bounded before parsing")

if __name__ == "__main__":
    main()
