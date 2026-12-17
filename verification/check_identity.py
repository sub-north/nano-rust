"""Byte- and status-level parity of the native read-only identity contract."""
import json
from pathlib import Path
import subprocess
import sys

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "upstream/src"))
from nanolize.records import digest
from nanolize.operations import operation_identity

exe = repo / "rust/target/release/sub-nano-rust.exe"

def call(*argv, data=None, status=0):
    p = subprocess.run([str(exe), *argv], input=data, text=True, encoding="utf-8",
                       capture_output=True, cwd=repo, timeout=15)
    assert p.returncode == status, (argv, p.returncode, p.stderr)
    return json.loads(p.stdout) if status == 0 else p.stderr

def main():
    # Established protocol: the catalog and current executable determine the hash.
    result = call("--json", data=json.dumps({"action": "identity", "include_catalog": True}))
    assert result["schema_version"] == 1
    assert result["operation"] == "identity"
    assert result["catalog_scope"] == "native-read-only-json"
    assert result["operation_count"] == 3
    assert [o["name"] for o in result["catalog"]] == ["discover", "identity", "inspect"]
    expected = digest({
        "schema_version": 1, "contract_revision": result["contract_revision"],
        "package_version": result["version"], "operations": result["catalog"],
    })
    assert expected == result["operation_contract_digest"]
    print("PASS native catalog hash matches the upstream canonical digest implementation")
    compact = call("identity")
    assert compact["compatibility"] == "unknown" and "catalog" not in compact
    assert call("identity", "--expected-digest", expected)["compatibility"] == "aligned"
    print("PASS compact identity and runtime self-alignment")
    wire = call("identity", "--include-catalog")
    assert wire == result
    print("PASS named CLI and native JSON return the same identity")
    upstream = operation_identity(include_catalog=True)
    assert upstream["operation_count"] == 51
    assert call("identity", "--expected-digest", upstream["operation_contract_digest"])["compatibility"] == "mismatch"
    print("PASS native subset refuses to claim compatibility with the upstream 51-operation MCP catalog")
    rejected = call("identity", "--expected-digest", "A" * 64, status=2)
    assert "Expected operation digest must be a lowercase SHA-256" in rejected
    print("PASS invalid digests fail closed")

if __name__ == "__main__":
    main()
