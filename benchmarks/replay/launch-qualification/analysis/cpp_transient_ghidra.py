"""Freeze or run one authored C++ cold-transient qualification cell on WSL ext4."""

import argparse
import base64
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import zipfile


HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent.parent
REPO = REPLAY.parent.parent
FIXTURE = REPO / "tests/fixtures/classes/hier-gcc-O2"
INPUT_SHA = "71101d4b884616edf0c546202d9e7a891edd7b7b6d35b8bbf3d23081fc485f7f"
ENTRY = 0x3230
PIE_BASE = 0x100000
WITNESS_SIZE = 4
CPU = 28
PAIRS = 40
DELIVERABLE = "selected-entry-pseudocode-sum-of-call-results-and-original-entry-witness-v1"
IDENTIFIER = r"[A-Za-z_]\w*"
SCALAR_CAST = (r"(?:(?:signed|unsigned)\s+)?(?:char|short|int|long(?:\s+long)?|u?int\d+_t"
               r"|undefined\d+|byte|uint|ulong|ushort|uchar|size_t|unsigned|signed)")

GHIDRA_ATTEST = r"""import ghidra.app.script.GhidraScript;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HexFormat;

public class ZwEntryEvidence extends GhidraScript {
    @Override public void run() throws Exception {
        String[] args = getScriptArgs();
        var entry = toAddr(Long.decode(args[0]).longValue());
        var memory = currentProgram.getMemory();
        int count = Integer.parseInt(args[1]);
        long offset = memory.getAddressSourceInfo(entry).getFileOffset();
        byte[] bytes = new byte[count];
        for (int i = 0; i < count; i++) {
            var source = memory.getAddressSourceInfo(entry.add(i));
            if (source.getFileOffset() != offset + i) {
                throw new IllegalStateException("noncontiguous original file span");
            }
            bytes[i] = source.getOriginalValue();
        }
        Files.writeString(Path.of(args[2]), String.format(
            "{\"address\":%d,\"image_base\":%d,\"file_offset\":%d,\"bytes\":\"%s\"}",
            entry.getOffset(), currentProgram.getImageBase().getOffset(), offset,
            HexFormat.of().formatHex(bytes)));
    }
}
"""


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_sha(archive, member_name):
    if isinstance(archive, zipfile.ZipFile):
        with archive.open(member_name) as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    member = archive.getmember(member_name)
    if not member.isfile():
        raise ValueError(f"archive member {member_name} is not a regular file")
    with archive.extractfile(member) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lock_at_revision(revision):
    git = ["git"]
    location = REPO / ".git"
    if location.is_file():
        gitdir = location.read_text().strip().removeprefix("gitdir: ")
        if re.match(r"^[A-Za-z]:[/\\]", gitdir):
            gitdir = subprocess.check_output(["wslpath", "-u", gitdir], text=True).strip()
        git.extend(["--git-dir", gitdir])
    return subprocess.check_output([*git, "show", f"{revision}:Cargo.lock"], cwd=REPO)


def verified_package(args):
    report = json.loads(args.verification.read_bytes())
    revision = args.source_revision
    if (report["target"] != "x86_64-unknown-linux-gnu"
            or report["expected_source_revision"] != revision
            or report["reported_build_commit"] not in (revision, revision[:12])):
        raise ValueError("release verification has another source commit or target")
    bundle_hash = file_sha(args.archive)
    if bundle_hash != report["archive_sha256"]:
        raise ValueError("archive does not match the release verification receipt")
    with tarfile.open(args.archive, "r:gz") as archive:
        members = archive.getnames()
        for binary, key in (("zword", "cli_sha256"), ("zword-mcp", "mcp_sha256")):
            paths = [name for name in members if Path(name).name == binary]
            if (len(paths) != 1 or archive_sha(archive, paths[0]) != report[key]
                    or file_sha(args.bin_dir / binary) != report[key]):
                raise ValueError(f"extracted {binary} differs from the verified release archive")
    lock = lock_at_revision(revision)
    return {
        "zword_commit": revision,
        "zword_lock_sha256": hashlib.sha256(lock).hexdigest(),
        "zword_archive_sha256": bundle_hash,
        "zword_executable_sha256": report["mcp_sha256"],
        "packaged_cli_sha256": report["cli_sha256"],
        "zword_verification_sha256": file_sha(args.verification),
    }


def peer_files(ghidra):
    root = ghidra.GHIDRA_ROOT
    ghidra_archive = root / "ghidra_12.2_PUBLIC_20261016.zip"
    jdk_archive = root / "OpenJDK25U-jdk_x64_linux_hotspot_25.0.5.1_2.tar.gz"
    if (file_sha(ghidra_archive) != ghidra.GHIDRA_ZIP_SHA256
            or file_sha(jdk_archive) != ghidra.JDK_SHA256):
        raise ValueError("stock Ghidra or Temurin archive differs from the pinned release")
    ghidra_rel = ghidra.GHIDRA_DIR
    jdk_rel = ghidra.JDK_DIR
    utility = f"{ghidra_rel}/Ghidra/Framework/Utility/lib/Utility.jar"
    native = f"{ghidra_rel}/Ghidra/Features/Decompiler/os/linux_x86_64/decompile"
    java, vm = (f"{jdk_rel}/{item}" for item in ("bin/java", "lib/server/libjvm.so"))
    installed = {path: file_sha(root / path) for path in (utility, native, java, vm)}
    with zipfile.ZipFile(ghidra_archive) as archive:
        if any(archive_sha(archive, item) != installed[item] for item in (utility, native)):
            raise ValueError("installed Ghidra runtime files differ from the pinned archive")
    with tarfile.open(jdk_archive, "r:gz") as archive:
        if any(archive_sha(archive, item.removeprefix("jdk/")) != installed[item]
               for item in (java, vm)):
            raise ValueError("installed Temurin runtime files differ from the pinned archive")
    return {
        "peer_archive_sha256": ghidra.GHIDRA_ZIP_SHA256,
        "peer_executable_sha256": installed[native],
        "jdk_archive_sha256": ghidra.JDK_SHA256,
        "peer_runtime_files_sha256": installed,
    }


def independent_oracle():
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUT_SHA:
        raise ValueError("authored C++ fixture differs from the frozen input")
    source = FIXTURE.with_name("hier.cpp")
    if "return a->describe(4) + a->speak();" not in source.read_text():
        raise ValueError("authored source no longer describes the frozen function")
    disassembly = subprocess.check_output(
        ["objdump", "-d", "--disassemble=_Z10use_animalPK6Animal", FIXTURE], text=True,
        env={**os.environ, "LC_ALL": "C"})
    rows = {int(addr, 16): (bytes.fromhex(data), text.strip()) for addr, data, text in
            re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2}[ \t]+)+)([^\n]+)$", disassembly)}
    # Independently bound the preferred VA to the file-backed x86-64 ELF span.
    program = subprocess.check_output(["readelf", "-lW", FIXTURE], text=True)
    segments = [(int(off, 16), int(virtual, 16), int(size, 16)) for off, virtual, size in
                re.findall(r"(?m)^\s*LOAD\s+(0x\w+)\s+(0x\w+)\s+0x\w+\s+(0x\w+)", program)]
    selected = [(off + ENTRY - virtual, virtual, size) for off, virtual, size in segments
                if virtual <= ENTRY < virtual + size]
    if len(selected) != 1 or rows.get(ENTRY) != (bytes.fromhex("f30f1efa"), "endbr64"):
        raise ValueError("entry bytes or ELF mapping differ from the frozen function")
    offset, virtual, size = selected[0]
    contiguous = sorted(rows)
    if (not contiguous or contiguous[0] != ENTRY or contiguous[-1] != 0x325A
            or any(addr + len(rows[addr][0]) != next_at
                   for addr, next_at in zip(contiguous, contiguous[1:]))
            or any(addr + len(data) > virtual + size
                   or data != raw[offset + addr - ENTRY:offset + addr - ENTRY + len(data)]
                   for addr, (data, _) in rows.items())
            or rows[0x3256][1] != "add    %ebp,%eax"):
        raise ValueError("selected instruction oracle differs from the original function")
    return {
        "input_sha256": INPUT_SHA, "source_sha256": file_sha(source),
        "address": ENTRY, "file_offset": offset, "witness_hex": raw[offset:offset + WITNESS_SIZE].hex(),
        "oracle_scope": ("Original entry instruction and a returned sum of two separately rendered "
                         "call results. Call targets, arguments, and C++ runtime behavior are outside this grade."),
        "instructions": {str(addr): {"bytes": data.hex(), "assembly": text}
                         for addr, (data, text) in sorted(rows.items())},
    }


def write(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def freeze(args, ghidra, score):
    root = args.output
    platform_info = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "--target", root],
                                            text=True).strip()
    if platform_info != "ext4" or CPU not in os.sched_getaffinity(0) or platform.machine() != "x86_64":
        raise ValueError("run on the native x86-64 WSL host with CPU 28 and ext4 scratch")
    oracle = independent_oracle()
    identities = verified_package(args) | peer_files(ghidra)
    for sub in ("input", "scripts", "tool"):
        (root / sub).mkdir(exist_ok=True)
    staged = root / "input" / FIXTURE.name
    if not staged.exists():
        shutil.copyfile(FIXTURE, staged)
    if file_sha(staged) != INPUT_SHA:
        raise ValueError("staged fixture differs from the frozen input")
    packaged_mcp = root / "tool" / "zword-mcp"
    if not packaged_mcp.exists():
        shutil.copy2(args.bin_dir / "zword-mcp", packaged_mcp)
    if file_sha(packaged_mcp) != identities["zword_executable_sha256"]:
        raise ValueError("staged Zword MCP differs from the frozen archive")
    scripts = REPLAY / "ghidra-compare" / "ghidra_scripts"
    if not (root / "scripts" / "ZwBench.java").exists():
        shutil.copyfile(scripts / "ZwBench.java", root / "scripts" / "ZwBench.java")
    if file_sha(root / "scripts" / "ZwBench.java") != file_sha(scripts / "ZwBench.java"):
        raise ValueError("staged ZwBench.java differs from the benchmark source")
    aux = root / "scripts" / "ZwEntryEvidence.java"
    if not aux.exists():
        aux.write_text(GHIDRA_ATTEST, encoding="utf-8")
    if aux.read_text(encoding="utf-8") != GHIDRA_ATTEST:
        raise ValueError("staged Ghidra evidence script differs from the driver")
    oracle_path = root / "oracle.json"
    if oracle_path.exists() and json.loads(oracle_path.read_bytes()) != oracle:
        raise ValueError("existing private oracle differs from frozen independent evidence")
    write(oracle_path, oracle)
    siblings = Path(f"/sys/devices/system/cpu/cpu{CPU}/topology/thread_siblings_list").read_text().strip()
    plan = identities | {
        "id": "hier-gcc-o2-use-animal-v1", "case": "Authored Linux C++ ELF use_animal at 0x3230",
        "workflow": "cold-transient-entry", "kind": "peer", "input_sha256": [INPUT_SHA],
        "host": platform.platform(), "cpu": f"logical CPU {CPU}; SMT siblings {siblings}",
        "filesystem": platform_info, "cache_state": "Warm input page cache; isolated offline sandbox",
        "concurrency": "One timed arm at a time; keep SMT sibling idle throughout",
        "process_state": "Fresh stdio MCP server/store or fresh headless JVM/project/home per arm",
        "timer": "Common ghidra_adapter.measured wall via perf_counter from command spawn through exit; CPU via wait4",
        "deliverable": DELIVERABLE, "oracle": "oracle.json and scoped returned-addition checker",
        "oracle_sha256": file_sha(oracle_path),
        "zword_toolchain_and_features": args.build_details,
        "zword_route": "Packaged zword-mcp, preview_native_function at 0x3230 via stdio MCP; fresh transient capture",
        "peer_name": "Ghidra", "peer_version": "12.2 PUBLIC with Temurin 25.0.5.1+2",
        "peer_access_evidence": f"Locally installed stock distribution archive {ghidra.GHIDRA_URL}",
        "peer_route": "Stock headless JVM, -import -noanalysis -readOnly, ZwBench one at 0x103230 and ZwEntryEvidence",
        "verify_offline_reopen": False, "rss_comparable": True,
        "graph_comparable": False,
        "graph_incomparability_reason": (
            "The stock transient Ghidra route returned decompiled C but no comparable graph "
            "inventory or indirect-call resolution status; Zword reports its graph state explicitly"
        ),
        "rss_scope_reason": "Both use adapter peak sampled tool-process-tree RSS, bounded below by GNU time maximum single-process RSS",
        "order": ["zword" if pair % 2 else "peer" for pair in range(1, PAIRS + 1)],
        "runner_sha256": file_sha(Path(__file__)),
        "ghidra_adapter_sha256": file_sha(Path(ghidra.__file__)),
        "zwbench_sha256": file_sha(root / "scripts" / "ZwBench.java"),
        "peer_evidence_script_sha256": file_sha(aux),
    }
    score.check_plan(plan)
    path = root / "plan.json"
    if path.exists() and json.loads(path.read_bytes()) != plan:
        raise ValueError("run conditions differ from the frozen plan; use a fresh output directory")
    write(path, plan)
    return plan, oracle


def preview_worker():
    sys.path.insert(0, "/mcp-client")
    from mcpclient import Mcp

    server = Mcp(["/zword-mcp", "--tools", "preview_native_function", "--import-root", "/corpus",
                  "--store", "/out/store"], stderr_path="/out/server.stderr")
    try:
        reply = server.request("tools/call", {"name": "preview_native_function", "arguments": {
            "path": FIXTURE.name, "address": hex(ENTRY),
        }}, timeout=90)
    finally:
        server.close()
    print(json.dumps(reply))
    return os.waitstatus_to_exitcode(server.proc.returncode)


def outside_groups(expression):
    groups = []
    for position, char in enumerate(expression):
        if not groups:
            yield position, char
        if char in "([":
            groups.append(char)
        elif char in ")]":
            if not groups or groups.pop() != {")": "(", "]": "["}[char]:
                raise ValueError("unbalanced pseudocode expression")
    if groups:
        raise ValueError("unbalanced pseudocode expression")


def add_calls(left, right):
    if type(left) is object and type(right) is object and left is not right:
        return left, right
    return None


def rendered_value(expression, known):
    expression = expression.strip()
    top = list(outside_groups(expression))
    while top and top[0][1] == "(":
        end = top[1][0] if len(top) > 1 else len(expression)
        head, tail = expression[:end].rstrip(), expression[end:].strip()
        if tail and not re.fullmatch(SCALAR_CAST, head[1:-1].strip()):
            break
        expression = tail or head[1:-1].strip()
        top = list(outside_groups(expression))
    plus = [position for position, char in top if char == "+"]
    if len(plus) == 1:
        at = plus[0]
        return add_calls(rendered_value(expression[:at], known), rendered_value(expression[at + 1:], known))
    if re.fullmatch(IDENTIFIER, expression):
        return known.get(expression)
    if top and top[-1][1] == "(" and expression.endswith(")"):
        callee = expression[:top[-1][0]].strip()
        if (re.fullmatch(rf"{IDENTIFIER}(?:::{IDENTIFIER})*", callee)
                or re.fullmatch(r"\(\s*\*.*\)", callee, flags=re.S)):
            return object()
    return None


def returned_addition(text):
    """Grade a straight-line returned sum with two distinct call definitions."""
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    _, opening, tail = text.partition("{")
    body, closing, _ = tail.rpartition("}")
    if not opening or not closing or any(char in body for char in "{}\"'"):
        return False
    if re.search(r"\b(?:if|else|for|while|do|switch|case|goto|break|continue)\b", body):
        return False
    known = {}
    statements = [statement.strip() for statement in body.split(";") if statement.strip()]
    for index, statement in enumerate(statements):
        ret = re.fullmatch(r"return\s+(.+)", statement, flags=re.S)
        if ret:
            return index == len(statements) - 1 and isinstance(rendered_value(ret[1], known), tuple)
        assignment = re.fullmatch(rf"(?:{IDENTIFIER}\s+)*({IDENTIFIER})\s*(\+?=)\s*(.+)", statement, flags=re.S)
        if assignment:
            name, operator, expression = assignment.groups()
            value = rendered_value(expression, known)
            known[name] = add_calls(known.get(name), value) if operator == "+=" else value
        elif not re.fullmatch(rf"(?:{IDENTIFIER}[\s*]+)+{IDENTIFIER}", statement):
            return False
    return False


def address(value):
    return int(value, 0) if isinstance(value, str) else value


def qualify(arm, target, oracle):
    evidence = bytes.fromhex(oracle["witness_hex"])
    if arm == "zword":
        raw = json.loads((target / "stdout.txt").read_bytes())
        reply = raw.get("structuredContent") or json.loads(raw["content"][0]["text"])
        if (raw.get("isError") or reply["artifact_sha256"] != INPUT_SHA
                or reply["storage"] != "transient" or reply["analysis_scope"] != "native_requested_address"
                or address(reply["requested_address"]) != ENTRY or reply["output_truncated"]
                or reply["status"] not in ("complete", "partial")
                or any(path.is_file() for path in (target / "store").rglob("*"))):
            raise ValueError("Zword did not return the frozen transient deliverable")
        text = "\n".join(row["text"] for row in reply["lines"])
        observations = [(address(row["address"]), address(row["file_offset"]), row["size"],
                         row["source_index"], base64.b64decode(row["data_base64"], validate=True))
                        for row in reply["observed"]]
        original = FIXTURE.read_bytes()
        if ((ENTRY, oracle["file_offset"], WITNESS_SIZE, 0, evidence) not in observations
                or any(index != 0 or size != len(data) or offset != oracle["file_offset"] + at - ENTRY
                       or offset < 0 or original[offset:offset + size] != data
                       for at, offset, size, index, data in observations)):
            raise ValueError("Zword's original-byte witness is missing or inconsistent")
        output_bytes = (target / "stdout.txt").stat().st_size
        stage_status = {key: reply.get(key) for key in ("status", "graph_status", "decompilation_status")}
        if any(value not in ("complete", "partial") for value in stage_status.values()):
            raise ValueError("Zword did not report a supported graph and decompilation state")
        is_partial = "partial" in stage_status.values()
        graph_state = reply["graph_status"]
    else:
        decoded = target / "results" / "one.json"
        witness = target / "results" / "witness.json"
        result = json.loads(decoded.read_bytes())["result"]
        if result["status"] != "ok":
            raise ValueError("Ghidra did not return the frozen selected function")
        text = result["c"]
        if json.loads(witness.read_bytes()) != {"address": ENTRY + PIE_BASE, "image_base": PIE_BASE,
                                               "file_offset": oracle["file_offset"], "bytes": evidence.hex()}:
            raise ValueError("Ghidra's original-byte witness or load address differs")
        output_bytes = decoded.stat().st_size + witness.stat().st_size
        stage_status = {
            "status": result["status"],
            "listing_instructions": result["instructions"],
            "listing_body_bytes": result["body_bytes"],
            "graph_status": "unknown",
        }
        is_partial = None
        graph_state = "unknown"
    if not returned_addition(text):
        raise ValueError("the rendered pseudocode does not establish a returned sum of two call results")
    return {"output_bytes": output_bytes, "oracle_pass": True, "deliverable": DELIVERABLE,
            "engine_status": stage_status,
            "quality": {"semantic_correct": 1, "complete": int(is_partial is False),
                        "false_positive": 0, "partial": int(is_partial is True),
                        "false_behavior": 0, "false_bytes": 0, "graph_state": graph_state}}


def measure(arm, root, target, oracle, ghidra):
    target.mkdir(parents=True)
    if arm == "zword":
        run = ghidra.measured(["/usr/bin/python3", "-IB", "/runner.py", "--preview-worker"],
                              target, ro=[(root / "tool" / "zword-mcp", "/zword-mcp"),
                                          (Path(__file__), "/runner.py"),
                                          (REPLAY / "borer-compare", "/mcp-client")], timeout=120)
    else:
        engine = ghidra.Ghidra(target, root / "scripts", heap="4G")
        address = hex(ENTRY + PIE_BASE)
        run = engine.headless("entry", ["-import", f"/corpus/{FIXTURE.name}", "-noanalysis", "-readOnly",
                                       *engine.script("one", address, "/out/results/one.json"),
                                       "-postScript", "ZwEntryEvidence.java", address, str(WITNESS_SIZE),
                                       "/out/results/witness.json"], short=True, timeout=120)
    (target / "stdout.txt").write_text(run["stdout"], encoding="utf-8")
    (target / "stderr.txt").write_text(run["stderr"], encoding="utf-8")
    evidence_paths = [target / "stdout.txt", target / "stderr.txt", *sorted(target.glob("results/*.json"))]
    if (target / "server.stderr").is_file():
        evidence_paths.append(target / "server.stderr")
    evidence = {"metrics": ghidra.slim(run),
                "sha256": {str(path.relative_to(target)): file_sha(path) for path in evidence_paths}}
    result = {"seconds": run["wall_s"], "cpu_seconds": run["cpu_s"],
              "peak_rss_bytes": 1024 * run["peak_rss_kib"]}
    try:
        if run["timed_out"]:
            raise TimeoutError("shared measurement deadline expired")
        if run["exit_code"] or result["cpu_seconds"] is None or not result["peak_rss_bytes"]:
            raise ValueError("tool process or process-tree measurements failed")
        result.update(qualify(arm, target, oracle), status="qualified")
    except (OSError, TypeError, ValueError, KeyError, IndexError) as failure:
        result.update(status="timeout" if run["timed_out"] else "failed", detail=str(failure))
    write(target / "evidence.json", evidence | {"grade": result})
    return result | {"evidence_sha256": file_sha(target / "evidence.json")}


def run_pairs(root, plan, oracle, ghidra, score):
    attempts = root / "attempts.jsonl"
    if attempts.exists():
        raise ValueError("this run already has recorded attempts; retain them and use fresh output")
    os.environ["BENCH_CORPUS"] = str(root / "input")
    ghidra.CPU = str(CPU)
    receipt = {"plan_sha256": file_sha(root / "plan.json"),
               "identities": {key: plan[key] for key in ("zword_commit", "input_sha256", *score.IDENTITY_FIELDS)},
               "pairs": []}
    (root / "input" / FIXTURE.name).read_bytes()
    with attempts.open("x", encoding="utf-8") as stream:
        def record(event):
            stream.write(json.dumps(event) + "\n")
            stream.flush()
            receipt["attempt_log_sha256"] = file_sha(attempts)
            write(root / "receipt.json", receipt)

        for index, first in enumerate(plan["order"], 1):
            pair = {"index": index, "first": first}
            receipt["pairs"].append(pair)
            for arm in (first, "peer" if first == "zword" else "zword"):
                target = root / f"pair-{index:02d}" / arm
                record({"pair": index, "arm": arm, "event": "started"})
                pair[arm] = measure(arm, root, target, oracle, ghidra)
                trial = {"pair": index, "arm": arm, "event": "recorded", **pair[arm]}
                record(trial)
                print(json.dumps(trial), flush=True)
    loaded = json.loads((root / "receipt.json").read_bytes(), parse_float=Decimal)
    summary = score.score(plan, receipt["plan_sha256"], loaded)
    if summary.get("completed_pairs") == PAIRS:
        summary["median_cpu_seconds"] = {arm: statistics.median(pair[arm]["cpu_seconds"]
                                                               for pair in loaded["pairs"])
                                         for arm in ("zword", "peer")}
    write(root / "score.json", summary)
    return 0 if summary["status"] == "pass" else 1


def main():
    if sys.argv[1:] == ["--preview-worker"]:
        return preview_worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--bin-dir", type=Path, required=True, help="extracted verified archive directory")
    parser.add_argument("--verification", type=Path, required=True, help="release archive verification JSON")
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--build-details", required=True, help="exact compiler, Cargo profile, PGO and features")
    parser.add_argument("--output", type=Path, required=True, help="private ext4 scratch directory")
    parser.add_argument("--run", action="store_true", help="actually run 40 pairs; default only freezes the plan")
    args = parser.parse_args()
    args.bin_dir = args.bin_dir.resolve()
    args.output = args.output.resolve()
    try:
        if not re.fullmatch(r"[0-9a-f]{40}", args.source_revision):
            raise ValueError("provide the full lowercase source commit")
        sys.path[:0] = [str(REPLAY / "ghidra-compare"), str(HERE.parent)]
        import ghidra_adapter
        import score

        os.umask(0o077)
        args.output.mkdir(parents=True, exist_ok=True)
        plan, oracle = freeze(args, ghidra_adapter, score)
        if args.run:
            return run_pairs(args.output, plan, oracle, ghidra_adapter, score)
        print(json.dumps({"plan": str(args.output / "plan.json"), "pairs": PAIRS, "state": "frozen"}))
        return 0
    except (OSError, TypeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Cannot qualify cell: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
