"""One isolated request. Python owns syntax facts, discovery, and the native planning contract."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream/src"))
from nanolize import capabilities
from nanolize.repository import collect_snapshot, note_lines


def facts(path, scope, discover):
    snap = collect_snapshot(path, scope)
    evidence = None
    if discover:
        # Reuse the same immutable snapshot for the two views within this one-shot process.
        def same_snapshot(requested):
            if requested != path or scope != ".":
                raise ValueError("Discovery must cover this whole repository")
            return snap
        capabilities.collect_snapshot = same_snapshot
        try:
            evidence = capabilities.discover_capabilities(path)
        finally:
            capabilities.collect_snapshot = collect_snapshot
    rows = []
    for name, entry in snap["files"].items():
        syntax = snap["analysis"].get(name)
        row = dict(path=name, quoted=repr(name), source=entry["kind"] == "source",
                   lines=entry.get("lines", 0), extension=Path(name).suffix.lower() or "(none)")
        if syntax is not None:
            row["imports"] = syntax["imports"]
            row["functions"] = syntax["functions"]
        rows.append(row)
    meta = {k: snap[k] for k in ("root","scope","complete","warnings","git_head","unmeasured")}
    meta["notes"] = note_lines(snap)
    return {"snapshot": {**meta, "files":rows}, "discovery":evidence}


def request(obj):
    path = obj["path"]
    if obj["action"] == "plan":
        from nanolize.viewer import _human_payload, render_page
        plan = capabilities.plan_capabilities(path, obj["manifest"], scope_preset="all")
        return {"html":render_page(plan["name"], _human_payload({"plan":plan,"verification":None}))}
    return facts(path, obj.get("scope","."), obj["action"] == "scan")


if __name__ == "__main__":
    try:
        result = request(json.load(sys.stdin))
        json.dump(result, sys.stdout, allow_nan=False, separators=(",",":"))
    except Exception as exc:
        print(str(exc) or type(exc).__name__, file=sys.stderr)
        raise SystemExit(1) from None
