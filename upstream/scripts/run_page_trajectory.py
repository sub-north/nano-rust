#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The run page replaying real runs, rebuilt from the runs' trajectories.

A trajectory is a Markdown file somebody made from a run's own records: a table of every event and
every operation of the run's jobs with their times, every controller round, every model session,
every author call, every comparison, and (where the run had one) the host agent's session with its
progress reports. ``build`` reads those tables and makes, for each moment something of the run began
or ended, the view its run page would have answered /api/run with: the journal, the public record
and the progress the job had by then, as far as the trajectory tells them, from which the page's own
model makes what it draws (run_dashboard.stage_model, run_flow.build, run_flow.draft_flow), as
scripts/run_page_cases.py does from timelines written by hand. The page that plays them is the run
page itself with the player of scripts/run_page_demo.py.

No frame is a recording of what a page served, and each scenario says so. What a trajectory does
not hold is not shown: the capability tree and the checks of each capability (the function graph
lists the leaves the trajectory names, under the project, and says that it is a part), how far a
comparison's checks are, a job's limits, and the records a job keeps of its freeze beyond what its
events and its design's table say.

usage: run_page_trajectory.py build [--output PAGE.html] TRAJECTORY.md [TRAJECTORY.md ...]"""
import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

MAINLINE, CONTROLLER = "strategy:fixed", "strategy:controller"
MAX_MOMENTS = 200  # frames of one run: enough to follow it, and a page of a megabyte, not of ten
# A job's phase while one of its tools runs, where a trajectory's events name none (job_tools' own names).
PHASES = {"create_workspace": "preparing", "prepare_environment": "preparing", "capture_baseline": "baseline",
          "design_leaf_tests": "baseline", "seal_contract": "baseline", "run_agent": "refactoring",
          "run_parallel_agents": "workspace_agents", "save_candidate": "refactoring", "restore_candidate": "restoring",
          "import_draft": "refactoring", "finish_draft": "refactoring", "compare_behavior": "verifying",
          "check_installation": "installing", "compare_performance": "performance", "deliver": "publishing"}
# The status a job's record has after an event of this phase; every other phase is of a job at work.
STATUSES = {"queued": "queued", "paused": "paused", "cancelled": "cancelled", "failed": "failed", "draft_ready": "draft_ready",
            "completed": "succeeded", "succeeded": "succeeded", "completed_with_gaps": "completed_with_gaps",
            "delivered_with_failures": "delivered_with_failures"}
ENDED = {"succeeded", "completed_with_gaps", "delivered_with_failures", "failed", "cancelled", "draft_ready"}
UNRUN = {"not_triggered", "blocked", "invalid", "skipped"}  # an operation row of a call that never ran
HEX = "0123456789abcdef"
CASES = "…"  # the file of a test case whose file a trajectory does not name


# ------------------------------------------------------------------ reading a trajectory
def tables(text):
    """Every table of the document: (its header's cells, its rows as dicts by header, the line its header is on)."""
    lines, found, position = text.splitlines(), [], 0
    while position < len(lines) - 1:
        line = lines[position]
        if line.startswith("| ") and lines[position + 1].startswith("| ---"):
            header = [cell.strip() for cell in line.strip()[1:-1].split("|")]
            rows, at, position = [], position, position + 2
            while position < len(lines) and lines[position].startswith("|"):
                # The last column holds free text, which may hold the separator itself.
                cells = [cell.strip() for cell in lines[position].strip()[1:].rstrip("|").split(" | ", len(header) - 1)]
                if len(cells) == len(header):
                    rows.append(dict(zip(header, cells)))
                position += 1
            found.append((header, rows, at))
        else:
            position += 1
    return found


def clock(cell):
    """The seconds of the day a cell's time says (HH:MM:SS, with or without a date before it), or None."""
    match = re.search(r"(\d\d):(\d\d):(\d\d)", cell or "")
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + int(match.group(3)) if match else None


def number(cell, default=None):
    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", cell or "")
    return float(match.group(0).replace(",", "")) if match else default


def _event(text):
    """An event's code, phase and message: ``code`` and [phase] stand before the message where the job gave them."""
    match = re.match(r"(?:`([a-z_]+)` )?(?:\[([a-z_]+)\] )?(.*)", text, re.S)
    return {"code": match.group(1), "phase": match.group(2), "message": match.group(3).strip()}


def _operation(text):
    """An operation row: the tool, how it ended, how long it took (None: it never ran), the candidate it ran on,
    who started it, and the error it ended with."""
    match = re.match(r"`([a-z_]+)` → ([a-z_]+)（([^）]*)）(.*)", text, re.S)
    if not match:
        return None
    tool, outcome, took, rest = match.groups()
    seconds = number(took) if "秒" in took else None
    candidate = re.search(r"候选 (candidate-\d+)", rest)
    caller = re.search(r"由 (strategy:[a-z]+|owner) 发起", rest)
    error = re.search(r"：`(\w+)`", rest)
    chosen = re.search(r"第 (\d+) 轮的第 (\d+) 个调用", rest)  # a trajectory that names each call's place in its round
    return {"tool": tool, "outcome": outcome, "seconds": seconds, "candidate": candidate.group(1) if candidate else None,
            "caller": caller.group(1) if caller else None, "error": error.group(1) if error else None,
            "chosen": (int(chosen.group(1)), int(chosen.group(2)) - 1) if chosen else None}


def _round(text):
    """A controller round's row: its number, how it ended, how long it took and the tools of the calls it chose."""
    match = re.match(r"第 (\d+) 轮（([a-z_]+)，([\d.]+) 秒，(\d+) 个调用：([^）]*)）", text)
    if not match:
        return None
    return {"round": int(match.group(1)), "outcome": match.group(2), "seconds": float(match.group(3)),
            "tools": re.findall(r"`([a-z_]+)`", match.group(5))}


def read(path):
    """The trajectory at ``path`` as what a replay is made from (see build). Times are seconds after the run's
    origin, the moment its first row counts its minutes from."""
    text = Path(path).read_text(encoding="utf-8")
    found = tables(text)
    by_header = lambda *names: next((rows for header, rows, _ in found if header[:len(names)] == list(names)), [])
    timeline = by_header("时间", "第几分钟", "作业", "类型", "内容")
    hosted = by_header("时间", "第几分钟", "类型", "内容")
    if not timeline:
        raise ValueError("%s has no table of its jobs' events and operations" % path)
    # The origin's time of day: a little before what the earliest rows say, whose minutes are rounded.
    origin = min(clock(row["时间"]) - number(row["第几分钟"]) * 60 for row in [*timeline[:5], *hosted[:5]]) - 6

    def at(time, minute):
        late = (clock(time) - origin) % 86400
        return late + 86400 * max(0, round((number(minute) * 60 - late) / 86400))

    head = text[:6000]
    date = re.search(r"(20\d\d)-(\d\d)-(\d\d) \d\d:\d\d", head) or re.search(r"(20\d\d)-(\d\d)-(\d\d)", head)
    zone = timezone(timedelta(hours=8)) if "PST" in head else timezone.utc  # the makers' PST is UTC+8 (make_trajectory)
    last = max(at(row["时间"], row["第几分钟"]) for row in timeline)
    day = datetime(int(date.group(1)), int(date.group(2)), int(date.group(3)), tzinfo=zone) if date else datetime(2026, 1, 1, tzinfo=zone)
    # The date the document names is the day of its last row where it names one export (a run of several days).
    start = day - timedelta(days=int((origin + last) // 86400) if "为止" in head else 0) + timedelta(seconds=origin)
    # What the document says of the run in tables of two columns (its settings and state; its design's counts).
    info = {row[header[0]]: row[header[1]] for header, rows, _ in found if len(header) == 2 and header[0] == "项目" for row in rows}

    jobs = {}
    for row in timeline:
        label = row["作业"]
        job = jobs.setdefault(label, {"label": label, "role": "draft" if label.startswith("草稿") else "main",
                                      "pair": label.lstrip("主草稿"), "items": []})
        t, kind, said = at(row["时间"], row["第几分钟"]), row["类型"], row["内容"]
        item = ({"kind": "event", **_event(said)} if kind == "事件" else {"kind": "op", **(_operation(said) or {})} if kind == "操作"
                else {"kind": "round", **(_round(said) or {})} if kind == "controller" else None)
        if item and len(item) > 1:
            job["items"].append({"t": t, **item})
    ids = re.findall(r"\b[0-9a-f]{32}\b", text)
    named = dict(re.findall(r"(主[①-⑨]?|草稿[①-⑨]?)作业 `([0-9a-f]{8})`", " ".join(info.values())))
    # How each job stood when the trajectory was made, where its table of settings says it beside the job's id.
    stood = dict(re.findall(r"(主[①-⑨]?|草稿[①-⑨]?)作业 `[0-9a-f]{8}`（([a-z_]+)）", " ".join(info.values())))
    for position, (label, job) in enumerate(jobs.items()):
        short = named.get(label)
        job["id"] = next((value for value in ids if short and value.startswith(short)), (short or HEX[position + 1] * 8).ljust(32, "0"))
        phases = [item["phase"] for item in job["items"] if item["kind"] == "event" and item.get("phase")]
        stated = re.search(r"`([a-z_]+)`", info.get("结束状态", ""))
        # A job's last phase says that it ended, not always how (a delivery with gaps ends in the phase completed):
        # what the document states of the job comes first.
        job["final"] = (stood.get(label) if stood.get(label) in ENDED | {"paused"} else None) or (
            stated.group(1) if stated and job["role"] == "main" and stated.group(1) in ENDED else None) or (
            STATUSES.get(phases[-1]) if phases else None) or ("draft_ready" if job["role"] == "draft" else None)
        if stood.get(label) == "running":
            job["final"] = None
        job["phased"] = bool(phases)

    def spans(rows, end=None):
        out = []
        for row in rows:
            if clock(row.get("开始")) is None:
                continue
            begun = at(row["开始"], row["第几分钟"])
            ended = begun + (clock(row["结束"]) - clock(row["开始"])) % 86400 if end and clock(row.get(end)) is not None else None
            out.append((begun, ended, row))
        return out

    sessions = [{"start": begun, "end": ended, "job": row["作业"], "role": row["角色"], "place": row["位置"],
                 "tokens": int(number(row.get("输入 token（含缓存）"), 0) + number(row.get("输出 token"), 0))}
                for begun, ended, row in spans(by_header("开始", "结束", "第几分钟", "作业", "角色", "位置"), "结束")]
    authors = []
    for begun, _, row in spans(by_header("开始", "第几分钟", "作业", "做什么", "范围或叶子")):
        took = number(row.get("分钟"))
        changed = re.match(r"\+(\d+) / 改 (\d+) / 删 (\d+)", row.get("文件（加 / 改 / 删）", ""))
        authors.append({"start": begun, "end": begun + took * 60 if took is not None else None, "job": row["作业"], "what": row["做什么"],
                        "about": row["范围或叶子"], "candidate": (re.search(r"candidate-\d+", row.get("候选", "")) or [None])[0],
                        "changes": dict(zip(("added", "modified", "removed"), map(int, changed.groups()))) if changed else None})
    compared = next((rows for header, rows, _ in found if header[:2] == ["开始", "第几分钟"] and {"范围", "候选", "结果"} <= set(header)), [])
    compares = [{"start": begun, "end": begun + (number(row.get("分钟"), 0) * 60), "job": row.get("作业") or next(iter(jobs)),
                 "record": (re.search(r"verification-\d+", row.get("记录", "")) or [None])[0],
                 "scope": "targeted" if "针对" in row["范围"] else "full", "candidate": row["候选"].strip("`"), "result": row["结果"].strip("`"),
                 "failed": int(number(row.get("失败的检查"), 0)), "unrun": int(number(row.get("没有运行的检查"), 0))}
                for begun, _, row in spans(compared)]
    # The checks a comparison found failing, each with the leaves it is a check of and the test cases whose result
    # changed: a table under the line that names the comparison's record (and, in a run of several jobs, its job).
    quoted = lambda cell: re.findall(r"`([^`]+)`", cell or "")
    lines, failures = text.splitlines(), {}
    for header, rows, where in found:
        if header[:2] != ["检查", "叶子"]:
            continue
        said = " ".join(lines[max(0, where - 3):where])
        record, whose = re.findall(r"`(verification-\d+)`", said), re.search(r"(主[①-⑨]?|草稿[①-⑨]?)作业", said)
        if record:
            failures[(whose.group(1) if whose else next(iter(jobs)), record[-1])] = [
                {"check": quoted(row["检查"])[0], "leaves": _named(row["叶子"]), "cases": quoted(row.get("结果变了的用例"))}
                for row in rows if quoted(row["检查"])]
    leaves = [{"id": row["叶子"].strip("`"), "tests": int(number(row.get("通过的测试文件"), 0)), "pinned": int(number(row.get("固定测试"), 0)),
               "rejected": sum(int(value) for value in re.findall(r" (\d+)", " " + row.get("被拒的测试（按原因）", "")))}
              for row in by_header("叶子", "通过的测试文件")]
    reports = []
    for row in hosted:
        call = re.match(r"`(?:[\w.-]+:)?record_run_progress` (\{.*)", row["内容"])
        if row["类型"] == "调用" and call:
            reports.append((at(row["时间"], row["第几分钟"]), _report(call.group(1))))
    checks = [int(value) for value in re.findall(r"\d+", info.get("各次基线的检查数", ""))]
    whole = re.search(r"完整对比 (\d+) 条检查", " ".join(info.values()))
    kept = re.search(r"留下 (\d+) 条检查", info.get("实验", ""))
    ended = re.findall(r"`([a-z_]+)`", info.get("结束状态", ""))
    size = [number(value) for value in re.findall(r"[\d,]+(?:\.\d+)?", info.get("体积", ""))]
    lost = re.search(r"(?:没能验证的原测试函数|没法验证) (\d+)", info.get("原测试的迁移", ""))
    delivered = {"gaps": ended[1:], "unverified": int(lost.group(1)) if lost else None,
                 "size": {"baseline_tokens": int(size[0]), "total_tokens": int(size[1]), "retained_percent": size[2]} if len(size) >= 3 else None}
    return {"source": Path(path).name, "title": text.splitlines()[0].lstrip("# ").strip(), "start": start, "last": last, "info": info,
            "delivered": delivered,
            "jobs": jobs, "sessions": sessions, "authors": authors, "compares": compares, "leaves": leaves, "reports": reports,
            "failures": failures,
            "hosted": bool(hosted), "parallel": "parallel=on" in info.get("选项", "") or "parallel on" in info.get("nanolize 代码", ""),
            "retained": int(kept.group(1)) if kept else None,
            "checks": int(whole.group(1)) if whole else max(checks, default=0) or (int(kept.group(1)) if kept else None)}


def _report(raw):
    """A progress report of the host agent as its call gave it (stage, status, summary, steps, metrics). A long
    call is cut short in a trajectory: what can still be read of it is its stage, its status and its steps."""
    try:
        return json.loads(raw)
    except ValueError:
        pass
    field = lambda name: (re.search(r'"%s": "([^"]*)"' % name, raw) or [None, None])[1]
    steps = [{"id": step, "status": status} for step, status in re.findall(r'\{"id": "(\w+)", "status": "(\w+)"', raw)]
    return {"stage": field("stage"), "status": field("status"), **({"steps": steps} if steps else {})}


# ------------------------------------------------------------------ a job at a moment
def _course(run, job):
    """A job's operations with what each is given by the other tables: when it ended, whose call it was (a
    round's, by its place among the round's calls; a step of the mainline a round delegated; the mainline's),
    the sessions that worked inside it, the candidate it made and what a comparison found."""
    label, items = job["label"], job["items"]
    ops, rounds, queue, current, follow = [], [], [], None, 0
    # Whose call an operation was: a trajectory says it by the call's place in its round, or by who started it.
    placed = any(item.get("chosen") for item in items if item["kind"] == "op")
    for item in items:
        if item["kind"] == "round":
            rounds.append(item)
            queue, current, follow = list(enumerate(item["tools"])), item["round"], 0
            continue
        if item["kind"] != "op":
            continue
        ran = item["outcome"] not in UNRUN and item["seconds"] is not None
        op = {"tool": item["tool"], "start": item["t"], "end": item["t"] + (item["seconds"] or 0) if (ran or item["outcome"] in UNRUN) else None,
              "outcome": item["outcome"], "status": ("ok" if ran and item["outcome"] not in {"error", "stopped"} else item["outcome"]),
              "caller": item["caller"] or (CONTROLLER if current is not None and not placed else MAINLINE), "on": item["candidate"],
              "ref": None, "made": None, "sessions": [], "params": {}, "result": {}}
        if item["outcome"] == "running":
            op["end"], op["status"] = None, "running"
        if item.get("chosen"):
            op["caller"], op["ref"] = CONTROLLER, {"round": item["chosen"][0], "index": item["chosen"][1]}
        elif op["caller"] == CONTROLLER and current is not None:
            # The round's calls come in the order it chose them; what follows them is the mainline's, delegated.
            place = next((index for index, (_, tool) in enumerate(queue) if tool == op["tool"]), None)
            if place is not None:
                op["ref"] = {"round": current, "index": queue[place][0]}
                del queue[:place + 1]
            else:
                follow += 1
                op["ref"] = {"round": current, "index": len(rounds[-1]["tools"]) + follow - 1, "follow": follow}
        ops.append(op)
    if job["final"] not in ENDED and rounds and queue and all(item["kind"] != "op" or item["t"] <= rounds[-1]["t"] for item in items[-1:]):
        # A row is a call that ended. The call that still ran when the trajectory was made has none: where the
        # newest round chose more calls than have rows, the next of them runs since the round was applied.
        index, tool = queue[0]
        ops.append({"tool": tool, "start": rounds[-1]["t"], "end": None, "outcome": "running", "status": "running", "caller": CONTROLLER,
                    "on": None, "ref": {"round": current, "index": index}, "made": None, "sessions": [], "params": {}, "result": {}})
    known = {_slug(leaf["id"]): leaf["id"] for leaf in run["leaves"]}
    for op in ops:
        until = op["end"] if op["end"] is not None else run["last"] + 1
        inside = lambda begun: op["start"] - 2 <= begun <= until
        if op["tool"] == "design_leaf_tests":
            for session in run["sessions"]:
                where = re.match(r"design/(?:call-\d+/)?round-(\d+)/([\w.-]+?)(?:-b(\d+))?$", session["place"])
                if session["job"] == label and where and inside(session["start"]):
                    op["sessions"].append({"leaf": _leaf(where.group(2), known), "round": int(where.group(1)),
                                           "batch": int(where.group(3) or 1), "start": session["start"], "end": session["end"]})
            op["reviews"] = [(session["start"], session["end"]) for session in run["sessions"]
                             if session["job"] == label and "评审" in session["role"] and inside(session["start"])]
        if op["tool"] in {"run_parallel_agents", "run_agent"}:
            mine = [row for row in run["authors"] if row["job"] == label and inside(row["start"])]
            if op["tool"] == "run_parallel_agents":
                requests = [row for row in mine if "的请求" in row["what"]]
                merged = next((row for row in mine if "并行组整体" in row["what"]), None)
                kind = "speculate" if any("speculate" in row["what"] for row in requests) else "split"
                role = "implement" if not requests or "第一版" in requests[0]["what"] else "repair"
                op["sessions"] = [{"scope": row["about"] if re.fullmatch(r"scope-\d+", row["about"]) else None,
                                   "capabilities": [] if re.fullmatch(r"scope-\d+", row["about"]) else _named(row["about"]),
                                   "role": role, "start": row["start"], "end": row["end"], "candidate": row["candidate"],
                                   "changes": row["changes"]} for row in requests]
                op["made"] = merged["candidate"] if merged else None
                if not requests:
                    # A group that still ran has no row in the table of author calls: its sessions are those the
                    # table of model sessions has by then, and its event says how many it has in all.
                    role = "repair" if any(other["tool"] == "compare_behavior" for other in ops[:ops.index(op)]) else "implement"
                    op["sessions"] = [{"scope": None, "capabilities": [], "role": role, "start": session["start"], "end": session["end"],
                                       "candidate": None, "changes": None} for session in run["sessions"]
                                      if session["job"] == label and "implementation-workspaces/" in session["place"] and inside(session["start"])]
                    told = next((re.search(r"of (\d+) author sessions", item["message"]) for item in items if item["kind"] == "event"
                                 and item["t"] >= op["start"] and "author sessions" in item["message"]), None)
                    kind = "split"
                    op["params"] = {"group": kind, "requests": [{"role": role}] * max(len(op["sessions"]), int(told.group(1)) if told else 0)}
                else:
                    op["params"] = {"group": kind, "requests": [{"role": role, **({"scope": entry["scope"]} if entry["scope"] else {})}
                                                                for entry in op["sessions"]]}
                op["result"] = {"group": kind, "role": role, "mode": "initial" if role == "implement" else "behavior_repair"}
            else:
                row = next((row for row in mine if "的请求" not in row["what"] and "并行组整体" not in row["what"]), None)
                role = "implement" if row is None or "第一版" in row["what"] else "repair"
                scope = row["about"] if row and re.fullmatch(r"scope-\d+", row["about"]) else None
                op["writes"] = [] if row is None or scope else _named(row["about"])
                op["params"] = {"role": role, **({"scope": scope} if scope else {}),
                                **({"capabilities": op["writes"]} if op["writes"] else {})}
                op["result"] = {"mode": "initial" if role == "implement" else "behavior_repair", "exit_code": 0} if op["end"] is not None else {}
        if op["tool"] == "compare_behavior":
            found = next((row for row in run["compares"] if row["job"] == label and abs(row["start"] - op["start"]) <= 5), None)
            if found:
                op["compared"] = found
                op["params"] = {"scope": found["scope"]} if found["scope"] == "targeted" else {}
                op["result"] = {"scope": found["scope"], "failed_checks_total": found["failed"], "unverified_checks": found["unrun"]}
        if op["tool"] in {"save_candidate", "import_draft", "restore_candidate"} and op["end"] is not None:
            said = next((re.search(r"candidate-\d+", item["message"]) for item in items if item["kind"] == "event"
                         and op["start"] <= item["t"] <= op["end"] + 5 and item.get("code") in {"candidate_saved", "draft_imported"}), None)
            op["made"] = said.group(0) if said else None
    return ops, rounds


def _slug(value):
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _leaf(slug, known):
    """The leaf a designer's directory is named after: its id where the trajectory's table of leaves has it
    (a directory is the id with every other character an underscore, and a digest after it where that changed
    the id), else the directory's own name."""
    bare = re.sub(r"_[0-9a-f]{8}$", "", slug)
    # A leaf the table does not list: a directory with a digest stands for an id with other characters, hyphens here.
    return known.get(_slug(slug)) or known.get(_slug(bare)) or (bare.replace("_", "-") if bare != slug else slug)


def _named(cell):
    """The capability ids a cell lists (a、b、c); none for a cell that names something else (整个选择)."""
    return [value for value in (part.strip() for part in re.split(r"[、,，]", cell)) if re.fullmatch(r"[a-z][a-z0-9_.-]{0,80}", value)][:20]


def _journal(run, job, course, t):
    """The job's journal at ``t`` as job_tools writes it (see run_page_cases.journal): a start line for a call
    that began, its op line once it ended, a decision line for each controller round."""
    iso = lambda seconds: (run["start"] + timedelta(seconds=seconds)).isoformat()
    ops, rounds = course
    entries = [(op["start"], 1, number, op) for number, op in enumerate(ops)]
    entries += [(op["end"], 0, number, op) for number, op in enumerate(ops) if op["end"] is not None and op["status"] != "running"]
    entries += [(item["t"], 2, item["round"], item) for item in rounds]
    lines, seq, started = [{"kind": "session", "seq": 1, "session": 1, "reason": "start", "time": iso(job["items"][0]["t"])}], 1, {}
    for moment, kind, number, item in sorted(entries, key=lambda entry: (entry[0], entry[1], entry[2])):
        if moment > t:
            continue
        seq += 1
        if kind == 2:
            lines.append({"kind": "decision", "seq": seq, "session": 1, "tool": "controller", "caller": CONTROLLER, "time": iso(moment),
                          "outcome": item["outcome"], "result": {
                              "round": item["round"], "outcome": item["outcome"], "calls": [{"tool": tool, "params": {}} for tool in item["tools"]],
                              "dropped": [], "tokens": item.get("tokens"), "duration_seconds": item["seconds"]}})
            continue
        base = {"kind": "op", "session": 1, "tool": item["tool"], "caller": item["caller"], "params": item["params"],
                "started_at": iso(item["start"]), "candidate": item["on"], **({"ref": item["ref"]} if item["ref"] else {})}
        if kind == 1 and item["status"] not in UNRUN:
            started[number] = seq
            lines.append({"kind": "start", "seq": seq, "process": None, "op": base})
        elif kind == 1:  # a call that never ran has its line and no start
            lines.append({**base, "seq": seq, "id": "op-%d" % seq, "status": item["status"], "outcome": item["outcome"], "result": {},
                          "duration_seconds": 0.0, "artifacts": []})
        elif number in started:
            made = [{"id": item["made"], "kind": "candidate", "sha256": "0" * 64}] if item["made"] else []
            lines.append({**base, "seq": seq, "id": "op-%d" % started[number], "status": item["status"], "outcome": item["outcome"],
                          "result": item["result"], "duration_seconds": float(item["end"] - item["start"]), "artifacts": made})
    ids = {number: "op-%d" % seq for number, seq in started.items()}
    return lines, ids


def _status(job, t):
    """The job's status, its phase and its events at ``t``."""
    events = [item for item in job["items"] if item["kind"] == "event" and item["t"] <= t]
    ops = [item for item in job["items"] if item["kind"] == "op" and item["t"] <= t]
    last = job["items"][-1]["t"]
    if job["phased"]:
        said = next((item for item in reversed(events) if item.get("phase")), None)
        phase = said["phase"] if said else "queued"
        status = STATUSES.get(phase, "running")
        if status == "queued" and said and any(op["t"] >= said["t"] for op in ops):
            # A job that was accepted or resumed and whose next event has not come yet works already: its call began.
            status, phase = "running", PHASES.get(ops[-1]["tool"], "controller")
    else:
        phase = PHASES.get(ops[-1]["tool"], "controller") if ops else "queued"
        status = "running" if ops else "queued"
    if t >= last and job["final"] in ENDED:
        status, phase = job["final"], "completed" if job["final"] != "cancelled" else phase
    return status, phase, events


def _progress(run, job, course, ids, t):
    """What the job keeps beside its journal at ``t``, as the page's progress reads it (run_dashboard._job_progress),
    as far as the trajectory tells it."""
    iso = lambda seconds: (run["start"] + timedelta(seconds=seconds)).isoformat()
    ops, rounds = course
    label = job["label"]
    done = [op for op in ops if op["end"] is not None and op["end"] <= t and op["status"] not in UNRUN]
    live = [(number, op) for number, op in enumerate(ops) if op["start"] <= t and (op["end"] is None or op["end"] > t) and op["status"] not in UNRUN]
    tools = [op["tool"] for op in done]
    asked = [item for item in rounds if item["t"] <= t]
    design = next((pair for pair in reversed(list(enumerate(ops))) if pair[1]["tool"] == "design_leaf_tests" and pair[1]["start"] <= t), None)
    sealed = "seal_contract" in tools
    captured = tools.count("capture_baseline")
    freeze = {"worktree": "create_workspace" in tools, "prepare": None, "readiness": None,
              "baseline": {"status": "ready", "checks": {"passed": run["retained"], "not_run": 0, "failed": 0}, "total": run["retained"]}
              if captured and run["retained"] else None,
              "authoring": None, "leaf_tests": None, "designed_tests": None, "bundle": None,
              "checkpoint": {"phase": "frozen", "attempt": 0} if sealed else None, "design_calls": [], "workspace": None, "usability": None}
    if design is not None:
        position, op = design
        rows = [{"leaf": entry["leaf"], "round": entry["round"], "batch": entry["batch"],
                 "state": "running" if entry["end"] is None or t < entry["end"] else "ended",
                 "status": None if entry["end"] is None or t < entry["end"] else "completed"}
                for entry in op["sessions"] if entry["start"] <= t]
        if rows and position in ids:
            newest = max(row["round"] for row in rows)  # the page lists a design's newest rounds, sixty sessions at most
            freeze["design_sessions"] = {"operation": ids[position], "sessions": sorted(
                [row for row in rows if row["round"] >= newest - 1][-60:], key=lambda row: (row["round"], row["leaf"], row["batch"]))}
        if op["end"] is not None and op["end"] <= t and op["status"] == "ok" and run["leaves"] and job["role"] == "main":
            freeze["designed_tests"] = {"recorded": True, "accepted": sum(leaf["tests"] for leaf in run["leaves"]),
                                        "pinned": sum(leaf["pinned"] for leaf in run["leaves"]),
                                        "rejected": sum(leaf["rejected"] for leaf in run["leaves"]),
                                        "leaves": sum(1 for leaf in run["leaves"] if leaf["tests"] or leaf["pinned"] or leaf["rejected"]),
                                        "finished": 0, "lost": {}, "unrevised": 0, "unrevised_cases": 0, "cut": 0}
    spent = lambda role: sum(session["tokens"] for session in run["sessions"]
                             if session["job"] == label and session["role"] == role and session["end"] is not None and session["end"] <= t)
    calls = [row for row in run["authors"] if row["job"] == label and row["start"] <= t and "并行组整体" not in row["what"]]
    candidates, groups, writes = [], [], {}
    for number, op in enumerate(ops):
        if op["start"] > t or op["status"] in UNRUN:
            continue
        ended = op["end"] is not None and op["end"] <= t
        if op["tool"] == "run_parallel_agents" and number in ids:
            requests = []
            for place, entry in enumerate(op["sessions"], 1):
                state = "waiting" if t < entry["start"] else "running" if entry["end"] is None or t < entry["end"] else "ended"
                requests.append({"request": place, "scope": entry["scope"], **({"capabilities": entry["capabilities"]} if entry["capabilities"] else {}),
                                 "role": entry["role"], "workspace_id": "workspace-%012x" % (number * 16 + place), "state": state,
                                 "status": "completed" if state == "ended" else None, "exit_code": 0 if state == "ended" else None,
                                 "changes": entry["changes"] if state == "ended" else None,
                                 "candidate_id": entry["candidate"] if state == "ended" else None, "not_saved": False})
                if state == "ended" and entry["candidate"]:
                    candidates.append((entry["end"], entry["candidate"], {"by": "workspace", "mode": op["result"].get("mode"), "restored_from": None,
                                                                         "parts": [], "workspaces": [],
                                                                         "group": {"id": ids[number], "kind": op["params"]["group"], "request": place}}))
            ref = op["ref"] or {}
            groups.append({"id": ids[number], "round": ref.get("round"), "follow": "follow" in ref,
                           "by": "controller" if op["caller"] == CONTROLLER else "policy", "kind": op["params"].get("group", "split"),
                           "role": op["result"].get("role", "implement"), "mode": op["result"].get("mode", "initial"), "base": None,
                           "status": "ok" if ended else "running", "outcome": op["outcome"] if ended else "running", "counted": True,
                           "width": min(4, len(requests)) or None, "at": iso(op["start"]),
                           "seconds": float(op["end"] - op["start"]) if ended else None, "requests": requests,
                           **({"merge": {"candidate_id": op["made"], "conflicts": [], "deleted": [], "rerun": [], "redone": []}}
                              if ended and op["made"] else {})})
        if op["tool"] == "run_agent" and op.get("writes") and number in ids:
            writes[ids[number]] = op["writes"]
        if ended and op["made"]:
            by = {"run_parallel_agents": "merge", "save_candidate": "author", "restore_candidate": "restore", "import_draft": "draft"}[op["tool"]]
            candidates.append((op["end"], op["made"], {"by": by, "mode": "restore" if by == "restore" else "initial", "restored_from": None,
                                                       "parts": [], "workspaces": []}))
        if op["on"] and all(found[1] != op["on"] for found in candidates):
            # A candidate a call ran on, whose making the trajectory's tables do not show: the job held it by then.
            candidates.append((op["start"], op["on"], {"by": "draft" if "import_draft" in tools else "author", "mode": "initial",
                                                       "restored_from": None, "parts": [], "workspaces": []}))
    rows, seen = [], set()
    for _, identifier, made in sorted(candidates, key=lambda entry: entry[0]):
        if identifier in seen:
            continue
        seen.add(identifier)
        found = [row for row in run["compares"] if row["job"] == label and row["candidate"] == identifier and row["end"] <= t]
        verification = None
        if found:
            last, total = found[-1], run["checks"]
            verification = {"status": last["result"], "scope": last["scope"], "accepted": last["result"] == "checks_passed",
                            **({"checks": {"passed": max(0, total - last["failed"] - last["unrun"]), "failed": last["failed"],
                                           "unverified": last["unrun"], "retired": 0, "total": total}} if total else {})}
        rows.append({"id": identifier, "made": made, "current": False, "selected": False, "delivery_checks": None, "installation": None,
                     "verification": verification, "accepted": None if verification is None else verification["accepted"]})
    delivered = "deliver" in tools
    if rows:
        rows[-1]["current"] = True
        rows[-1]["selected"] = delivered
    controller = spent("controller")
    return {
        "freeze": freeze, "attempts": [],
        "counters": {"author_attempts": len(calls), "repair_attempts": sum("修复" in row["what"] for row in calls), "optimization_attempts": 0,
                     "restorations": tools.count("restore_candidate"), "phase": "initial", "accepted_attempt": None, "accepted_tokens": None,
                     "workspace_calls": 0, "author_tokens": spent("作者") or None},
        "limits": {"max_attempts": None, "max_optimization_attempts": None, "runner_timeout": None, "job_timeout": None,
                   "max_total_tokens": None, "deadline_epoch": None, "installation_configured": "check_installation" in [op["tool"] for op in ops],
                   "prepare_configured": "prepare_environment" in [op["tool"] for op in ops], "candidate_checks_configured": False,
                   "publish_remote": False, "report_repository": False},
        "unresolved": None, "export": None,
        "strategy": {"name": "controller", "max_rounds": None, "rounds": len(asked), "applied": len(asked),
                     "calls": sum(len(item["tools"]) for item in asked), "fixed_steps": sum(op["caller"] == MAINLINE for op in done),
                     "tokens": controller or None, "cached_input_tokens": 0, "seconds": sum(item["seconds"] for item in asked),
                     "decisions": [{"round": item["round"], "outcome": item["outcome"], "tools": item["tools"]} for item in asked]},
        "ledger": {"head": {"candidate": rows[-1]["id"] if rows else None, "delivered": delivered,
                            "selected": {"id": rows[-1]["id"], "reason": "", "by": "deliver"} if delivered and rows else None,
                            "contract": "initial", "requirements_contract": "initial", "owner_revision": "initial",
                            "environment_revision": 0, "original_environment_revision": 0},
                   "candidates": rows,
                   "rounds": [{"round": item["round"], "outcome": item["outcome"], "calls": [{"tool": tool, "status": "ok"} for tool in item["tools"]],
                               "tokens": None, "cached_input_tokens": 0, "advice": None, "followed": None} for item in asked],
                   "operations": [{"id": ids[number], "tool": op["tool"], "status": "running", "caller": op["caller"], "background": False}
                                  for number, op in live if number in ids],
                   "questions": [], "revisions": [], "flagged_checks": [], "held": [],
                   **({"groups": groups[-10:]} if groups else {}), **({"writes": writes} if writes else {})}}


def _public(run, job, course, t):
    """The job's public record at ``t``."""
    iso = lambda seconds: (run["start"] + timedelta(seconds=seconds)).isoformat()
    ops, _ = course
    status, phase, events = _status(job, t)
    said = [{"phase": item.get("phase") or PHASES.get(next((op["tool"] for op in reversed(ops) if op["start"] <= item["t"]), ""), "queued"),
             "message": item["message"], "time": iso(item["t"]), **({"codes": [item["code"]]} if item.get("code") else {})} for item in events]
    record = {"job_id": job["id"], "status": status, "phase": phase, "attempt": 0, "max_attempts": None,
              "repair_policy": "until_executed_checks_pass", "mode": "rewrite", "branch": "codex/nanolize-" + job["id"], "cleanup_pending": False,
              "executor": {"kind": "local", "state": "running"}, "events": said[-100:], "reached_earlier": None,
              "actions": ["cancel", "resume"] if status == "paused" else ["cancel"] if status in {"queued", "running"} else []}
    if status == "paused":
        waits = said[-1]["message"] if said else ""
        record["pause"] = {"reason": "check_executor_unavailable" if "compute node" in waits else "owner_hold", "awaiting": []}
    if status == "failed" and said:
        record["error"] = said[-1]["message"]
    design = next((op for op in reversed(ops) if op["tool"] == "design_leaf_tests" and op["start"] <= t and (op["end"] is None or op["end"] > t)), None)
    if design and status == "running":
        at_work = lambda begun, ended: begun <= t and (ended is None or t < ended)
        started = [entry["round"] for entry in design["sessions"] if entry["start"] <= t]
        stage = ("review" if any(at_work(*span) for span in design.get("reviews", [])) else
                 "designers" if any(at_work(entry["start"], entry["end"]) for entry in design["sessions"]) else None)
        if stage:
            record["step_progress"] = {"tool": "design_leaf_tests", "stage": stage, **({"round": max(started)} if started else {})}
    if status in {"succeeded", "completed_with_gaps", "delivered_with_failures"}:
        # What the delivery's result says, as far as the trajectory states it: its last full comparison, its
        # installation check, its size and the gaps its end names.
        told, label = run["delivered"], job["label"]
        whole = [row for row in run["compares"] if row["job"] == label and row["scope"] == "full"]
        installed = [op["outcome"] for op in ops if op["tool"] == "check_installation" and op["status"] == "ok"]
        record["result"] = {
            "summary": said[-1]["message"] if said else "", "verification_status": whole[-1]["result"] if whole else None,
            "obligations_complete": "behavior_obligations_incomplete" not in told["gaps"],
            "installation": {"status": installed[-1] if installed else "not_configured"},
            **({"size": told["size"]} if told["size"] else {}),
            **({"original_checks": {"summary": {"unverified": told["unverified"] or 1}}} if "original_checks_not_verified" in told["gaps"] else {})}
    return record


# ------------------------------------------------------------------ the run's view at a moment
def _hosted(run, t):
    """The host agent's stages at ``t``, from its progress reports (run_dashboard._record_progress)."""
    from nanolize import run_dashboard as rd
    iso = lambda seconds: (run["start"] + timedelta(seconds=seconds)).isoformat()
    stages, events = {stage: {"status": "pending"} for stage in ("discover", "scope")}, []
    for moment, said in run["reports"]:
        stage = said.get("stage")
        if moment > t or stage not in stages:
            continue
        entry, before = dict(stages[stage]), stages[stage].get("status")
        entry["status"] = said.get("status") or before
        if isinstance(said.get("summary"), str):
            entry["summary"] = said["summary"]
        if isinstance(said.get("metrics"), list):
            entry["metrics"] = [row for row in said["metrics"] if isinstance(row, dict)]
        if isinstance(said.get("steps"), list):
            try:
                entry["steps"] = rd._merge_steps([row for row in said["steps"] if isinstance(row, dict)], entry.get("steps"))
            except ValueError:
                pass
        entry["updated_at"] = iso(moment)
        stages[stage] = entry
        if "summary" in said or entry["status"] != before:
            events.append({"time": iso(moment), "stage": stage, "status": entry["status"], "message": said.get("summary") or ""})
    return stages, events


def frame(run, t):
    """The run's view at ``t`` as /api/run answers it (run_dashboard.run_view), and its function graph. The run's
    job is the newest main job that has begun; the draft job of its pair stands beside it."""
    from nanolize import run_dashboard as rd, run_flow
    iso = lambda seconds: (run["start"] + timedelta(seconds=seconds)).isoformat()
    stages, events = _hosted(run, t)
    mains = [job for job in run["jobs"].values() if job["role"] == "main" and job["items"][0]["t"] <= t]
    if mains and not run["hosted"]:
        # A run without a host agent's session was given its function graph and its selection: its two first
        # stages are done when its job begins, and nothing is known of their steps.
        stages = {stage: {"status": "done", "updated_at": iso(mains[0]["items"][0]["t"])} for stage in stages}
    view = {"schema_version": 1, "run_id": "c3" * 16, "project": run["project"], "created_at": iso(0), "language": "en", "stages": stages,
            "events": events[-100:], "job": None, "updated_at": iso(t),
            "review": {"review_id": "b4" * 16, "status": "ready", "url": "http://127.0.0.1:0", "public": False} if mains else None}
    journal, settings, shown = None, None, None
    if mains:
        job = mains[-1]
        partner = next((other for other in run["jobs"].values() if other["role"] == "draft" and other["pair"] == job["pair"]), None)
        mode = {"parallel": {"enabled": True, "max_agents": 4, "speculation": 2, "widen": True}} if run["parallel"] else {}
        config = lambda role: {"strategy": {"name": "controller", "owner_attends": False, **mode}, **({"pair": {"role": role}} if partner else {})}
        course = run["courses"][job["label"]]
        journal, ids = _journal(run, job, course, t)
        view["job"] = {**_public(run, job, course, t), **({"pair": {"role": "main", "partner_job_id": partner["id"]}} if partner else {})}
        view["progress"] = _progress(run, job, course, ids, t)
        settings = config("main")
        if partner and partner["items"][0]["t"] <= t:
            beside = run["courses"][partner["label"]]
            lines, own = _journal(run, partner, beside, t)
            record = _public(run, partner, beside, t)
            view["draft"] = {"job_id": partner["id"], "status": record["status"], "phase": record["phase"],
                             "message": record["events"][-1]["message"] if record["events"] else "",
                             **run_flow.draft_flow({"job": record, "progress": _progress(run, partner, beside, own, t)}, lines, config("draft"))}
        shown = graph(run, view["job"], view["progress"], job["label"], t)
    view["model"] = rd.stage_model(view)
    view["flow"] = run_flow.build(view, journal, settings)
    return view, shown


def graph(run, job, progress, label=None, t=None):
    """The function graph as far as a trajectory tells it. Its capabilities: the leaves the trajectory names, under
    the project (their groups are not in a trajectory). Its checks: those some comparison of the pair's jobs found
    failing, each with the leaves it is a check of and the test cases whose result changed; a check that never
    failed is in no trajectory. Its rounds: the full comparisons of the job ``label`` that had ended by ``t``, each
    with what it found of those checks (failed with its cases; passed where the comparison ran every check). So the
    graph says that it is a part of the plan (``truncated``), and of a leaf without a listed check nothing."""
    # A trajectory names a test case by its function, without its file: the page lists a test under its file, so a
    # case stands under "…" (CASES), the file that is not known.
    case = lambda name: CASES + "::" + name
    pair = run["jobs"][label]["pair"] if label else None
    mine = {other for other, entry in run["jobs"].items() if entry["pair"] == pair}
    checks = {}
    for (whose, _), rows in run["failures"].items():
        if whose not in mine:
            continue
        for row in rows:
            entry = checks.setdefault(row["check"], {"leaves": [], "cases": []})
            entry["leaves"] += [leaf for leaf in row["leaves"] if leaf not in entry["leaves"]]
            entry["cases"] += [case(name) for name in row["cases"] if case(name) not in entry["cases"]]
    names = dict.fromkeys(leaf["id"] for leaf in run["leaves"])
    names.update(dict.fromkeys(leaf for entry in checks.values() for leaf in entry["leaves"]))
    for course in run["courses"].values():
        for op in course[0]:
            names.update(dict.fromkeys(entry["leaf"] for entry in op["sessions"] if "leaf" in entry))
            names.update(dict.fromkeys(op.get("writes") or []))
            names.update(dict.fromkeys(value for entry in op["sessions"] for value in entry.get("capabilities") or []))
    nodes = [{"id": "project", "label": run["project"], "parent": None, "in_scope": True, "features": []}]
    nodes += [{"id": name, "label": name, "parent": "project", "in_scope": True, "features": []} for name in sorted(names)]
    sealed = (progress["freeze"] or {}).get("checkpoint") is not None
    # What kind of check a name says it is, in the page's words for a check's role: a contract check (the owner's,
    # or one a designer wrote: contract-<leaf>-<job>-<n>), a scenario file's check, or a check of original tests.
    role = lambda name: "contract" if name.startswith("contract-") else "check" if name.startswith("scenario-") else "original"
    listed = [{"name": name, "group": "retained", "role": role(name), "capabilities": entry["leaves"],
               "adapts": None, "tests": entry["cases"], "tests_total": len(entry["cases"]), "named": [], "usable": True, "mixed": False,
               "uninspected": False, "baseline": "passed", "baseline_status": "passed", "baseline_failed_tests": []}
              for name, entry in checks.items()] if sealed else []
    rounds = []
    for row in run["compares"] if sealed else []:
        if row["job"] != label or row["scope"] != "full" or row["end"] > t:
            continue
        failed = {entry["check"]: [case(name) for name in entry["cases"]] for entry in run["failures"].get((label, row["record"]), [])}
        rounds.append({"n": len(rounds) + 1, "mode": "initial" if not rounds else "behavior_repair", "complete": True, "status": row["result"],
                       "decision": None, "rejected": False,
                       "checks": {name: {"status": "failed", "failed_tests": failed[name]} if name in failed
                                  else {"status": "passed"} for name in checks if name in failed or not row["unrun"]}})
    return {"schema_version": 1, "available": True, "job_id": job["job_id"],
            "version": "%s-%d-%d" % (job["job_id"][:8], sealed, len(rounds)),
            "job": {"status": job["status"], "phase": job["phase"], "attempt": len(rounds)}, "nodes": nodes, "checks": listed, "rounds": rounds,
            "truncated": True, "provisional": False}


def moments(run):
    """The moments a run is shown at: whenever something of a job begins or ends, a status changes or the host
    agent reports, and once in a while between two such moments that lie far apart. Thinned to MAX_MOMENTS:
    where much happens within seconds (fifty designers start at once), one moment shows it."""
    must, may = set(), set()
    if run["hosted"]:  # the host agent's stages come first; a run without a host agent begins with its job
        must.add(1)
    must.update(moment + 1 for moment, _ in run["reports"])
    for job in run["jobs"].values():
        must.add(job["items"][0]["t"] + 1)
        must.add(job["items"][-1]["t"] + 1)
        must.update(item["t"] + 1 for item in job["items"] if item["kind"] == "round" or item.get("phase") in STATUSES)
        ops, _ = run["courses"][job["label"]]
        for op in ops:
            must.add(op["start"] + 1)
            if op["end"] is not None:
                must.add(op["end"] + 1)
            for entry in op["sessions"]:
                may.update(value + 1 for value in (entry["start"], entry["end"]) if value is not None)
            may.update(value + 1 for span in op.get("reviews", []) for value in span if value is not None)
    ordered = sorted(must | may)
    may.update(round((a + b) / 2) for a, b in zip(ordered, ordered[1:]) if b - a >= 900)
    must.add(run["last"] + 2)
    ordered, gap = sorted(value for value in must | may if value <= run["last"] + 2), 0
    while True:
        kept, last = [], None
        for value in ordered:
            if last is None or value - last >= gap or (value in must and value - last >= gap / 6):
                kept.append(value)
                last = value
        if len(kept) <= MAX_MOMENTS:
            return kept
        gap = max(10, gap * 1.4)


def recording(run):
    """A run as the page's player takes it (run_page_demo.render): its frames, a second apart whatever the
    run's own times, and the function graphs by the frame they came with."""
    frames, graphs, last = [], [], None
    for position, t in enumerate(moments(run), 1):
        view, shown = frame(run, t)
        frames.append({"at": float(position - 1), "view": view})
        if shown is not None and shown != last:
            graphs.append({"frame": position, "graph": shown})
            last = shown
    return {"frames": frames, "graphs": graphs}


def load(path):
    """A trajectory read (read) and prepared: each job's course, and the project's name."""
    run = read(path)
    project = re.search(r"压缩 ([\w.-]+)", run["info"].get("实验", "")) or re.match(r"([\w.-]+)", run["title"])
    run["project"] = project.group(1) if project else "project"
    run["courses"] = {label: _course(run, job) for label, job in run["jobs"].items()}
    return run


ABOUT = [
    ["This is the run page itself, not a mock-up: its own scripts and styles. Choose a run and press Play, or drag the slider.",
     "这就是 run 页面本身，不是示意图：用的是它自己的脚本和样式。选一次运行后点播放，或拖动滑块。"],
    ["Each run is a real one. Its frames are not recordings of what its page served: they are rebuilt from the run's trajectory, a "
     "document made from the run's own records that lists every event and operation of its jobs, every controller round, every model "
     "session, every author call and every comparison with their times. From those the page's own model makes what you see.",
     "每次运行都是真实的。每一帧不是当时页面返回内容的录制，而是由这次运行的轨迹文档重建的：轨迹文档取自运行自己的记录，列出了各个作业的每条事件和每个操作、"
     "controller 的每一轮、每个模型会话、每次 author 调用和每次对比，都带时间。页面上画的内容由 run 页面自己的模型代码从这些数据生成。"],
    ["What a trajectory does not hold is not shown. The function graph lists the leaves the trajectory names, under the project, without "
     "their groups. Of the run's checks it lists those some comparison found failing, each under its leaves with the test cases whose "
     "result changed and with its result in every full comparison (click a leaf); a check that passed every time is in no trajectory, "
     "so a leaf whose checks never failed says that its checks are not listed, and the counts are of what is listed, not of the run. "
     "The graph also shows who works on which leaf at each moment. A comparison shows no count of its checks, and the stage detail "
     "lacks what a job keeps in files of its own (the readiness audit, the baseline's counts of leaves). Tokens are the trajectory's: "
     "input with cached input, and output, of the controller's and the authors' sessions that had ended.",
     "轨迹文档里没有的内容不显示。功能图只列出轨迹里出现的叶子节点，直接挂在项目下面，没有它们的分组。运行的检查里，图上只有某次对比里没通过的那些："
     "挂在它所属的叶子下面，带着结果变了的测试用例，以及它在每次完整对比里的结果（点一个叶子就能看到）。每次都通过的检查不在轨迹里，"
     "所以检查从没失败过的叶子会写“这里没有列出它的检查”，图上的计数是列出来的那部分，不是整次运行的数字。"
     "图上还能看到每个时刻谁在处理哪个叶子。对比步骤不显示检查的进度；阶段详情里缺少作业保存在自己文件里的内容（就绪审计、基线里叶子的计数）。"
     "token 数取自轨迹文档：controller 和 author 已结束会话的输入（含缓存）加输出。"],
    ["Nothing is running: the page's buttons and links do nothing here.", "没有任何东西在运行：页面上的按钮和链接在这里不起作用。"],
]


def scenario(run, name):
    """The scenario of the player for ``run``: what the run was, in the trajectory's own words of its options and
    its jobs, and that it is rebuilt."""
    info = run["info"]
    said = lambda key: re.sub(r"[`*]", "", info.get(key, "")).strip()
    span = "%d min" % round(run["last"] / 60)
    pairs = len({job["pair"] for job in run["jobs"].values() if job["role"] == "main"})
    ends = ", ".join("%s job %s: %s" % ("main" if job["role"] == "main" else "draft", job["id"][:8], job["final"] or "running")
                     for job in run["jobs"].values())
    note = ("%s, %s to %s (%s). %s %s Rebuilt from the run's trajectory (%s), not recorded from its page: see \"What this page shows\"."
            % (run["project"], run["start"].strftime("%Y-%m-%d %H:%M"), (run["start"] + timedelta(seconds=run["last"])).strftime("%H:%M %Z"), span,
               "The run's page shows its newest pair of jobs; this run submitted %d pairs." % pairs if pairs > 1 else "", ends + ".", run["source"]))
    note_zh = ("%s，%s 到 %s（%s）。选项：%s。%s%s。由这次运行的轨迹文档（%s）重建，不是从它的页面录下来的：见“这页展示什么”。"
               % (run["project"], run["start"].strftime("%Y-%m-%d %H:%M"), (run["start"] + timedelta(seconds=run["last"])).strftime("%H:%M"),
                  "%d 分钟" % round(run["last"] / 60), said("选项") or "–",
                  "这次运行先后提交了 %d 对作业，页面显示最新的一对。" % pairs if pairs > 1 else "", "作业：" + said("作业") if said("作业") else
                  "作业：" + said("两个作业"), run["source"]))
    # What the run was, in a line: the project, its day, the three switches and whether it had ended.
    performance = "performance=on" in info.get("选项", "") or "performance on" in run["title"]
    going = any(job["final"] not in ENDED for job in run["jobs"].values() if job["role"] == "main")
    switch = lambda on: "on" if on else "off"
    paired = any(job["role"] == "draft" for job in run["jobs"].values())
    code = re.search(r"`?([0-9a-f]{7,8})`?", info.get("nanolize 代码", ""))
    title = "%s · %s%s · pair %s · parallel %s · performance %s%s" % (
        run["project"], run["start"].strftime("%Y-%m-%d"), " · nanolize " + code.group(1) if code else "", switch(paired),
        switch(run["parallel"]), switch(performance), " · still running" if going else "")
    title_zh = "%s · %s%s · pair %s · parallel %s · 性能验收 %s%s" % (
        run["project"], run["start"].strftime("%Y-%m-%d"), " · nanolize " + code.group(1) if code else "", "开" if paired else "关",
        "开" if run["parallel"] else "关", "开" if performance else "关", " · 导出时还在运行" if going else "")
    return {"id": name, "title": title, "title_zh": title_zh, "note": re.sub(r"\s+", " ", note), "note_zh": note_zh}


def build(output, paths):
    import run_page_demo as demo
    from nanolize import run_flow
    scenarios = []
    for position, path in enumerate(paths, 1):
        run = load(path)
        scenarios.append({**scenario(run, "run-%d" % position), "data": demo.pack(recording(run))})
    # The page may hold runs this script does not make: runs recorded from their live page (run_page_recorded.py).
    # They are kept, after the ones rebuilt here, with what the page says of them.
    title, about = "nanolize run page · real runs, rebuilt from their trajectories", ABOUT
    try:
        held = json.loads(demo.DATA.search(Path(output).read_text(encoding="utf-8")).group(1))
    except (OSError, AttributeError, ValueError):
        held = {}
    recorded = [item for item in held.get("scenarios") or [] if item.get("recorded") and item["id"] not in {made["id"] for made in scenarios}]
    if recorded:
        scenarios += recorded
        title = "nanolize run page · real runs"
        about = [*ABOUT, *[pair for pair in held.get("about") or [] if pair not in ABOUT]]
    html = demo.render(scenarios, run_flow.catalog(), title, about)
    Path(output).write_text(html, encoding="utf-8")
    return {"output": str(output), "bytes": len(html.encode()), "scenarios": [item["id"] for item in scenarios]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build", help="Write the page that replays the runs of the given trajectories")
    builder.add_argument("trajectories", nargs="+")
    builder.add_argument("--output", default=str(ROOT / "docs" / "run-page-demo.html"))
    args = parser.parse_args(argv)
    print(json.dumps(build(args.output, args.trajectories)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
