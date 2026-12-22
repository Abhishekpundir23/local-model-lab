#!/usr/bin/env python3
"""Reconstruct the two mirrored blocks of the one- and two-slot queue trial."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

from queue_policy import assign
from work_reuse import GENERATE, TOKENIZE
from work_reuse_summary import SERVER_FLAGS, audit_request

ARMS = ("fifo", "grouped", "lru", "ahead")
CELLS = tuple(f"{i:02d}-{arm}" for i, arm in enumerate(ARMS + ARMS[::-1], 1))
SOURCES = {"runner": "queue_slots.py", "reuse": "work_reuse.py", "policy": "queue_policy.py"}
CLOCKS = ("queue_first_visible_s", "queue_last_visible_s", "queue_done_s")


def flags_for(arm):
    flags = SERVER_FLAGS.copy()
    if arm in ("lru", "ahead"):
        flags[flags.index("--parallel") + 1] = "2"
        flags[flags.index("-c") + 1] = "2048"
    return flags


def audit_launch(name, result, receipt, plan, digest):
    arm = name.split("-")[1]
    cmd = receipt["command"]
    flags = dict(zip(cmd, cmd[1:]))
    engine = result["command"]
    blocks = receipt["host_input_blocks_512b"]
    if not (Path(flags["--plan"]).name == "queue-slots-plan.json"
            and Path(flags["--model"]).name == plan["model"]
            and any(Path(arg).name == SOURCES["runner"] for arg in cmd)
            and flags["--out"] == "/out/result.json" and Path(flags["--output-dir"]).name == name
            and flags["--arm"] == result["arm"] == arm
            and flags["--plan-sha256"] == digest == result["plan_sha256"]
            and receipt["sha256"] == plan["sha256"]
            and receipt["host_model_fadvise"] == "DONTNEED"
            and type(blocks) is int and blocks >= 0
            and receipt["exit_code"] == 0 and result["exit_code"] in (0, -15)
            and "error" not in result and result["tokenize"] == TOKENIZE and result["generate"] == GENERATE
            and engine[:6] == [flags["--engine"], "-m", flags["--model"], "--host", "127.0.0.1", "--port"]
            and engine[7:] == flags_for(arm)):
        raise ValueError("Receipt, engine settings or run identity differs from plan")
    for info in (result["guest_before"], result["guest_after"]):
        mem = info["memory_kib"]
        if not (info["cpus"] == 1 and info["affinity"] == [0] and info["interfaces"] == ["lo"]
                and 7 * 2**20 < mem["MemTotal"] <= 8 * 2**20 and mem["SwapTotal"] == info["swap_devices"] == 0):
            raise ValueError("Expected one vCPU, 8 GiB guest, no swap and loopback only")


def audit_cell(name, data, plan, digest):
    result, receipt = data["result"], data["receipt"]
    audit_launch(name, result, receipt, plan, digest)
    arm = result["arm"]
    expected = {r["id"]: r["expected"] for r in plan["requests"]}
    rows = {r["id"]: r for r in result["results"]}
    if len(rows) != len(result["results"]) or list(rows) != list(expected):
        raise ValueError("Wrong output identities or caller order")
    inputs = {key: row["input_ids"] for key, row in rows.items()}
    jobs = assign(inputs, arm)
    if result["order"] != [key for key, _ in jobs]:
        raise ValueError("Unexpected execution order")
    issues = []
    earliest = result["tokenize_s"] + result["schedule_s"]
    previous = {}
    requests = {}
    for key, slot in jobs:
        row = rows[key]
        if any(type(row[k]) is not int or row[k] != slot for k in ("slot", "observed_slot")):
            issues.append(f"{key}: requested or reported slot differs from policy")
        # A slot may reuse only a prefix already evaluated there, even when
        # the policy can see all the input tokens in the pending queue.
        summary = audit_request(row, expected[key], previous.get(slot, []), earliest, issues)
        summary.update(slot=slot, observed_slot=row["observed_slot"], stop_type=row["stop_type"],
                       ids_complete=row["ids_complete"], truncated=row["truncated"])
        requests[key] = summary
        previous[slot] = inputs[key]
        earliest = summary["queue_done_s"]

    before, after = result["server_before"], result["server_after"]
    snapshots = [before, after] + [row["server_after"] for row in rows.values()]
    if any(s.get("VmSwap_kib", 0) != 0 for s in [*snapshots, result["client_after"]]):
        issues.append("Observed process swap")
    if (result["peak_rss_kib"] != after["VmHWM_kib"] or after["VmHWM_kib"] <= 0
            or any(s["VmHWM_kib"] > after["VmHWM_kib"] for s in snapshots)):
        issues.append("Server high-water marks do not reconcile")
    server_cpu = sum(after[k] - before[k] for k in ("user_s", "system_s"))
    cpu = server_cpu + result["client_cpu_s"]
    wall = result["batch_wall_s"]
    if not (server_cpu > 0 and result["client_cpu_s"] >= 0 and math.isclose(server_cpu, result["server_cpu_s"])
            and math.isclose(cpu, result["batch_cpu_s"]) and wall > 0 and result["startup_s"] > 0
            and earliest <= wall + 1e-8 and min(result["tokenize_s"], result["schedule_s"]) >= 0):
        issues.append("CPU counters or batch clocks do not reconcile")
    io = {}
    for field in ("read_bytes", "write_bytes", "rchar", "wchar"):
        if all(field in (snap["io"] or {}) for snap in (before, after)):
            io[field] = after["io"][field] - before["io"][field]
    return dict(issues=issues, order=result["order"], requests=requests,
                prompt_n=sum(r["prompt_n"] for r in requests.values()),
                cache_n=sum(r["cache_n"] for r in requests.values()),
                exact=sum(r["exact"] for r in requests.values()),
                startup_s=result["startup_s"], startup_plus_batch_s=result["startup_s"] + wall,
                batch_wall_s=wall, batch_cpu_s=cpu, server_cpu_s=server_cpu,
                client_cpu_s=result["client_cpu_s"], tokenize_s=result["tokenize_s"],
                schedule_s=result["schedule_s"], peak_rss_kib=after["VmHWM_kib"],
                client_peak_rss_kib=result["client_after"]["VmHWM_kib"],
                server_batch_io=io or None, host_input_blocks_512b=receipt["host_input_blocks_512b"])


def savings(control, ahead):
    metrics = {"peak_rss_delta_kib": ahead["peak_rss_kib"] - control["peak_rss_kib"]}
    for field in ("batch_wall_s", "batch_cpu_s", "startup_plus_batch_s", "prompt_n"):
        x, y = control[field], ahead[field]
        metrics[field] = dict(reduction_pct=100 * (x-y) / x if x > 0 else None, ratio=x / y if y > 0 else None)
    return metrics


def compare_block(names, raw, cells):
    entries = {arm: cells[key] for arm, key in names.items()}
    checks = {"all_cells_valid": all(not c["issues"] for c in entries.values())}
    # Preserve observed clocks and reuse even for a length-limited answer.
    # Only a missing or malformed cell prevents a descriptive comparison.
    if any("requests" not in c for c in entries.values()):
        return dict(names=names, checks=checks, primary=False)
    checks["all_exact"] = all(c["exact"] == 6 for c in entries.values())
    fifo, ahead = entries["fifo"], entries["ahead"]
    reference = raw[names["fifo"]]["result"]["results"]
    versus_fifo = {}
    for arm in ARMS[1:]:
        rows = raw[names[arm]]["result"]["results"]
        parity = {f"same_{field}": [r[field] for r in reference] == [r[field] for r in rows]
                  for field in ("input_ids", "token_ids", "answer")}
        checks.update({f"{arm}_{k}": v for k, v in parity.items()})
        delays = {}
        for key, request in fifo["requests"].items():
            target = entries[arm]["requests"][key]
            delays[key] = {k: target[k] - request[k] if None not in (request[k], target[k]) else None
                           for k in CLOCKS}
        worst = {}
        for clock in CLOCKS:
            values = [delay[clock] for delay in delays.values()]
            worst[clock] = max(0, max(values)) if None not in values else None
        versus_fifo[arm] = dict(parity=parity, delays_s=delays, worst_extra_delay_s=worst)
    checks["server_peak_within_256_mib"] = ahead["peak_rss_kib"] <= fifo["peak_rss_kib"] + 256 * 1024
    for arm, pct in (("fifo", 15), ("lru", 5)):
        control = entries[arm]
        checks[f"fewer_prompt_tokens_vs_{arm}"] = ahead["prompt_n"] < control["prompt_n"]
        for field in ("batch_cpu_s", "batch_wall_s"):
            checks[f"{field}_reduced_{pct}pct_vs_{arm}"] = ahead[field] <= (100 - pct) / 100 * control[field]
    return dict(names=names, checks=checks, primary=all(checks.values()), versus_fifo=versus_fifo,
                ahead_vs={arm: savings(entries[arm], ahead) for arm in ARMS[:-1]})


def analyze(plan, digest, raw):
    if len(plan["requests"]) != 6 or len({r["id"] for r in plan["requests"]}) != 6:
        raise ValueError("Expected six unique input requests")
    if list(CELLS) != plan["order"] or set(CELLS) != set(raw):
        raise ValueError("Expected eight guest reports in the registered design")
    cells = {}
    reference = first_host = previous_start = None
    for name in CELLS:
        try:
            cell = audit_cell(name, raw[name], plan, digest)
            receipt = raw[name]["receipt"]
            start = datetime.fromisoformat(receipt["start_utc"])
            if start.utcoffset() is None or (previous_start is not None and start <= previous_start):
                cell["issues"].append("Boot start times do not confirm the registered order")
            previous_start = start
            if first_host is None:
                first_host = receipt["host"]
            if not first_host or first_host != receipt["host"]:
                cell["issues"].append("Host hardware or resource limits differ between boots")
            ids = [row["input_ids"] for row in raw[name]["result"]["results"]]
            if reference is None:
                reference = ids
            if ids != reference:
                cell["issues"].append("Input token IDs changed between boots")
            cells[name] = cell
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
            cells[name] = dict(issues=[f"Missing or malformed measurement: {exc}"])
    blocks = [compare_block({name.split("-")[1]: name for name in order}, raw, cells)
              for order in (CELLS[:4], CELLS[4:])]
    evidence = hashlib.sha256(json.dumps(raw, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(plan_sha256=digest, raw_sha256=evidence, primary=all(b["primary"] for b in blocks),
                blocks=blocks, cells=cells, raw=raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", type=Path)
    group.add_argument("--raw-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.raw_dir) != bool(args.out):
        parser.error("Use --raw-dir and --out together, or --verify alone")
    data = args.plan.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != args.plan_sha256:
        parser.error("Plan SHA-256 mismatch")
    plan = json.loads(data)
    for key, filename in SOURCES.items():
        if hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest() != plan["sha256"][key]:
            parser.error(f"{filename} differs from the registered implementation")
    if args.verify:
        saved = json.loads(args.verify.read_bytes())
        raw = saved["raw"]
    else:
        raw = {name: {kind: json.loads((args.raw_dir / name / (kind + ".json")).read_bytes())
                      for kind in ("receipt", "result")} for name in CELLS}
    report = analyze(plan, digest, raw)
    if args.verify:
        if saved != report:
            parser.error("Saved summary differs from recomputation")
        print("Recomputed all eight guest cells and both blocks.")
    else:
        with args.out.open("x") as f:
            json.dump(report, f, allow_nan=False, ensure_ascii=False, indent=2)
            f.write("\n")
    print(json.dumps({"primary": report["primary"], "blocks": report["blocks"]}, indent=2))


if __name__ == "__main__":
    main()
