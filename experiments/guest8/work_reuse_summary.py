#!/usr/bin/env python3
"""Audit both pairs of public queued-request trials, including original guest reports."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex

from work_reuse import GENERATE, TOKENIZE, prefix, schedule

CELLS = ("01-fifo", "02-grouped", "03-grouped", "04-fifo")
PAIRS = ((CELLS[0], CELLS[1]), (CELLS[3], CELLS[2]))
SERVER_FLAGS = (
    "--offline --no-webui --device none -ngl 0 --no-repack --threads 1 --threads-batch 1 "
    "--parallel 1 -c 1024 -b 128 -ub 128 --cache-ram 0 --cache-prompt --ctx-checkpoints 4 "
    "--checkpoint-min-step 128 --reasoning off --temp 0 --seed 42 --warmup"
).split()


def valid_ids(ids):
    return isinstance(ids, list) and bool(ids) and all(type(t) is int and t >= 0 for t in ids)


def audit_request(row, expected, previous, earliest, issues):
    name = row["id"]
    tokens, output, timings = row["input_ids"], row["token_ids"], row["timings"]
    n, cache = timings["prompt_n"], timings["cache_n"]
    shared = prefix(previous, tokens)
    if not (valid_ids(tokens) and shared == row["adjacent_prefix_n"] and 0 <= cache <= shared
            and n > 0 and cache + n == row["tokens_evaluated"] == len(tokens) <= 1000):
        issues.append(f"{name}: inconsistent input or processed/cached token accounting")
    events = row["events"]
    ids = [token for event in events for token in event["ids"]]
    text = "".join(event["text"] for event in events)
    if not (valid_ids(output) and output == ids and row["ids_complete"] is True
            and len(ids) == row["tokens_predicted"] == timings["predicted_n"] <= 24
            and row["truncated"] is False and row["stop_type"] in ("eos", "word")):
        issues.append(f"{name}: incomplete token evidence or truncated generation")
    exact = text.strip() == expected
    if text != row["answer"] or row["exact"] is not exact:
        issues.append(f"{name}: stream, answer or recorded score mismatch")
    sent, done = row["sent_s"], row["done_s"]
    times = [event["s"] for event in events]
    visible = [event["s"] for event in events if event["text"].strip()]
    if not (sent >= earliest - 1e-8 and times == sorted(times) and visible
            and 0 <= times[0] <= times[-1] <= done and visible[0] == row["first_visible_s"]
            and visible[-1] == row["last_visible_s"]):
        issues.append(f"{name}: inconsistent queue timing or missing visible text")
    return dict(exact=exact, shared_n=shared, prompt_n=n, cache_n=cache, generated_n=len(ids),
                sent_s=sent, first_visible_s=row["first_visible_s"], last_visible_s=row["last_visible_s"], done_s=done,
                queue_first_visible_s=sent + visible[0] if visible else None,
                queue_last_visible_s=sent + visible[-1] if visible else None,
                queue_done_s=sent + done)


def audit_cell(name, data, plan, digest):
    arm = name.split("-")[1]
    result, receipt = data["result"], data["receipt"]
    issues = []
    blocks = receipt["host_input_blocks_512b"]
    cmd = receipt["command"]
    if isinstance(cmd, str):
        cmd = shlex.split(cmd)
    flags = dict(zip(cmd, cmd[1:]))
    engine = result["command"]
    if not (Path(flags.get("--plan", "")).name == "compute-reuse-plan.json"
            and Path(flags.get("--model", "")).name == plan["model"]
            and any(Path(arg).name == "work_reuse.py" for arg in cmd) and flags.get("--out") == "/out/result.json"
            and receipt["exit_code"] == 0 and result["exit_code"] in (0, -15) and "error" not in result
            and all(receipt["sha256"][k] == plan["sha256"][k] for k in ("engine", "model", "kernel", "base", "runner"))
            and type(blocks) is int and blocks >= 0 and flags.get("--arm") == result["arm"] == arm
            and flags.get("--plan-sha256") == digest == result["plan_sha256"]
            and engine[:6] == [flags.get("--engine"), "-m", flags.get("--model"), "--host", "127.0.0.1", "--port"]
            and engine[7:] == SERVER_FLAGS and result["tokenize"] == TOKENIZE and result["generate"] == GENERATE):
        issues.append("Receipt, run identity, engine settings or exit differs from plan")
    for info in (result["guest_before"], result["guest_after"]):
        mem = info["memory_kib"]
        if not (info["cpus"] == 1 and info["affinity"] == [0] and info["interfaces"] == ["lo"]
                and 7 * 2**20 < mem["MemTotal"] <= 8 * 2**20 and mem["SwapTotal"] == info["swap_devices"] == 0):
            issues.append("Unexpected guest CPU, RAM, interface or swap state")
    before, after = result["server_before"], result["server_after"]
    snapshots = [before, after, result["client_after"]] + [r["server_after"] for r in result["results"]]
    if any(s.get("VmSwap_kib", 0) != 0 for s in snapshots):
        issues.append("Observed process swap")
    if result["peak_rss_kib"] != after["VmHWM_kib"] or after["VmHWM_kib"] <= 0:
        issues.append("Invalid server memory high-water mark")
    server_cpu = sum(after[k] - before[k] for k in ("user_s", "system_s"))
    cpu = result["client_cpu_s"] + server_cpu
    wall = result["batch_wall_s"]
    if not (server_cpu > 0 and result["client_cpu_s"] >= 0 and math.isclose(server_cpu, result["server_cpu_s"])
            and math.isclose(cpu, result["batch_cpu_s"]) and wall > 0 and result["startup_s"] > 0):
        issues.append("CPU counters or clocks do not reconcile")
    expected = {r["id"]: r["expected"] for r in plan["requests"]}
    rows = {r["id"]: r for r in result["results"]}
    inputs = {k: rows[k]["input_ids"] for k in expected}
    if (len(rows) != len(result["results"]) or list(rows) != list(expected)
            or schedule(inputs, arm) != result["order"]):
        issues.append("Unexpected request identities, order or association")
    previous = []
    earliest = result["tokenize_s"] + result["schedule_s"]
    requests = {}
    for key in result["order"]:
        summary = audit_request(rows[key], expected[key], previous, earliest, issues)
        requests[key] = summary
        previous = inputs[key]
        earliest = summary["queue_done_s"]
    if earliest > wall + 1e-8 or min(result["tokenize_s"], result["schedule_s"]) < 0:
        issues.append("Batch clock excludes measured work")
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
                server_batch_io=io or None, host_input_blocks_512b=blocks)


def compare(raw, cells, fifo, grouped):
    a, b = cells[fifo], cells[grouped]
    if "requests" not in a or "requests" not in b:
        return dict(fifo=fifo, grouped=grouped, primary=False, checks={"both_cells_valid": False})
    rows = [raw[k]["result"]["results"] for k in (fifo, grouped)]
    checks = {f"same_{field}": [r[field] for r in rows[0]] == [r[field] for r in rows[1]]
              for field in ("input_ids", "token_ids", "answer")}
    checks["both_cells_valid"] = not a["issues"] and not b["issues"]
    checks["all_exact"] = a["exact"] == b["exact"] == 4
    checks["fewer_processed_tokens"] = b["prompt_n"] < a["prompt_n"]
    metrics = {}
    for field in ("batch_wall_s", "batch_cpu_s", "startup_plus_batch_s", "prompt_n"):
        x, y = a[field], b[field]
        metrics[field] = dict(reduction_pct=100 * (x-y) / x if x > 0 else None, ratio=x / y if y > 0 else None)
        if field in ("batch_wall_s", "batch_cpu_s"):
            checks[field + "_reduced_15pct"] = y <= 0.85 * x
    delays = {key: b["requests"][key]["queue_done_s"] - r["queue_done_s"]
              for key, r in a["requests"].items() if key in b["requests"]}
    return dict(fifo=fifo, grouped=grouped, primary=all(checks.values()), checks=checks,
                metrics=metrics, grouped_minus_fifo_queue_done_s=delays)


def analyze(plan, digest, raw):
    if len({r["id"] for r in plan["requests"]}) != 4 or len(plan["requests"]) != 4 or set(raw) != set(CELLS):
        raise ValueError("Expected four requests and four guest reports")
    if list(CELLS) != plan["order"]:
        raise ValueError("Unexpected execution order")
    cells = {}
    for name in CELLS:
        try:
            cells[name] = audit_cell(name, raw[name], plan, digest)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            cells[name] = dict(issues=[f"Missing or malformed measurement: {exc!r}"])
    if all("requests" in cell for cell in cells.values()):
        inputs = [[row["input_ids"] for row in raw[name]["result"]["results"]] for name in CELLS]
        for name, ids in zip(CELLS, inputs):
            if ids != inputs[0]:
                cells[name]["issues"].append("Input IDs differ from the first FIFO boot")
    evidence = hashlib.sha256(json.dumps(raw, sort_keys=True, allow_nan=False).encode()).hexdigest()
    pairs = [compare(raw, cells, fifo, grouped) for fifo, grouped in PAIRS]
    return dict(plan_sha256=digest, raw_sha256=evidence, primary=all(pair["primary"] for pair in pairs),
                pairs=pairs, cells=cells, raw=raw)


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
    if args.verify:
        saved = json.loads(args.verify.read_bytes())
        raw = saved["raw"]
    else:
        raw = {name: {kind: json.loads((args.raw_dir / name / (kind + ".json")).read_bytes())
                      for kind in ("receipt", "result")} for name in CELLS}
    plan = json.loads(data)
    runner = Path(__file__).with_name("work_reuse.py")
    if hashlib.sha256(runner.read_bytes()).hexdigest() != plan["sha256"]["runner"]:
        parser.error("Runner code differs from the registered policy")
    report = analyze(plan, digest, raw)
    if args.verify:
        if saved != report:
            parser.error("Saved summary does not match recomputation from raw evidence")
        print("Recomputed all cells and both pairs.")
    else:
        with args.out.open("x") as f:
            json.dump(report, f, allow_nan=False, ensure_ascii=False, indent=2)
            f.write("\n")
    print(json.dumps({"primary": report["primary"], "pairs": report["pairs"]}, indent=2))


if __name__ == "__main__":
    main()
