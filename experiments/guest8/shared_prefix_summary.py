#!/usr/bin/env python3
"""Audit the two-request Kimi sessions and score the frozen paired follow-up test."""
import argparse
from csv import DictReader
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path
import re
from statistics import median

from prefill_batch_summary import number, read_attempt, sha, valid_ids, yes_all

DEFAULT_PLAN = Path(__file__).resolve().parents[2] / "results/kimi-shared-prefix-plan.json"


def common_length(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def check_request(record, expected, wanted_reuse, streamed):
    issues = []
    prefix = record.get("prefix", {})
    input_ids = prefix.get("input_ids")
    full, evaluated, reused = (prefix.get(k) for k in ("full_tokens", "evaluated_tokens", "reused_tokens"))
    summary, payload = record.get("summary", {}), record.get("payload", {})
    if (payload.get("prompt") != expected["message"] or payload.get("independent") is not True
            or payload.get("n_predict") != 32):
        issues.append("Wrong standalone input or output budget")
    if (not valid_ids(input_ids) or not all(type(x) is int for x in (full, evaluated, reused))
            or full != len(input_ids) or not 0 < evaluated <= full <= 512 - 32
            or reused != wanted_reuse or evaluated + reused != full or summary.get("n_prompt") != evaluated):
        issues.append("Rendered length, native prefill count or shared-prefix accounting mismatch")
    ids = record.get("token_ids")
    text = record.get("answer")
    ids_ok = valid_ids(ids) and summary.get("tokens") == len(ids) <= 32
    if not ids_ok or summary.get("cancelled") is not False or summary.get("text") != text:
        issues.append("Incomplete generation or disagreement with the engine completion record")
    sent, event, first, last, done = (record.get(k) for k in (
        "sent_s", "first_token_s", "first_visible_s", "last_visible_s", "done_s"))
    clocks_ok = all(number(x) for x in (sent, event, first, last, done)) and 0 <= event <= first <= last <= done
    prefill, decode = (record.get(k) for k in ("prefill_read_bytes", "decode_read_bytes"))
    io_ok = (type(prefill) is int and prefill > 0 and type(decode) is int and decode >= 0
             and number(summary.get("read_mib")) and abs(decode / 2**20 - summary["read_mib"]) < .051) if streamed else None
    return {"issues": issues, "input_ids": input_ids, "full_tokens": full, "evaluated_tokens": evaluated,
            "reused_tokens": reused, "output_ids": ids, "answer": text,
            "exact_gold": text.strip() == expected["expected"] if isinstance(text, str) else None,
            "natural_stop": bool(text.strip()) and len(ids) < 32 if ids_ok and isinstance(text, str) else None, "valid_timing": clocks_ok,
            "sent_s": sent, "first_visible_s": first, "last_visible_s": last, "done_s": done,
            "launch_to_first_visible_s": sent + first if clocks_ok else None,
            "launch_to_last_visible_s": sent + last if clocks_ok else None,
            "launch_to_done_s": sent + done if clocks_ok else None,
            "valid_io": io_ok, "prefill_read_bytes": prefill, "decode_read_bytes": decode}


def verify_raw_events(measurement):
    """Reconstruct the visible clocks and token/byte series from original native events."""
    requests = measurement.get("requests", [])
    lines = [line.split(" ", 1) for line in measurement.get("engine_stdout", "").splitlines() if line.startswith("BMOE_")]
    arrivals = measurement.get("arrivals", [])
    if len(lines) != len(arrivals):
        return False
    try:
        csv_rows = list(DictReader(line for line in measurement["engine_csv"].splitlines() if not line.startswith("#")))
        index = 0
        for i, request in enumerate(requests, 1):
            while index < len(lines) and lines[index][0] != "BMOE_BEGIN":
                index += 1
            state = ""
            tokens = []
            visible_times = []
            ended = False
            while index < len(lines):
                name, payload = lines[index]
                key, observed = arrivals[index]
                index += 1
                data = json.loads(payload)
                if key != name or data.get("id", i) != i:
                    return False
                if name == "BMOE_PROGRESS":
                    tokens.append(data["token_id"])
                    text = data["delta_text"] if data.get("reset") else state + data["delta_text"]
                    if text != state and text.strip():
                        visible_times.append(observed - request["sent_s"])
                    state = text
                if name == "BMOE_DONE":
                    ended = data == request["summary"] and observed - request["sent_s"] == request["done_s"]
                    break
            n = len(tokens)
            chunk, csv_rows = csv_rows[:n], csv_rows[n:]
            if (not ended or tokens != request["token_ids"] or state != request["answer"]
                    or (visible_times[0] if visible_times else None) != request["first_visible_s"]
                    or (visible_times[-1] if visible_times else None) != request["last_visible_s"]
                    or len(chunk) != n or sum(int(row["read_bytes"]) for row in chunk) != request["decode_read_bytes"]):
                return False
        return not csv_rows
    except (IndexError, KeyError, ValueError, TypeError):
        return False


def audit(cell, attempts, plan, ident):
    row = {**cell, "issues": [], "requests": []}
    issues = row["issues"]
    complete = [a for a in attempts if a.get("receipt", {}).get("status") == "complete"]
    if len(complete) != 1:
        issues.append(f"Expected one complete receipt, found {len(complete)}")
        return row
    a = complete[0]
    receipt, export = a["receipt"], a.get("guest", {})
    expected_hashes = {k: a["sha256"].get(k) for k in ("boot.log", "guest.json")}
    if (receipt.get("attempt") != a["name"] or receipt.get("artifacts_sha256") != expected_hashes or None in expected_hashes.values()
            or receipt.get("identity") != ident or export.get("plan_sha256") != ident["plan_sha256"]
            or not receipt.get("cell") == export.get("cell") == cell
            or not receipt.get("kind") == export.get("kind") == cell["kind"]
            or not receipt.get("boot_exit") == export.get("measurement_exit") == 0
            or receipt.get("host_model_fadvise", {}).get("ok") is not True):
        issues.append("Receipt hash, identity, exit status or model cache advisory mismatch")
    row["host_start"] = receipt.get("host_before", {}).get("utc")
    row["host_end"] = receipt.get("host_after", {}).get("utc")
    row["host_child_usage_delta"] = receipt.get("host_child_usage_delta")
    streamed = cell["kind"] == "guest"
    if streamed:
        before, after = export.get("guest_before", {}), export.get("guest_after", {})
        row["guest_boot_id"] = before.get("kernel_boot_id")
        boot = a.get("boot_log", "")
        if (not re.search(r"^Kernel command line: .*?\bmem=8192M\b", boot, re.M)
                or not re.search(r"^GUEST_PROCESS_EXIT=0\b", boot, re.M)
                or not row["guest_boot_id"] or row["guest_boot_id"] != after.get("kernel_boot_id")):
            issues.append("Missing boot or successful guest exit evidence")
        for snap in (before, after):
            mem = snap.get("memory_kib", {})
            if (snap.get("logical_cpus") != 1 or not 7 * 1024**2 < mem.get("MemTotal", 0) <= 8 * 1024**2
                    or mem.get("SwapTotal") != 0 or snap.get("swap_devices") != []):
                issues.append("Guest CPU, reported RAM or swap differs from the plan")
    m = export.get("measurement", {})
    if not verify_raw_events(m):
        issues.append("Native events, arrival clocks or per-step CSV bytes do not match request exports")
    row["peak_rss_kib"] = m.get("peak_process_rss_kib")
    row["sampled_process_swap_kib"] = m.get("sampled_process_swap_kib")
    row["process_input_blocks_512b"] = m.get("process_blocks_in_512b")
    row["process_wall_s"] = m.get("wall_process_s")
    stream_cfg = {"experts": 64, "direct": 0, "io_threads": 4, "cache_mib": 0} if streamed else None
    if m.get("stream_config") != stream_cfg:
        issues.append("Incorrect expert reader mode or cache budget")
    cfg = dict(re.findall(r"(\w+)=([^\s]+)", " ".join(x for x in m.get("engine_csv", "").splitlines() if x.startswith("#"))))
    want = {"threads": "1", "n_ctx": "512", "n_ubatch": "64", "temp": "0", "chatml": "1", "n_expert_used": "6", "spec": "off", "moe_stream": str(int(streamed))}
    if streamed:
        want.update(dense_weights="anon", o_direct="0", cache_mb="0", io_threads="4", drop_cold_frac="0")
    if any(cfg.get(k) != v for k, v in want.items()):
        issues.append("Native CSV configuration disagrees with the plan")
    if m.get("runtime_batch_limits") != {"n_batch": 512, "n_ubatch": 64}:
        issues.append("Incorrect runtime prompt batching")
    ready = m.get("ready", {})
    if ready.get("n_expert_used") != 6 or ready.get("n_ctx") != 512 or ready.get("arch") != "deepseek2":
        issues.append("Wrong effective model or context")
    if streamed and (row["sampled_process_swap_kib"] != 0 or not number(row["peak_rss_kib"])):
        issues.append("Missing streamed process memory evidence or observed swap")
    requests = m.get("requests", [])
    if len(requests) != 2:
        issues.append("Expected two independent requests in one process")
        return row
    inputs = [r.get("prefix", {}).get("input_ids") for r in requests]
    lcp = common_length(*inputs) if all(valid_ids(v) for v in inputs) else None
    if lcp is None or lcp <= 0 or lcp >= min(map(len,inputs)):
        issues.append("Missing shared prefix or distinct question suffix")
    row["shared_prefix_tokens"] = lcp
    for i, (request, expected) in enumerate(zip(requests, plan["prompts"][cell["prompt"]]["requests"])):
        reuse = i == 1 and cell["mode"] == "reuse"
        payload = request.get("payload", {})
        if payload.get("clear_kv") is not (not reuse) or payload.get("id") != i+1 or payload.get("cmd") != "generate":
            issues.append(f"Q{i+1}: incorrect native reset command or request ID")
        r = check_request(request, expected, lcp if reuse else 0, streamed)
        row["requests"].append(r)
        issues.extend(f"Q{i+1}: {issue}" for issue in r["issues"])
    q1, q2 = row["requests"]
    if q1["valid_timing"] and q2["valid_timing"] and (
            q1["launch_to_done_s"] > q2["sent_s"] + .00001
            or not number(row["process_wall_s"]) or q2["launch_to_done_s"] > row["process_wall_s"] + .00001):
        issues.append("Request clocks overlap or extend beyond the engine process")
    return row


def get_request(row, idx):
    return row["requests"][idx] if len(row["requests"]) > idx else {}


def reduction(base, trial):
    if not number(base) or base <= 0 or not number(trial):
        return None
    return 100 * (1 - Fraction(str(trial)) / Fraction(str(base)))


def combined(rows):
    ref, = [r for r in rows if r["kind"] == "native"]
    streams = [r for r in rows if r["kind"] == "guest"]
    for r in rows:
        control = [get_request(ref,i) for i in range(2)]
        if not r["issues"] and not ref["issues"]:
            for i, q in enumerate(r["requests"]):
                if q["input_ids"] != control[i]["input_ids"]:
                    r["issues"].append(f"Q{i+1} input differs from standalone native control")
                q["matches_reference_ids"] = q["output_ids"] == control[i]["output_ids"]
    pairs, changes = [], []
    for repeat in (1,2):
        a,b = [next(r for r in streams if r["mode"] == p and r["repeat"] == repeat) for p in ("reset","reuse")]
        ra, rb = get_request(a,1), get_request(b,1)
        valid = not a["issues"] and not b["issues"]
        timings = valid and ra.get("valid_timing") and rb.get("valid_timing")
        delta = reduction(ra["first_visible_s"],rb["first_visible_s"]) if timings else None
        changes.append(delta)
        reads = reduction(ra["prefill_read_bytes"], rb["prefill_read_bytes"]) if valid and ra.get("valid_io") and rb.get("valid_io") else None
        pairs.append({"repeat": repeat,"reset": a["id"], "reuse": b["id"],
                      "q2_first_visible_reduction_percent": float(delta) if delta is not None else None,
                      "q2_prefill_read_reduction_percent": float(reads) if reads is not None else None})
    med = median(changes) if None not in changes else None
    parity = yes_all(q.get("matches_reference_ids") for r in streams for q in r["requests"]) if all(not r["issues"] for r in rows) else None
    arms = {}
    for mode in ("reset","reuse"):
        samples = [r for r in streams if r["mode"] == mode]
        arm = {}
        for idx in (0,1):
            reqs = [get_request(r,idx) for r in samples]
            fields = ("first_visible_s","last_visible_s","done_s","launch_to_first_visible_s","launch_to_last_visible_s","launch_to_done_s",
                      "full_tokens","evaluated_tokens","reused_tokens","prefill_read_bytes","decode_read_bytes")
            vals = {}
            for key in fields:
                ok = all(not r["issues"] for r in samples) and all(number(q.get(key)) for q in reqs)
                if key.endswith("_s"):
                    ok = ok and all(q.get("valid_timing") for q in reqs)
                if key.endswith("_bytes"):
                    ok = ok and all(q.get("valid_io") for q in reqs)
                vals[key] = median(q[key] for q in reqs) if ok else None
            arm[f"q{idx+1}_medians"] = vals
        arm["peak_process_rss_kib"] = max(r["peak_rss_kib"] for r in samples) if all(number(r.get("peak_rss_kib")) for r in samples) else None
        arms[mode] = arm
    return {"pairs":pairs,"q2_first_visible_median_paired_reduction_percent": float(med) if med is not None else None,
            "latency_threshold_passed":med >= 30 if med is not None else None,"all_stream_outputs_match_reference": parity,
            "all_ten_answers_exact":yes_all(q.get("exact_gold") for r in rows for q in r["requests"]) if all(not r["issues"] for r in rows) else None,
            "all_ten_natural":yes_all(q.get("natural_stop") for r in rows for q in r["requests"]) if all(not r["issues"] for r in rows) else None,
            "reuse_q2_below_five_seconds":[(get_request(r,1)["first_visible_s"] < 5 if not r["issues"] and get_request(r,1).get("valid_timing") else None)
                                           for r in streams if r["mode"]=="reuse"],
            "arms":arms}


def analyze(plan_path, plan_sha, raw):
    frozen = plan_path.read_bytes()
    plan = json.loads(frozen)
    manifest = json.loads((raw/"manifest.json").read_bytes())
    ident = manifest["identity"]
    if (sha(frozen) != plan_sha or plan_sha != ident["plan_sha256"] or manifest["order"] != plan["order"]
            or any(ident[k+"_sha256"] != plan[k]["sha256"] for k in ("engine","model"))):
        raise ValueError("Frozen plan, manifest order or input fingerprint mismatch")
    attempts, rows = {}, []
    previous = datetime.fromisoformat(plan["frozen_utc"].replace("Z","+00:00"))
    boots = set()
    for cell in plan["order"]:
        data = [read_attempt(d) for d in sorted((raw/cell["id"]).glob("attempt-*")) if d.is_dir()]
        attempts[cell["id"]] = data
        r = audit(cell,data,plan,ident)
        rows.append(r)
        if r.get("guest_boot_id"):
            if r["guest_boot_id"] in boots:
                r["issues"].append("Reused guest boot ID")
            boots.add(r["guest_boot_id"])
        if r.get("host_start") and r.get("host_end"):
            start, end = [datetime.fromisoformat(r[k].replace("Z","+00:00")) for k in ("host_start","host_end")]
            if start < previous or end < start:
                r["issues"].append("Recorded times conflict with the frozen order")
            previous = max(previous,end)
    docs = {name: combined([r for r in rows if r["prompt"]==name]) for name in plan["prompts"]}
    return {"plan":plan,"manifest":manifest,"observations":rows,"per_prompt":docs,
            "primary":yes_all(v[k] for v in docs.values() for k in ("latency_threshold_passed","all_stream_outputs_match_reference")),
            "raw_attempts":attempts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,default=DEFAULT_PLAN)
    parser.add_argument("--plan-sha256",required=True)
    parser.add_argument("--raw-dir",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    s = analyze(args.plan,args.plan_sha256,args.raw_dir)
    with args.out.open("x") as f:
        json.dump(s,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")
    for n, d in s["per_prompt"].items():
        print(n, d["q2_first_visible_median_paired_reduction_percent"], d["all_stream_outputs_match_reference"], d["all_ten_answers_exact"])
    print("Joint primary",s["primary"])


if __name__ == "__main__":
    main()
