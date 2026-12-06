#!/usr/bin/env python3
"""Audit the frozen Kimi 16/64-token microbatch trial and combine its original exports."""
import argparse
from collections import Counter
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path
import re
from statistics import median

from length_summary import number, sha

PLAN = Path(__file__).resolve().parents[2] / "results/kimi-prefill-batch-plan.json"
PLAN_SHA = "f9da18d71aae450e8db0403e2585d14522bab16b2794eb33bd7d2d8e4f393755"


def read_attempt(path):
    record = {"name": path.name, "sha256": {}}
    for name, key in (("guest.json", "guest"), ("receipt.json", "receipt"), ("boot.log", "boot_log")):
        source = path / name
        if source.is_file():
            raw = source.read_bytes()
            record["sha256"][name] = sha(raw)
            # Retain nonstandard JSON metrics such as NaN as their original spelling.
            # They cannot supply a numeric endpoint or invalidate serialization of other runs.
            record[key] = raw.decode("utf-8", errors="replace") if key == "boot_log" else json.loads(raw, parse_constant=str)
    return record


def yes_all(items):
    """A missing observation leaves a registered conjunction unassessed."""
    values = list(items)
    return None if not values or None in values else all(values)


def valid_ids(ids):
    return isinstance(ids, list) and bool(ids) and all(type(i) is int and i >= 0 for i in ids)


def single(c, kind, attempts, identity, plan):
    row = {**c, "kind": kind, "issues": [], "receipt_status": None}
    def check(ok, problem):
        if not ok:
            row["issues"].append(problem)
    reports = [a for a in attempts if "receipt" in a]
    if len(reports) != 1:
        check(False, f"Expected one terminal receipt, found {len(reports)}")
        return row
    a = reports[0]
    r, g = a["receipt"], a.get("guest", {})
    m, boot = g.get("measurement", {}), a.get("boot_log", "")
    streamed = kind == "guest"
    before, after = g.get("guest_before", {}), g.get("guest_after", {})
    row.update(receipt_status=r.get("status"), host_start=r.get("host_before", {}).get("utc"),
               host_end=r.get("host_after", {}).get("utc"), model_file_advice=r.get("host_model_fadvise"),
               failure=g.get("error") or r.get("error"), guest_boot_id=before.get("kernel_boot_id") if streamed else None)
    check(r.get("cell") == g.get("cell") == c and r.get("kind") == g.get("kind") == kind, "Wrong run ID, shape or mode")
    check(r.get("identity") == identity and g.get("plan_sha256") == identity["plan_sha256"], "Input identity mismatch")
    check(r.get("attempt") == a["name"] and r.get("artifacts_sha256") ==
          {k: a["sha256"].get(k) for k in ("guest.json", "boot.log")}, "Attempt name or artifact hash mismatch")
    check(r.get("status") == "complete" and r.get("boot_exit") == g.get("measurement_exit") == 0 and not g.get("error"),
          "Unsuccessful receipt, host wrapper or model measurement")
    check(type(r.get("host_model_fadvise", {}).get("ok")) is bool, "Missing host file-cache advisory")
    if streamed:
        check(bool(re.search(r"^Kernel command line: .*?\bmem=8192M\b", boot, re.M)) and
              bool(re.search(r"^GUEST_PROCESS_EXIT=0\b", boot, re.M)), "Missing successful 8 GiB guest boot/exit")
        for snap in (before, after):
            mem = snap.get("memory_kib", {})
            check(snap.get("kernel") == "6.12.113" and snap.get("logical_cpus") == 1 and mem.get("SwapTotal") == 0
                  and snap.get("swap_devices") == [] and 7 * 1024**2 < mem.get("MemTotal", 0) <= 8 * 1024**2,
                  "Guest CPU, kernel, assigned memory or swap mismatch")
        check(bool(row["guest_boot_id"]) and row["guest_boot_id"] == after.get("kernel_boot_id"), "Missing or changing guest boot ID")
    if not m:
        check(False, "No raw model measurement")
        return row
    expected = plan["prompts"][c["prompt"]]
    cfg = dict(re.findall(r"(\w+)=([^\s]+)", " ".join(m.get("engine_config", []))))
    cap, n, ids = m.get("n_predict"), m.get("prompt_tokens"), m.get("output_token_ids")
    check(m.get("model") == plan["model"]["filename"] and m.get("message") == expected["message"]
          and m.get("mode") == ("stream" if streamed else "resident"), "Wrong model, document or execution mode")
    check(m.get("threads") == 1 and m.get("context_tokens") == 512 and m.get("ubatch") == c["ubatch"]
          and m.get("runtime_batch_limits") == {"n_batch": 512, "n_ubatch": c["ubatch"]}, "Incorrect runtime thread/context/microbatch shape")
    check(type(cap) is int and cap == plan["settings"]["generate"] and type(n) is int and 0 < n <= 512 - cap,
          "Generation budget or rendered prompt length mismatch")
    ids_ok = valid_ids(ids) and type(cap) is int and len(ids) <= cap
    want = {"n_expert_used": "6", "threads": "1", "n_ctx": "512", "n_ubatch": str(c["ubatch"]), "chatml": "1", "temp": "0", "spec": "off",
            "moe_stream": str(int(streamed)), "io_threads": "4" if streamed else "0", "cache_mb": "0"}
    if streamed:
        want.update(o_direct="0", dense_weights="anon")
        check(m.get("expert_cache_mib") == 0 and m.get("expert_opened_direct_io") is False,
              "Invalid streaming cache or expert read mode")
        check(m.get("max_observed_process_swap_kib_at_token_event") == m.get("host_swap_devices") == 0,
              "Observed guest/process swap")
    check(m.get("experts_dropped") == 0 and all(cfg.get(k) == v for k, v in want.items()), "Unexpected engine configuration/routing")
    row["shared_config"] = {k: v for k, v in cfg.items() if k not in ("n_ubatch", "moe_stream", "io_threads", "predict_spec_max")}
    t = [m.get(k) for k in ("wall_to_first_token_event_s", "wall_to_first_visible_text_s",
                            "wall_to_last_visible_text_update_s", "wall_process_s")]
    idx = m.get("first_visible_event_number")
    latency_valid = (all(number(v) for v in t) and 0 < t[0] <= t[1] <= t[2] <= t[3]
                     and type(idx) is int and idx >= 1 and (not valid_ids(ids) or idx <= len(ids)))
    prefill, decode = m.get("expert_prefill_read_bytes"), m.get("expert_read_bytes_by_output_token")
    read_valid = type(prefill) is int and prefill >= 0
    decode_valid = (isinstance(decode, list) and valid_ids(ids) and len(decode) == len(ids)
                    and all(type(v) is int and v >= 0 for v in decode) and number(m.get("expert_read_mib_decode"))
                    and abs(sum(decode) / 2**20 - m["expert_read_mib_decode"]) <= .051)
    answer = m.get("visible_answer")
    row.update(prompt_tokens=n, output_tokens=len(ids) if ids_ok else None, output_token_ids=ids, answer=answer, ids_valid=ids_ok, answer_correct=answer.strip() == expected["expected"] if isinstance(answer, str) else None,
               natural_stop=len(ids) < cap if ids_ok else None,
               load_s=m.get("load_s"), prefill_s=m.get("prefill_s"), prefill_expert_bytes=prefill,
               decode_expert_bytes=sum(decode) if decode_valid else None, reported_decode_expert_mib=m.get("expert_read_mib_decode"),
               read_counter_valid=read_valid, decode_counter_valid=decode_valid, latency_valid=latency_valid,
               first_event_s=t[0], first_visible_s=t[1], last_visible_update_s=t[2], process_wall_s=t[3],
               peak_rss_kib=m.get("peak_process_rss_kib"), sampled_process_swap_kib=m.get("max_observed_process_swap_kib_at_token_event"),
               decode_tokens_per_s=m.get("engine_decode_tok_s"), runtime_limits=m.get("runtime_batch_limits"))
    return row


def fraction(value):
    return Fraction(str(value))


def reduction(baseline, candidate):
    if baseline is None or candidate is None or baseline <= 0:
        return None
    return 100 * (1 - candidate / baseline)


def as_float(v):
    return float(v) if v is not None else None


def same(rows):
    if any(r["issues"] or not r.get("ids_valid") for r in rows):
        return None
    return all(r["output_token_ids"] == rows[0]["output_token_ids"] for r in rows)


def summarize(prompt, rows):
    group = [r for r in rows if r["prompt"] == prompt]
    guests = [r for r in group if r["kind"] == "guest"]
    native = {r["ubatch"]: r for r in group if r["kind"] == "native"}
    by_shape, prefill_medians = {}, {}
    for size in (16, 64):
        samples = [r for r in guests if r["ubatch"] == size]
        for r in samples:
            r["same_shape_ref_id"] = native[size]["id"]
            r["same_shape_ids_match_reference"] = same([r, native[size]])
        ratios = [Fraction(r["prefill_expert_bytes"], r["prompt_tokens"]) if not r["issues"]
                  and r.get("read_counter_valid") else None for r in samples]
        prefill_medians[size] = median(ratios) if None not in ratios else None
        by_shape[str(size)] = {"run_ids": [r["id"] for r in samples], "prefill_bytes_per_input_token": list(map(as_float, ratios)),
                               "median_prefill_bytes_per_input_token": as_float(prefill_medians[size])}
        for field in ("load_s", "prefill_s", "first_visible_s", "last_visible_update_s", "process_wall_s",
                      "peak_rss_kib", "decode_expert_bytes", "decode_tokens_per_s"):
            values = [r.get(field) for r in samples]
            usable = all(not r["issues"] for r in samples) and all(number(v) for v in values)
            if field in ("first_visible_s", "last_visible_update_s"):
                usable = usable and all(r.get("latency_valid") for r in samples)
            by_shape[str(size)]["median_" + field] = as_float(median(map(fraction, values))) if usable else None
    pairs, changes = [], []
    for rep in (1, 2):
        a, b = sorted((r for r in guests if r["repeat"] == rep), key=lambda r: r["ubatch"])
        t = [fraction(r["first_visible_s"]) if not r["issues"] and r.get("latency_valid") else None for r in (a, b)]
        reduction_pct = reduction(*t)
        changes.append(reduction_pct)
        pairs.append({"repeat": rep, "ids": [a["id"], b["id"]], "size16_first_visible_s": as_float(t[0]),
                      "size64_first_visible_s": as_float(t[1]), "reduction_percent": as_float(reduction_pct)})
    latency = median(changes) if None not in changes else None
    reads = reduction(prefill_medians[16], prefill_medians[64])
    return {"guest_cells": by_shape, "paired_guest_latency": pairs,
            "prefill_bytes_per_input_token_reduction_percent": as_float(reads),
            "read_threshold_at_least_25_percent": None if reads is None else reads >= 25,
            "median_paired_first_visible_reduction_percent": as_float(latency),
            "latency_threshold_at_least_15_percent": None if latency is None else latency >= 15,
            "four_guest_ids_match_same_shape_references": yes_all(r["same_shape_ids_match_reference"] for r in guests),
            "all_six_ids_equal_across_shapes": same(group),
            "all_six_naturally_completed": yes_all(r.get("natural_stop") if not r["issues"] else None for r in group),
            "all_six_exact_gold": yes_all(r.get("answer_correct") if not r["issues"] else None for r in group)}


def analyze(raw_dir, plan_path):
    payload = plan_path.read_bytes()
    if sha(payload) != PLAN_SHA:
        raise ValueError("Plan SHA-256 does not match the frozen protocol")
    plan = json.loads(payload)
    manifest = json.loads((raw_dir / "manifest.json").read_bytes())
    ident = manifest["identity"]
    kinds = ("native", "guest")
    planned = [(kind, c) for kind in kinds for c in plan[kind + "_order"]]
    if (any(manifest[k + "_order"] != plan[k + "_order"] for k in kinds) or manifest["order"] != [c for _, c in planned]
        or ident["plan_sha256"] != PLAN_SHA or ident["engine_sha256"] != plan["engine"]["sha256"]
        or ident["model_sha256"] != plan["model"]["sha256"]):
        raise ValueError("Manifest order or input hashes differ from the frozen plan")
    unexpected = {p.name for p in raw_dir.iterdir() if p.is_dir()} - {c["id"] for _, c in planned}
    if unexpected:
        raise ValueError("Unexpected cell directories: " + ", ".join(sorted(unexpected)))
    rows, raw = [], {}
    for kind, c in planned:
        attempts = [read_attempt(p) for p in sorted((raw_dir / c["id"]).glob("attempt-*")) if p.is_dir()]
        raw[c["id"]] = attempts
        rows.append(single(c, kind, attempts, ident, plan))
    boots = Counter(r.get("guest_boot_id") for r in rows if r["kind"] == "guest")
    previous = datetime.fromisoformat(plan["frozen_utc"])
    for r in rows:
        if r.get("guest_boot_id") and boots[r["guest_boot_id"]] != 1:
            r["issues"].append("Guest boot ID reused")
        if r["receipt_status"] is None:
            continue
        try:
            started, ended = (datetime.fromisoformat(r[k]) for k in ("host_start", "host_end"))
            if started < previous or ended < started:
                r["issues"].append("Receipt times conflict with the registered run order")
            previous = max(previous, ended)
        except (TypeError, ValueError):
            r["issues"].append("Invalid receipt timestamps")
    valid = [r for r in rows if not r["issues"]]
    if len({json.dumps(r["shared_config"], sort_keys=True) for r in valid}) > 1:
        for r in valid:
            r["issues"].append("Common engine configuration varies beyond the registered factors")
    for name in plan["prompts"]:
        doc = [r for r in valid if r["prompt"] == name]
        if len({r["prompt_tokens"] for r in doc}) > 1:
            for r in doc:
                r["issues"].append("Rendered input size varies for the same document")
    for r in rows:
        r.pop("shared_config", None)
        if r.get("prompt_tokens") is not None:
            low, high = plan["settings"]["target_rendered_input_tokens"]
            r["within_descriptive_input_target"] = low <= r["prompt_tokens"] <= high
    docs = {name: summarize(name, rows) for name in plan["prompts"]}
    def both(k):
        return yes_all(d[k] for d in docs.values())
    reads = both("read_threshold_at_least_25_percent")
    same_shape = both("four_guest_ids_match_same_shape_references")
    paired = both("latency_threshold_at_least_15_percent")
    cross_shape = both("all_six_ids_equal_across_shapes")
    natural = both("all_six_naturally_completed")
    return {"schema_version": 1, "plan_sha256": PLAN_SHA, "manifest": manifest, "observations": rows, "by_prompt": docs,
            "registered": {"both_read_thresholds": reads, "all_8_guest_ids_match_same_shape_reference": same_shape,
                          "primary": yes_all([reads, same_shape]), "both_paired_latency_thresholds": paired,
                          "all_six_ids_equal_per_prompt": cross_shape, "all_12_naturally_completed": natural,
                          "secondary": yes_all([paired, cross_shape, natural]), "all_12_exact_gold": both("all_six_exact_gold")},
            "notes": plan["limits"] + ["First-visible time starts at model process launch after guest boot. Last visible update and process exit are reported separately.",
                    "Native reference latency and reader counts are excluded from all guest comparisons. Native mmap has no routed-expert reader byte counter.",
                    "Raw attempts below contain commands, cache advice, system snapshots, exact output IDs, read counters, errors and boot logs."],
            "raw_attempts": raw}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--out", type=Path, required=True, help="new combined JSON output file")
    args = p.parse_args()
    result = analyze(args.raw_dir, args.plan)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    for name, doc in result["by_prompt"].items():
        print(name, "read reduction %", doc["prefill_bytes_per_input_token_reduction_percent"],
              "paired visible latency reduction %", doc["median_paired_first_visible_reduction_percent"])
    print(json.dumps(result["registered"], indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc))
