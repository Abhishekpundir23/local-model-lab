#!/usr/bin/env python3
"""Audit and summarize the eight frozen Kimi prompt-length guest runs, without inference."""
import argparse
from collections import Counter
from datetime import datetime
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import unicodedata

PLAN = Path(__file__).resolve().parents[2] / "results/kimi-guest-length-plan.json"
PLAN_SHA = "234081b32f85af71ebcf50b55a537b9c60da6bccd963443cf76b6d528f3027ec"
MEASURES = {"input_tokens": "prompt_tokens", "load_s": "load_s", "prefill_s": "prefill_s",
            "first_event_s": "wall_to_first_token_event_s", "first_visible_s": "wall_to_first_visible_text_s",
            "last_visible_update_s": "wall_to_last_visible_text_update_s", "process_wall_s": "wall_process_s",
            "decode_tokens_s": "engine_decode_tok_s", "peak_rss_kib": "peak_process_rss_kib",
            "decode_expert_read_mib": "expert_read_mib_decode"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rubric(text):
    lines = text.strip().splitlines()
    if len(lines) != 1:
        return False
    value = " ".join(unicodedata.normalize("NFKC", lines[0]).casefold().split())
    return value.removesuffix(".") == "friday, 4:30 pm, alder room"


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def read_attempt(path):
    raw, hashes = {}, {}
    for name, key in (("guest.json", "guest"), ("receipt.json", "receipt"), ("boot.log", "boot_log")):
        file = path / name
        if file.is_file():
            data = file.read_bytes()
            raw[key] = data.decode("utf-8", errors="replace") if key == "boot_log" else json.loads(data)
            hashes[name] = sha(data)
    return {"name": path.name, "sha256": hashes, **raw}


def audit(cell, attempts, plan, identity):
    row = dict(cell, issues=[], timing_issues=[], attempts=len(attempts), receipt_status=None)
    issues = row["issues"]
    def require(ok, message):
        if not ok:
            issues.append(message)
    terminal = [a for a in attempts if "receipt" in a]
    if len(terminal) != 1:
        issues.append(f"Expected one terminal receipt, found {len(terminal)}")
        return row
    a = terminal[0]
    receipt = a["receipt"]
    guest = a.get("guest", {})
    m = guest.get("measurement", {})
    log = a.get("boot_log", "")
    require(receipt.get("cell") == guest.get("cell") == cell, "Run IDs or plan cells disagree")
    require(receipt.get("identity") == identity and guest.get("plan_sha256") == identity["plan_sha256"], "Input identity mismatch")
    require(receipt.get("attempt") == a["name"], "Attempt identity mismatch")
    require(receipt.get("artifacts_sha256") == {n: a["sha256"].get(n) for n in ("guest.json", "boot.log")},
            "Guest export or boot log hash mismatch")
    require(receipt.get("status") == "complete" and receipt.get("boot_exit") == guest.get("measurement_exit") == 0
            and not guest.get("error"), "Unsuccessful guest or inference exit")
    exit_record = re.search(r"^GUEST_PROCESS_EXIT=(\d+) GUEST_CHILD_RUSAGE_MAXRSS_KIB=(\d+)", log, re.M)
    require(bool(exit_record) and int(exit_record[1]) == 0, "Boot log lacks a successful guest exit")
    require(bool(re.search(r"^Kernel command line: .*?\bmem=8192M\b", log, re.M)), "Missing 8192 MiB boot setting")
    before = guest.get("guest_before", {})
    for snap in (before, guest.get("guest_after", {})):
        mem = snap.get("memory_kib", {})
        total, avail = mem.get("MemTotal"), mem.get("MemAvailable")
        require(number(total) and 7*1024**2 < total <= 8*1024**2 and number(avail) and 0 < avail <= total,
                "Guest memory evidence outside the expected range")
        require(snap.get("logical_cpus") == 1 and snap.get("kernel") == "6.12.113"
                and mem.get("SwapTotal") == 0 and snap.get("swap_devices") == [], "Guest kernel, vCPU or swap mismatch")
    after = guest.get("guest_after", {})
    require(before.get("kernel_boot_id") == after.get("kernel_boot_id"), "Guest boot ID changed within run")
    boot_image = re.search(r"^Kernel command line: .*?\binitrd=(\S+)", log, re.M)
    row["boot_instance"] = boot_image[1] if boot_image else None
    if not row["boot_instance"]:
        issues.append("Missing per-boot initramfs path")
    row.update(guest_memory_kib=before.get("memory_kib"), guest_boot_id=before.get("kernel_boot_id"),
               host_cache_advisory=receipt.get("host_model_fadvise"), receipt_status=receipt.get("status"),
               host_start=receipt.get("host_before", {}).get("utc"), host_end=receipt.get("host_after", {}).get("utc"),
               boot_exit=receipt.get("boot_exit"), measurement_exit=guest.get("measurement_exit"),
               guest_wait4_maxrss_kib=int(exit_record[2]) if exit_record else None,
               guest_failure=guest.get("error") or receipt.get("error"),
               kernel_resource_messages=[line for line in log.splitlines() if "ran out of memory" in line.lower()
                                         or "killed process" in line.lower()][:5])
    require(type(receipt.get("host_model_fadvise", {}).get("ok")) is bool, "Missing host cache advisory outcome")
    if not m:
        issues.append("No successful model measurement export; endpoint unavailable")
        return row
    st = plan["settings"]
    streaming = cell["method"] == "stream"
    mode = "stream" if streaming else "resident"
    require(m.get("mode") == mode and m.get("model") == plan["model"]["filename"]
            and m.get("message") == plan["prompts"][cell["length"]], "Model, mode or exact prompt mismatch")
    for actual, expected in (("threads", "compute_threads"), ("n_predict", "output_cap_tokens"),
                             ("context_tokens", "context_tokens"), ("ubatch", "ubatch_tokens")):
        require(m.get(actual) == st[expected], f"Unexpected {actual}")
    cfg = dict(re.findall(r"(\w+)=([^\s]+)", " ".join(m.get("engine_config", []))))
    want = {"threads": "1", "n_ctx": "512", "n_ubatch": "16", "chatml": "1", "temp": "0", "spec": "off",
            "moe_stream": str(int(streaming)), "cache_mb": "0", "io_threads": "4" if streaming else "0"}
    if streaming:
        want.update(o_direct="0", dense_weights="anon")
        require(m.get("expert_cache_mib") == 0 and m.get("expert_opened_direct_io") is False,
                "Streaming read mode or cache size mismatch")
    require(all(cfg.get(k) == v for k, v in want.items()), "Engine configuration differs from plan")
    require(m.get("experts_dropped") == m.get("max_observed_process_swap_kib_at_token_event") ==
            m.get("host_swap_devices") == 0, "Unexpected dropped experts or process/guest swap")
    ids = m.get("output_token_ids")
    require(isinstance(ids, list) and 0 < len(ids) <= st["output_cap_tokens"]
            and all(type(i) is int and i >= 0 for i in ids), "Invalid generated token-ID sequence")
    n = m.get("prompt_tokens")
    require(type(n) is int and 0 < n <= st["context_tokens"]-st["output_cap_tokens"], "Prompt would exceed context guard")
    row.update({label: m.get(k) for label, k in MEASURES.items()})
    row.update(answer=m.get("visible_answer"), output_token_ids=ids)
    row["engine_config_sha256"] = sha("\n".join(m.get("engine_config", [])).encode())
    # predict_spec_max is an inactive capability field in these spec=off configurations.
    shared = {k: v for k, v in cfg.items() if k not in ("moe_stream", "io_threads", "predict_spec_max")}
    row["shared_engine_config_sha256"] = sha(json.dumps(shared, sort_keys=True).encode())
    row["correct_answer"] = isinstance(row["answer"], str) and rubric(row["answer"])
    row["below_cap"] = isinstance(ids, list) and 0 < len(ids) < st["output_cap_tokens"]
    row["descriptive_length_target_met"] = type(n) is int and (n < 100 if cell["length"] == "short" else 260 <= n <= 425)
    for k in ("load_s", "prefill_s", "first_event_s", "process_wall_s", "decode_tokens_s", "peak_rss_kib", "decode_expert_read_mib"):
        require(number(row[k]), f"Missing or invalid {k}")
    if not (number(row["first_event_s"]) and number(row["first_visible_s"]) and number(row["last_visible_update_s"])
            and number(row["process_wall_s"]) and row["first_event_s"] <= row["first_visible_s"] <= row["last_visible_update_s"] <= row["process_wall_s"]):
        row["timing_issues"].append("Missing or inconsistent event, visible, final-update or exit timestamps")
    idx = m.get("first_visible_event_number")
    if type(idx) is not int or not isinstance(ids, list) or not 1 <= idx <= len(ids):
        row["timing_issues"].append("Missing or invalid first-visible event number")
    return row


def make_report(raw_dir, plan_path, explicit_plan=False):
    data = plan_path.read_bytes()
    plan = json.loads(data)
    plan_hash = sha(data)
    rebuilt = False
    if plan_hash != PLAN_SHA:
        if not explicit_plan or plan_path.resolve() == PLAN.resolve():
            raise ValueError("Frozen plan SHA-256 mismatch")
        original = PLAN.read_bytes()
        if sha(original) != PLAN_SHA:
            raise ValueError("Cannot validate a replication without the unmodified frozen plan")
        reference = json.loads(original)
        candidate = plan["engine"]["sha256"]
        if not isinstance(candidate, str) or not re.fullmatch(r"[0-9a-f]{64}", candidate):
            raise ValueError("Invalid locally rebuilt engine SHA-256")
        rebuilt = candidate != reference["engine"]["sha256"]
        reference["engine"]["sha256"] = candidate
        if plan != reference:
            raise ValueError("A replication plan may change only engine.sha256")
    manifest = json.loads((raw_dir / "manifest.json").read_bytes())
    identity = manifest["identity"]
    if (manifest["order"] != plan["order"] or identity["plan_sha256"] != plan_hash
            or identity["model_sha256"] != plan["model"]["sha256"] or identity["engine_sha256"] != plan["engine"]["sha256"]):
        raise ValueError("Manifest order or pinned inputs differ from the plan")
    raw, rows = {}, []
    for c in plan["order"]:
        attempts = [read_attempt(p) for p in sorted((raw_dir/c["id"]).glob("attempt-*")) if p.is_dir()]
        raw[c["id"]] = attempts
        rows.append(audit(c, attempts, plan, identity))
    unexpected = {p.name for p in raw_dir.iterdir() if p.is_dir()} - set(raw)
    if unexpected:
        raise ValueError("Unexpected run directories: " + ", ".join(sorted(unexpected)))
    prev = None
    boot_counts = Counter(r.get("boot_instance") for r in rows)
    guest_ids = Counter(r.get("guest_boot_id") for r in rows)
    for r in rows:
        if r.get("guest_boot_id") and guest_ids[r["guest_boot_id"]] != 1:
            r["issues"].append("Guest kernel boot ID repeated")
        if r.get("boot_instance") and boot_counts[r["boot_instance"]] != 1:
            r["issues"].append("Guest boot instance repeated")
        if "host_start" in r:
            try:
                start, end = map(datetime.fromisoformat, (r["host_start"], r["host_end"]))
                if start < datetime.fromisoformat(plan["frozen_utc"]) or (prev and start < prev) or end < start:
                    r["issues"].append("Host times contradict the registered sequential order")
                prev = end
            except (TypeError, ValueError):
                r["issues"].append("Missing or invalid host timestamps")
    valid = [r for r in rows if not r["issues"]]
    if len({r["shared_engine_config_sha256"] for r in valid}) > 1:
        for r in valid:
            r["issues"].append("Common engine configuration differs across runs")
    for method in ("mmap", "stream"):
        group = [r for r in valid if r["method"] == method]
        if len({r["engine_config_sha256"] for r in group}) > 1:
            for r in group:
                r["issues"].append("Full engine configuration differs within method")
    integrity = {}
    for length in ("short", "long"):
        group = [r for r in rows if r["length"] == length]
        counts = {r["input_tokens"] for r in group if not r["issues"]}
        if len(counts) > 1:
            for r in group:
                r["issues"].append("Rendered token count varies for an identical prompt")
        if any(r["issues"] for r in group):
            same_ids = None
        else:
            same_ids = all(r["output_token_ids"] == group[0]["output_token_ids"] for r in group)
        integrity[length] = {"all_four_token_sequences_equal": same_ids, "all_four_completed_matching_correct_answers":
                             None if same_ids is None else same_ids and all(r["correct_answer"] and r["below_cap"] for r in group)}
    cells = {}
    for method in ("mmap", "stream"):
        cells[method] = {}
        for length in ("short", "long"):
            group = [r for r in rows if (r["method"], r["length"]) == (method, length)]
            valid = [r for r in group if not r["issues"]]
            timed = [r for r in valid if not r["timing_issues"]]
            summary = {"run_ids": [r["id"] for r in group], "valid_runs": len(valid), "valid_first_visible_runs": len(timed),
                       "first_visible_observations_s": [r.get("first_visible_s") for r in group],
                       "valid_correct_answers": sum(r["correct_answer"] for r in valid),
                       "valid_below_cap": sum(r["below_cap"] for r in valid)}
            summary["terminal_receipts"] = dict(Counter(r["receipt_status"] for r in group if r["receipt_status"]))
            child_peaks = [r["guest_wait4_maxrss_kib"] for r in group if r.get("guest_wait4_maxrss_kib") is not None]
            summary["max_guest_wait4_rss_kib_all_terminal_runs"] = max(child_peaks) if child_peaks else None
            for key in MEASURES:
                eligible = timed if key in ("first_visible_s", "last_visible_update_s") else valid
                summary["median_" + key] = (float(median(Decimal(str(r[key])) for r in eligible))
                                            if len(eligible) == 2 else None)
            summary["max_peak_rss_kib"] = max(r["peak_rss_kib"] for r in valid) if len(valid) == 2 else None
            cells[method][length] = summary
    # All stopwatch values are recorded to four decimal places. Decimal arithmetic avoids
    # a floating-point subtraction changing a strictly greater test at exactly 10 seconds.
    def visible(method, length):
        c = cells[method][length]
        if c["valid_first_visible_runs"] == 2:
            return median(Decimal(str(v)) for v in c["first_visible_observations_s"])
        return None

    primary = {}
    for method in cells:
        a, b = (visible(method, k) for k in ("long", "short"))
        delta = None if a is None or b is None else a - b
        primary[method] = {"long_minus_short_s": None if delta is None else float(delta), "exceeds_10_seconds": None if delta is None else delta > 10}
    decisions = [p["exceeds_10_seconds"] for p in primary.values()]
    joint = None if None in decisions else all(decisions)
    baseline, stream = (visible(k, "long") for k in ("mmap", "stream"))
    diff = None if baseline is None or stream is None else baseline - stream
    pct = None if diff is None or baseline == 0 else 100 * diff / baseline
    return {"schema_version": 1, "plan_sha256": plan_hash, "original_frozen_plan_sha256": PLAN_SHA,
            "local_engine_rebuild": rebuilt, "manifest": manifest, "observations": rows, "cells": cells,
            "integrity": integrity, "primary_by_method": primary, "joint_primary_met": joint,
            "secondary_long": {"mmap_median_s": cells["mmap"]["long"]["median_first_visible_s"],
                               "stream_median_s": cells["stream"]["long"]["median_first_visible_s"],
                               "mmap_minus_stream_s": None if diff is None else float(diff),
                               "stream_reduction_percent": None if pct is None else float(pct),
                               "at_least_20_percent": None if pct is None else 5 * diff >= baseline},
            "notes": [*plan["limits"], "All cell medians require both valid repetitions. Timings are independent of answer correctness.",
                      "Earliest token event, first visible text, final visible update and process exit are separate clocks from process launch.",
                      "Successful termination below the cap is the EOG inference for this noninteractive run. EOG is tested before emission, so there is no EOS ID in the progress stream.",
                      "Guest init wait4 reports a maximum individual child/descendant RSS, including failed runs. It does not sum processes. Model-process peak RSS comes from successful model exports.",
                      "expert_read_mib_decode counts requested expert bytes. The mmap counter does not measure page-fault I/O.",
                      "Only complete receipts count toward endpoints. Full raw attempts and boot logs follow."], "raw_attempts": raw}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", required=True, type=Path, help="length_trial.py output directory")
    p.add_argument("--plan", type=Path, help="explicit copy of the frozen plan; only the native engine SHA-256 may change")
    p.add_argument("--out", type=Path, required=True, help="new combined JSON with observations, checks, and raw attempts")
    args = p.parse_args()
    report = make_report(args.raw_dir, args.plan or PLAN, explicit_plan=args.plan is not None)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    for method, lengths in report["cells"].items():
        for length, cell in lengths.items():
            print(method, length, "valid visible observations", cell["valid_first_visible_runs"], "/ 2; median seconds", cell["median_first_visible_s"])
    print("Primary differences:", report["primary_by_method"], "Joint:", report["joint_primary_met"])
    print("Secondary:", report["secondary_long"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as exc:
        raise SystemExit(str(exc))
