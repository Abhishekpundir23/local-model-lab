#!/usr/bin/env python3
"""Score the preregistered live experiment for eight-token cache admission."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import median

FROZEN_PLAN = Path(__file__).resolve().parents[1] / "results" / "kimi-admission-live-plan.json"
FROZEN_SHA = "6f6554b683f84c722bfd13b809f00ce9874feb11d50d2279a5a98a30ea501af2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def collect(directory, cell, identity):
    attempts = []
    problems = []
    for folder in sorted((directory / cell["id"]).glob("attempt-*")):
        attempt = {"name": folder.name}
        errors = []
        for name in ("start.json", "receipt.json", "measurement.json", "stderr.log", "engine.stdout", "engine.stderr", "engine.csv"):
            path = folder / name
            if path.is_file():
                raw = path.read_text(errors="replace")
                if name.endswith(".json"):
                    try:
                        attempt[name] = json.loads(raw)
                    except json.JSONDecodeError:
                        attempt[name + "_raw"] = raw
                        errors.append(f"Unreadable JSON in {name}")
                else:
                    attempt[name] = raw
        receipt = attempt.get("receipt.json", {})
        if receipt.get("cell") != cell:
            errors.append("Receipt does not identify the planned cell")
        for point in ("host_before", "host_after"):
            meta = receipt.get(point, {})
            cpu = (meta.get("cgroup_cpu_max") or "").split()
            four_cores = len(cpu) == 2 and all(n.isdecimal() for n in cpu) and int(cpu[0]) == 4*int(cpu[1])
            if not four_cores or meta.get("cgroup_memory_max") != str(16*2**30) or meta.get("swap_devices") != []:
                errors.append(f"Host quota, RAM cap or swap differs from the registered host at {point}")
        if receipt.get("cache_advice", {}).get("ok") is not True or receipt.get("exit_status") != 0:
            errors.append("Missing successful file-cache advice or process exit")
        if not {"measurement.json","engine.stdout","engine.stderr","engine.csv"} <= receipt.get("artifacts_sha256", {}).keys():
            errors.append("Required raw evidence missing from receipt")
        for name, digest in receipt.get("artifacts_sha256", {}).items():
            path = folder / name
            if not path.is_file() or sha(path) != digest:
                errors.append(f"Artifact hash mismatch for {name}")
        if receipt.get("identity") != identity:
            errors.append("Input identity differs from manifest")
        if receipt.get("status") != "complete" or not attempt.get("measurement.json"):
            errors.append("Incomplete measurement")
        attempt["issues"] = errors
        attempts.append(attempt)
    good = [attempt for attempt in attempts if not attempt["issues"]]
    if len(good) != 1:
        problems.append("Expected exactly one complete, validated attempt")
    return (good[0]["measurement.json"] if len(good) == 1 else {}), attempts, problems


def cell_summary(cell, m, prompt, issues, settings):
    row = {**cell, "issues": issues, "read_issues": [], "timing_issues": [], "admission_issues": []}
    if not m:
        return row
    ids = m.get("output_token_ids")
    gold = prompt["expected"]
    answer = m.get("visible_answer")
    if (m.get("message") != prompt["message"] or m.get("mode") != cell["mode"]
            or m.get("model") != "Kimi-VL-A3B-Instruct.Q4_K_M.gguf"
            or m.get("requested_drop_model_file_cache") is not True):
        issues.append("Incorrect execution mode or message")
    cap = settings["generate"]
    ubatch = settings["ubatch"]
    if m.get("threads") != 4 or m.get("context_tokens") != 512 or m.get("n_predict") != cap or m.get("ubatch") != ubatch:
        issues.append("Unexpected compute settings")
    if m.get("runtime_batch_limits") != {"n_batch": 512, "n_ubatch": ubatch} or m.get("experts_dropped") != 0:
        issues.append("Unexpected batch or routing configuration")
    cfg = dict(word.split("=", 1) for line in m.get("engine_config", [])
               for word in line.split() if "=" in word)
    stream = cell["mode"] == "stream"
    expected = {"temp": "0", "chatml": "1", "spec": "off", "n_expert_used": "6",
                "n_ctx": "512", "n_ubatch": str(ubatch), "threads": "4", "moe_stream": str(int(stream))}
    if stream:
        expected.update(dense_weights="anon", io_threads="4", o_direct="1", cache_mb="2048")
    if not all(cfg.get(k) == v for k, v in expected.items()):
        issues.append("Engine configuration disagrees with registered settings")
    if m.get("host_swap_devices") != 0 or m.get("max_observed_process_swap_kib_at_token_event") != 0:
        issues.append("Unexpected host or sampled process swap")
    if not (type(m.get("prompt_tokens")) is int and 0 < m["prompt_tokens"] <= 512-cap):
        issues.append("Missing rendered token count or inadequate context")
    if not isinstance(ids, list) or not 0 < len(ids) <= cap or not all(type(v) is int and v >= 0 for v in ids):
        issues.append("Missing or inconsistent emitted token vector")
        ids = []
    times = [m.get(k) for k in ("wall_to_first_visible_text_s", "wall_to_last_visible_text_update_s", "wall_process_s")]
    if not all(number(v) and v > 0 for v in times) or times != sorted(times):
        row["timing_issues"].append("Missing or inconsistent timing record")
    row.update(token_ids=ids, tokens=len(ids), raw_answer=answer, exact_gold=answer.strip() == gold if isinstance(answer, str) else None,
               natural=bool(ids) and len(ids) < cap, first_visible_s=times[0],
               last_visible_s=times[1], process_wall_s=times[2], prefill_s=m.get("prefill_s"),
               peak_rss_kib=m.get("peak_process_rss_kib"), prompt_tokens=m.get("prompt_tokens"),
               load_s=m.get("load_s"), decode_tokens_per_s=m.get("engine_decode_tok_s"),
               process_input_blocks_512b=m.get("filesystem_input_blocks_512b"),
               sampled_process_swap_kib=m.get("max_observed_process_swap_kib_at_token_event"))
    if stream:
        if (m.get("expert_cache_mib") != 2048 or m.get("expert_opened_direct_io") is not True
                or m.get("expert_cache_policy") != cell["policy"]):
            issues.append("Wrong resident expert budget, read mode or cache policy")
        reads = m.get("expert_read_bytes_by_output_token")
        if not ids or not isinstance(reads, list) or len(reads) != len(ids) or not all(type(b) is int and b >= 0 for b in reads):
            row["read_issues"].append("Missing or inconsistent per-step read counters")
        else:
            row["decode_read_bytes"] = sum(reads)
            row["bytes_per_emitted_step"] = sum(reads) / len(ids)
            reported_mib = m.get("expert_read_mib_decode")
            if not number(reported_mib) or abs(sum(reads)/2**20 - reported_mib) > 0.051:
                row["read_issues"].append("CSV read counters disagree with decode summary")
            if settings.get("admission_scope") == "decode_only":
                row["decode_windows"] = {
                    name: {"steps": len(window), "read_bytes": sum(window)}
                    for name, window in (("steps_1_to_8", reads[:8]), ("steps_9_to_end", reads[8:]))
                }
        row["prefill_read_bytes"] = m.get("expert_prefill_read_bytes")
        if cell["policy"] in ("slru8", "lru8-decode"):
            counters = m.get("admission", {})
            pre = counters.get("prefill", {})
            end = counters.get("complete", {})
            valid = all(type(part.get(k)) is int and part[k] >= 0 for part in (pre, end)
                        for k in ("steps", "bypasses", "peak_transient_bytes"))
            row["admission"] = counters
            keys = ("steps", "bypasses", "peak_transient_bytes")
            if valid and cell["policy"] == "lru8-decode":
                valid = (all(pre[k] == 0 for k in keys) and end["steps"] == len(ids)
                         and end["bypasses"] > 0 and end["peak_transient_bytes"] > 0)
            elif valid:
                valid = (pre["steps"] == m.get("prompt_tokens") and end["steps"] == pre["steps"] + len(ids)
                         and 0 < pre["bypasses"] <= end["bypasses"]
                         and 0 < pre["peak_transient_bytes"] <= end["peak_transient_bytes"])
            if not valid:
                row["admission_issues"].append("Native counters do not confirm active bypass and the registered forward clock")
    return row


def score(plan_path, raw_dir, expected_sha=FROZEN_SHA):
    plan = read(plan_path)
    manifest = read(raw_dir / "manifest.json")
    identity = manifest["identity"]
    if sha(plan_path) != expected_sha or identity["plan_sha256"] != expected_sha or manifest["order"] != plan["order"]:
        raise ValueError("Frozen plan and manifest disagree")
    settings = plan["settings"]
    decode_only = settings.get("admission_scope") == "decode_only"
    baseline_policy, candidate_policy = ("lru", "lru8-decode") if decode_only else ("slru", "slru8")
    for name in ("engine", "model"):
        if identity[name+"_sha256"] != plan[name]["sha256"]:
            raise ValueError(name+" fingerprint differs from plan")
    observations = []
    attempts = {}
    previous_end = datetime.fromisoformat(plan["frozen_utc"].replace("Z", "+00:00"))
    for cell in plan["order"]:
        model, raw, issues = collect(raw_dir, cell, identity)
        for attempt in raw:
            receipt = attempt.get("receipt.json", {})
            if not receipt:
                continue
            try:
                start = datetime.fromisoformat(receipt["host_before"]["utc"])
                end = datetime.fromisoformat(receipt["host_after"]["utc"])
                if not previous_end <= start <= end:
                    issues.append("Attempt times disagree with the registered run order")
                previous_end = max(previous_end, end)
            except (KeyError, TypeError, ValueError):
                issues.append("Invalid recorded attempt timestamps")
        observations.append(cell_summary(cell, model, plan["prompts"][cell["prompt"]], issues, settings))
        attempts[cell["id"]] = raw
    results = {}
    for name in plan["prompts"]:
        rows = [r for r in observations if r["prompt"] == name]
        ref, = [r for r in rows if r["kind"] == "native"]
        pairs = []
        changes = []
        for repeat in (1, 2):
            baseline, = [r for r in rows if r["repeat"] == repeat and r["policy"] == baseline_policy]
            candidate, = [r for r in rows if r["repeat"] == repeat and r["policy"] == candidate_policy]
            if (baseline["issues"] or candidate["issues"] or baseline["read_issues"] or candidate["read_issues"]
                    or (not decode_only and candidate["admission_issues"])
                    or baseline.get("bytes_per_emitted_step", 0) <= 0):
                change = None
            else:
                change = 100 * (1 - Fraction(candidate["decode_read_bytes"] * baseline["tokens"],
                                             baseline["decode_read_bytes"] * candidate["tokens"]))
            changes.append(change)
            pairs.append({"repeat": repeat, "baseline": baseline["id"], "candidate": candidate["id"],
                          "decode_read_reduction_percent": float(change) if change is not None else None})
            if decode_only:
                comparable = change is not None and baseline["token_ids"] == candidate["token_ids"]
                pairs[-1]["decode_windows"] = (
                    {r["policy"]: r["decode_windows"] for r in (baseline, candidate)} if comparable else None
                )
        read_change = median(changes) if None not in changes else None
        parity = all(r["token_ids"] == ref["token_ids"] for r in rows) if all(not r["issues"] for r in rows) else None
        for r in rows:
            if r["mode"] == "stream":
                r["same_reference_ids"] = (r["token_ids"] == ref["token_ids"]
                                           if not r["issues"] and not ref["issues"] else None)
        arms = {}
        for policy in (baseline_policy, candidate_policy):
            arm = [r for r in rows if r["policy"] == policy]
            arm_medians = {}
            for field in ("bytes_per_emitted_step", "decode_read_bytes", "prefill_read_bytes", "first_visible_s",
                          "last_visible_s", "process_wall_s", "prefill_s", "peak_rss_kib", "sampled_process_swap_kib",
                          "decode_tokens_per_s", "process_input_blocks_512b"):
                valid = len(arm) == 2 and all(not r["issues"] and number(r.get(field)) for r in arm)
                if field in ("bytes_per_emitted_step", "decode_read_bytes"):
                    valid = valid and all(not r["read_issues"] for r in arm)
                if field in ("first_visible_s", "last_visible_s", "process_wall_s"):
                    valid = valid and all(not r["timing_issues"] for r in arm)
                arm_medians[field] = median(r[field] for r in arm) if valid else None
            arms[policy] = arm_medians
        results[name] = {"pairs": pairs, "median_paired_decode_read_reduction_percent": float(read_change) if read_change is not None else None,
                         "arm_medians": arms, "numeric": None if read_change is None else read_change >= 5,
                         "token_equivalence": parity, "correct_answers": sum(r.get("exact_gold") is True for r in rows),
                         "naturally_completed": sum(r.get("natural") is True for r in rows)}
        if decode_only:
            streams = [r for r in rows if r["mode"] == "stream"]
            candidates = [r for r in streams if r["policy"] == candidate_policy]
            prefills = [r.get("prefill_read_bytes") for r in streams]
            results[name]["equal_positive_prefill_reads"] = (
                len(set(prefills)) == 1 and prefills[0] > 0 if all(not r["issues"] for r in streams)
                and all(type(v) is int and v >= 0 for v in prefills) else None
            )
            results[name]["candidate_phase_counters_valid"] = (
                all(not r["admission_issues"] for r in candidates) if all(not r["issues"] for r in candidates) else None
            )
            results[name]["same_rendered_length"] = (
                len({r["prompt_tokens"] for r in rows}) == 1 if all(not r["issues"] for r in rows) else None
            )
    criteria = ["numeric", "token_equivalence"]
    if decode_only:
        criteria.extend(["equal_positive_prefill_reads", "candidate_phase_counters_valid"])
    checks = [r[key] for r in results.values() for key in criteria]
    outcome = False if False in checks else None if None in checks else True
    return {"plan": plan, "manifest": manifest, "observations": observations,
            "per_prompt": results, "primary": outcome, "raw_attempts": attempts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=FROZEN_PLAN, type=Path)
    parser.add_argument("--plan-sha256", default=FROZEN_SHA, help="digest recorded before the first scored run")
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = score(args.plan, args.raw_dir, args.plan_sha256)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    for prompt, r in report["per_prompt"].items():
        print(prompt, "median reduction %", r["median_paired_decode_read_reduction_percent"],
              "token equivalence", r["token_equivalence"], "exact gold", r["correct_answers"])
    print("Joint primary", report["primary"])


if __name__ == "__main__":
    main()
