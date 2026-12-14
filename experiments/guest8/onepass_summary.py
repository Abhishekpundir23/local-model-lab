#!/usr/bin/env python3
"""Score Kimi single-pass prompt processing against smaller batches and guest mmap."""
import argparse
from fractions import Fraction
import json
from math import gcd
from pathlib import Path
import re
from statistics import median

from layer2_summary import SMALL_BYTES, LARGE_BYTES, ONE_PER_LAYER, PLAIN_STEP
from ngram_summary import demand, read_study
from prefill_batch_summary import as_float, fraction, number, reduction, yes_all

PLAN = Path(__file__).resolve().parents[2] / "results/kimi-onepass-plan.json"
FULL_PASS = 64 * ONE_PER_LAYER  # Every expert in every routed layer, once.
GUEST_MODES = ("stream64", "stream512", "mmap512")
THRESHOLDS = {"prefill_bytes_per_input_token": 70, "first_visible": 15, "first_visible_vs_mmap": 10}


def validate_design(plan):
    cfg, prompts, order = plan["settings"], plan["prompts"], plan["order"]
    demand(cfg.get("onepass") is True and cfg["ubatches"] == [64, 512] and len(prompts) == 2
           and cfg["prefill_byte_ceiling"] == FULL_PASS and cfg["plain_decode_bytes_per_id"] == PLAIN_STEP
           and [cfg[k] for k in ("context", "generate", "threads", "io_threads", "cache_mib")] == [512, 64, 1, 4, 0],
           "Wrong one-pass configuration")
    expected = {(p, "native", mode, 0) for p in prompts for mode in ("mmap64", "mmap512")}
    expected.update((p, "guest", mode, rep) for p in prompts for mode in GUEST_MODES for rep in (1, 2))
    demand(len(order) == len({c["id"] for c in order}) == len(expected)
           and {(c["prompt"], c["kind"], c["mode"], c["repeat"]) for c in order} == expected
           and all(c["ubatch"] == (512 if c["mode"].endswith("512") else 64) for c in order),
           "Expected four native controls and twelve matched guests")


def annotate(row, attempts):
    """Keep partial diagnostics, including failures that cannot contribute scores."""
    row["host_input_blocks_512b"] = (row.get("host_child_usage") or {}).get("input_blocks_512b")
    for a in attempts:
        if "receipt" not in a:
            continue
        peak = re.search(r"\bGUEST_CHILD_RUSAGE_MAXRSS_KIB=(\d+)", a.get("boot_log", ""))
        if peak:
            row["guest_command_peak_rss_kib"] = int(peak[1])
        guest = a.get("guest", {})
        if row["issues"] and "failure" in guest.get("engine_raw", {}):
            try:
                failed = json.loads(guest["engine_raw"]["failure"])
                row.update(engine_returncode=failed["returncode"], process_exit_s=failed["wall_process_s"],
                           peak_rss_kib=failed["peak_process_rss_kib"],
                           process_input_blocks_512b=failed["filesystem_input_blocks_512b"],
                           process_swap_kib=failed["max_observed_process_swap_kib_at_token_event"],
                           partial_answer=failed["visible_answer"], partial_ids=failed["output_token_ids"],
                           first_visible_s=failed["wall_to_first_visible_text_s"],
                           last_visible_s=failed["wall_to_last_visible_text_update_s"])
            except (KeyError, TypeError, ValueError) as exc:
                row["issues"].append(f"Unreadable failure record: {exc}")
    if row["issues"]:
        return
    if not row["timing_issues"]:
        row["first_to_last_visible_s"] = row["last_visible_s"] - row["first_visible_s"]
    groups = row.pop("groups", [])
    if row["mode"].startswith("stream") and not row["io_issues"]:
        reads = [g["aligned_reader_bytes"] for g in groups]
        row["reader_bytes_by_step"] = reads
        if reads != [PLAIN_STEP] * row["output_tokens"]:
            row["io_issues"].append("Plain decode did not read the six selected experts per layer")
        if row["prefill_bytes"] % gcd(SMALL_BYTES, LARGE_BYTES):
            row["io_issues"].append("Prompt bytes cannot be a sum of the pinned expert sizes")
        if not row["io_issues"]:
            row["prefill_bytes_per_input_token"] = row["prefill_bytes"] / row["prompt_tokens"]
            row["total_expert_bytes"] = row["prefill_bytes"] + row["decode_bytes"]


def compare_ids(left, right):
    if left["issues"] or right["issues"]:
        return None
    return left["output_ids"] == right["output_ids"]


def arm_summary(rows):
    valid = [r for r in rows if not r["issues"]]
    result = {"run_ids": [r["id"] for r in rows], "valid_runs": len(valid),
              "failed_or_invalid_runs": len(rows) - len(valid),
              "exact_answers": sum(r["exact_gold"] for r in valid),
              "empty_answers": sum(not r["nonempty"] for r in valid),
              "cap_hits": sum(not r["natural_stop"] for r in valid)}
    for key in ("prompt_tokens", "output_tokens", "first_event_s", "first_visible_s", "last_visible_s",
                "first_to_last_visible_s", "process_exit_s", "load_s", "prefill_s", "decode_tokens_per_s",
                "prefill_bytes", "prefill_bytes_per_input_token", "decode_bytes", "decode_bytes_per_emitted_id",
                "total_expert_bytes", "peak_rss_kib", "process_swap_kib", "process_input_blocks_512b",
                "host_input_blocks_512b"):
        values = [r.get(key) if not r["issues"] else None for r in rows]
        result["median_" + key] = median(values) if all(number(v) for v in values) else None
    result["all_exact_gold"] = yes_all(r["exact_gold"] if not r["issues"] else None for r in rows)
    return result


def per_input(row):
    if not row["issues"] and not row["io_issues"]:
        return Fraction(row["prefill_bytes"], row["prompt_tokens"])


def first(row):
    if not row["issues"] and not row["timing_issues"]:
        return fraction(row["first_visible_s"])


def score_prompt(rows):
    refs = {r["ubatch"]: r for r in rows if r["kind"] == "native"}
    guests = [r for r in rows if r["kind"] == "guest"]
    index = {(r["repeat"], r["mode"]): r for r in guests}
    for r in guests:
        ref = refs[r["ubatch"]]
        r.update(reference_id=ref["id"], matches_reference_ids=compare_ids(r, ref))
    wide = [r for r in guests if r["mode"] == "stream512"]
    streams = [r for r in guests if r["mode"].startswith("stream")]
    pairs = []
    savings = {key: [] for key in THRESHOLDS}
    for rep in (1, 2):
        narrow, single, mmap = (index[rep, mode] for mode in GUEST_MODES)
        changes = {
            "prefill_bytes_per_input_token": reduction(per_input(narrow), per_input(single)),
            "first_visible": reduction(first(narrow), first(single)),
            "first_visible_vs_mmap": reduction(first(mmap), first(single)),
        }
        pair = {"repeat": rep, "stream64_id": narrow["id"], "stream512_id": single["id"], "mmap512_id": mmap["id"],
                "stream_ids_match_across_widths": compare_ids(narrow, single),
                "mmap_ids_match_stream_and_native": yes_all([mmap["matches_reference_ids"], compare_ids(mmap, single)])}
        for key, change in changes.items():
            savings[key].append(change)
            pair[key + "_reduction_percent"] = as_float(change)
        pairs.append(pair)

    result = {"pairs": pairs, "native_ids_match_across_widths": compare_ids(refs[64], refs[512]),
              "arms": {mode: arm_summary([r for r in guests if r["mode"] == mode]) for mode in GUEST_MODES}}
    for key, cutoff in THRESHOLDS.items():
        values = savings[key]
        med = median(values) if None not in values else None
        result["median_paired_" + key + "_reduction_percent"] = as_float(med)
        result[f"{key}_reduction_at_least_{cutoff}_percent"] = med >= cutoff if med is not None else None

    result.update(
        both_stream512_within_one_pass=yes_all(
            r["prefill_bytes"] <= FULL_PASS if per_input(r) is not None else None for r in wide),
        both_stream512_within_3gib_no_swap=yes_all(
            r["peak_rss_kib"] <= 3 * 2**20 and r["process_swap_kib"] == 0 if not r["issues"] else None for r in wide),
        all_stream_ids_match_native=yes_all(r["matches_reference_ids"] for r in streams),
        stream_ids_match_across_widths=yes_all(p["stream_ids_match_across_widths"] for p in pairs),
        mmap_ids_match_stream_and_native=yes_all(p["mmap_ids_match_stream_and_native"] for p in pairs),
        all_stream_answers_exact=yes_all(r["exact_gold"] if not r["issues"] else None for r in streams),
        all_streams_ended_below_cap=yes_all(r["natural_stop"] if not r["issues"] else None for r in streams))
    result["primary"] = yes_all(result[key] for key in (
        "both_stream512_within_one_pass", "prefill_bytes_per_input_token_reduction_at_least_70_percent",
        "both_stream512_within_3gib_no_swap", "all_stream_ids_match_native", "stream_ids_match_across_widths"))
    result["secondary"] = result["first_visible_reduction_at_least_15_percent"]
    result["mmap"] = yes_all([result["mmap_ids_match_stream_and_native"],
                              result["first_visible_vs_mmap_reduction_at_least_10_percent"]])
    return result


def analyze(plan_path, plan_digest, raw_dir):
    plan, manifest, rows, records = read_study(plan_path, plan_digest, raw_dir)
    validate_design(plan)
    for row in rows:
        annotate(row, records[row["id"]])
    by_prompt = {p: score_prompt([r for r in rows if r["prompt"] == p]) for p in plan["prompts"]}

    def both(key):
        return yes_all(doc[key] for doc in by_prompt.values())

    registered = {
        "all_four_stream512_within_one_pass": both("both_stream512_within_one_pass"),
        "both_prefill_reductions_at_least_70_percent": both("prefill_bytes_per_input_token_reduction_at_least_70_percent"),
        "all_eight_stream_ids_match_native": both("all_stream_ids_match_native"),
        "both_stream_ids_match_across_widths": both("stream_ids_match_across_widths"),
        "all_four_stream512_within_3gib_no_swap": both("both_stream512_within_3gib_no_swap"),
    }
    registered.update(primary=both("primary"), secondary=both("secondary"), mmap=both("mmap"),
                      all_guest_mmap_ids_match_stream_and_native=both("mmap_ids_match_stream_and_native"),
                      both_first_visible_reductions_vs_mmap_at_least_10_percent=both(
                          "first_visible_vs_mmap_reduction_at_least_10_percent"))
    return {"schema_version": 1, "plan_sha256": plan_digest, "plan": plan, "manifest": manifest,
            "observations": rows, "by_prompt": by_prompt, "registered": registered, "raw_attempts": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.plan, args.plan_sha256, args.raw_dir)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["registered"], indent=2))


if __name__ == "__main__":
    main()
