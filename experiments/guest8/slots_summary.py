#!/usr/bin/env python3
"""Compare in-place and packed Kimi retention against uncached buffered streaming."""
import argparse
import json
from pathlib import Path
from statistics import median

from layer2_summary import read_cache_study, score_prompt
from ngram_summary import conjunction, demand
from prefill_batch_summary import as_float, fraction, number, reduction

PLAN = Path(__file__).resolve().parents[2] / "results/kimi-slots-plan.json"


def paired_change(baseline, candidate, field):
    if not all(not row["issues"] and number(row.get(field)) for row in (baseline, candidate)):
        return None
    return reduction(fraction(baseline[field]), fraction(candidate[field]))


def summarize_slots(rows):
    """Pair each in-place observation with the two controls in its own repetition."""
    result = score_prompt(rows, candidate="inplace")
    index = {(r["repeat"], r["mode"]): r for r in rows}
    management, visible = [], []
    for pair in result["pairs"]:
        rep = pair["repeat"]
        plain, packed, inplace = (index[rep, mode] for mode in ("plain", "layer2", "inplace"))
        matching = None
        if all(not r["issues"] and not r["io_issues"] for r in (packed, inplace)):
            matching = (packed["cache_hits_by_step"] == inplace["cache_hits_by_step"]
                        and packed["reader_bytes_by_step"] == inplace["reader_bytes_by_step"])
        first = paired_change(packed, inplace, "first_step_mgmt_ms")
        interval = paired_change(plain, inplace, "first_to_last_visible_s")
        management.append(first)
        visible.append(interval)
        pair.update(layer2_id=packed["id"], matches_packed_hits_and_reads=matching,
                    first_step_mgmt_reduction_vs_packed_percent=as_float(first),
                    visible_interval_reduction_vs_plain_percent=as_float(interval))

    # Evaluate each cutoff on the median of the two within-repetition percentages.
    first_med = median(management) if None not in management else None
    visible_med = median(visible) if None not in visible else None
    result.update(
        matches_packed_hits_and_reads=conjunction(p["matches_packed_hits_and_reads"] for p in result["pairs"]),
        median_paired_first_step_mgmt_reduction_vs_packed_percent=as_float(first_med),
        first_step_mgmt_at_least_90_percent=first_med >= 90 if first_med is not None else None,
        median_paired_visible_interval_reduction_vs_plain_percent=as_float(visible_med),
        visible_interval_at_least_5_percent=visible_med >= 5 if visible_med is not None else None)
    return result


def analyze(plan_path, plan_digest, raw_dir):
    plan, manifest, rows, records = read_cache_study(plan_path, plan_digest, raw_dir)
    prompts = plan["prompts"]
    expected = {(name, "native", "plain", 0) for name in prompts}
    expected.update((name, "guest", mode, rep) for name in prompts
                    for mode in ("plain", "layer2", "inplace") for rep in (1, 2))
    demand(plan["settings"].get("inplace") is True and len(rows) == len(expected)
           and len({r["id"] for r in rows}) == len(rows)
           and {(r["prompt"], r["kind"], r["mode"], r["repeat"]) for r in rows} == expected,
           "Expected two native references and twelve matched guests")
    by_prompt = {name: summarize_slots([r for r in rows if r["prompt"] == name]) for name in prompts}

    def both(key):
        return conjunction(d[key] for d in by_prompt.values())

    endpoints = {
        "all_twelve_guest_ids_match_native": both("all_guest_ids_match_reference"),
        "both_match_packed_hits_and_reads": both("matches_packed_hits_and_reads"),
        "both_at_least_8_percent_fewer_reader_bytes": both("at_least_8_percent"),
        "both_at_least_90_percent_less_first_step_management": both("first_step_mgmt_at_least_90_percent"),
    }
    endpoints["primary"] = conjunction(endpoints.values())
    endpoints["both_at_least_5_percent_shorter_visible_interval"] = both("visible_interval_at_least_5_percent")
    return {"schema_version": 1, "plan_sha256": plan_digest, "plan": plan, "manifest": manifest,
            "observations": rows, "by_prompt": by_prompt, "registered": endpoints, "raw_attempts": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.plan, args.plan_sha256, args.raw_dir)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(result["registered"], indent=2))


if __name__ == "__main__":
    main()
