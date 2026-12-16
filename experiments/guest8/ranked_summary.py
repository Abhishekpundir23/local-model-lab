#!/usr/bin/env python3
"""Audit live Kimi retention choices and compare ranked, first-two and plain streaming."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

from layer2_summary import LARGE_BYTES, ONE_PER_LAYER, POOL_SLOTS, read_cache_study
from ngram_summary import demand, pair_reduction
from onepass_summary import annotate, arm_summary, compare_ids
from prefill_batch_summary import as_float, fraction, number, reduction, sha, yes_all

RESULTS = Path(__file__).resolve().parents[2] / "results"
PLAN = RESULTS / "kimi-ranked-plan.json"
HEADER_SHA = "b52f25d95ede0bbc73dea099a91c7e5c7eaa696a1ca28ffc4f7769172a292d24"
MODES = ("plain", "inplace", "ranked")
TRACE = re.compile(r"bmoe: retention step=(\d+) layer=(\d+) ids=(\d+(?:,\d+){5}) keep=(\d+,\d+)")


def validate_design(plan):
    cfg, prompts, order = plan["settings"], plan["prompts"], plan["order"]
    demand(cfg.get("ranked") is True and cfg["inplace"] is True
           and cfg["pool_slots"] == POOL_SLOTS and cfg["pool_bytes"] == POOL_SLOTS * LARGE_BYTES
           and [cfg[k] for k in ("context", "generate", "ubatch", "threads", "io_threads", "cache_mib")]
           == [512, 64, 512, 1, 4, 0], "Unexpected ranking settings")
    expected = {(p, "native", "plain", 0) for p in prompts}
    expected.update((p, "guest", mode, rep) for p in prompts for mode in MODES for rep in (1, 2))
    demand(len(prompts) == 2 and len(order) == len({c["id"] for c in order}) == len(expected)
           and {(c["prompt"], c["kind"], c["mode"], c["repeat"]) for c in order} == expected
           and all(c["ubatch"] == 512 for c in order), "Expected two references and twelve guests")


def layer_sizes():
    data = (RESULTS / "routes/coding-replay.json").read_bytes()
    demand(sha(data) == HEADER_SHA, "GGUF layer metadata changed")
    layers = json.loads(data)["model"]["layers"]
    sizes = {i: layers[str(i)]["bytes_per_expert"] for i in range(1, 27)}
    demand(sum(sizes.values()) == ONE_PER_LAYER, "Unexpected expert payload sizes")
    return sizes


def verify_trace(row, guest, sizes):
    """Replay ordered selections, charging the previous pair before any score update."""
    lines = [s for s in guest["engine_raw"]["stderr"].splitlines() if s.startswith("bmoe: retention")]
    observed = guest["measurement"].get("retention_trace")
    if row["mode"] == "plain":
        demand(not lines and observed is None, "Unexpected retention trace in plain mode")
        return
    policy = "current_only" if row["mode"] == "ranked" else "first_two"
    count = len(sizes) * row["output_tokens"]
    demand(len(lines) == 1 + count and lines[0] == f"bmoe: retention_trace policy={policy} rows={count}"
           and observed == {"policy": policy, "rows": count}, "Retention trace header or row count mismatch")

    scores = {layer: [0] * 64 for layer in sizes}
    retained = {layer: () for layer in sizes}
    first_two = {layer: () for layer in sizes}
    gained = lost = saved_bytes = 0
    routes = bytearray()
    changed = 0
    for step in range(1, row["output_tokens"] + 1):
        hits = width = 0
        for layer, payload in sizes.items():
            match = TRACE.fullmatch(lines[(step - 1) * len(sizes) + layer])
            demand(match and (int(match[1]), int(match[2])) == (step, layer),
                   f"Missing or invalid routing row at step {step}, layer {layer}")
            ids = tuple(map(int, match[3].split(",")))
            demand(len(set(ids)) == 6 and max(ids) < 64, "Invalid routed expert IDs")
            routes.extend(ids)
            count_hits = sum(i in retained[layer] for i in ids)
            hits += count_hits
            width += (6 - count_hits) * payload
            if policy == "current_only":
                # Exploratory accounting. Compare only hits realized on this
                # demand, so the final retention decision gets no credit.
                extra = sum(i in retained[layer] and i not in first_two[layer] for i in ids)
                missing = sum(i in first_two[layer] and i not in retained[layer] for i in ids)
                gained += extra
                lost += missing
                saved_bytes += (extra - missing) * payload
                first_two[layer] = ids[:2]
                scores[layer] = [7 * value // 8 for value in scores[layer]]
                for i in ids:
                    scores[layer][i] += 64
                # Stable sort preserves router order for ties. Absent experts are ineligible.
                pair = tuple(sorted(ids, key=lambda i: -scores[layer][i])[:2])
                changed += set(pair) != set(ids[:2])
            else:
                pair = ids[:2]
            demand(pair == tuple(map(int, match[4].split(","))),
                   f"Incorrect retained pair at step {step}, layer {layer}")
            retained[layer] = pair
        demand(hits == row["cache_hits_by_step"][step - 1] and width == row["reader_bytes_by_step"][step - 1],
               f"Routing replay disagrees with hits or reads at step {step}")
    row.update(retention_policy=policy, verified_layer_visits=count,
               different_pair_from_first_two=changed, route_sha256=sha(routes))
    if policy == "current_only":
        row["exploratory_vs_first_two"] = dict(gained_hits=gained, lost_hits=lost,
                                               net_reader_bytes_saved=saved_bytes)


def visible_change(control, candidate):
    def elapsed(r):
        if not r["issues"] and not r["timing_issues"]:
            return fraction(r["last_visible_s"]) - fraction(r["first_visible_s"])
    return reduction(elapsed(control), elapsed(candidate))


def summarize_arm(rows):
    result = arm_summary(rows)
    for key in ("max_sampled_decode_anon_mib", "max_sampled_decode_rss_mib", "first_step_mgmt_ms",
                "mean_later_mgmt_ms", "mean_later_reader_ms", "hits", "lookups", "cache_hit_pct",
                "pool_slots", "pool_bytes", "mapped_slices", "reused_bytes", "total_copy_bytes",
                "verified_layer_visits", "different_pair_from_first_two"):
        values = [r.get(key) for r in rows if not r["issues"] and not r["io_issues"]]
        result["median_" + key] = median(values) if len(values) == len(rows) and all(map(number, values)) else None
    return result


def score_prompt(rows):
    ref, = (r for r in rows if r["kind"] == "native")
    guests = [r for r in rows if r["kind"] == "guest"]
    index = {(r["repeat"], r["mode"]): r for r in guests}
    for r in guests:
        r["matches_reference_ids"] = compare_ids(r, ref)
    valid = [r for r in guests if not r["issues"] and not r["io_issues"]]
    if len({r["prefill_bytes"] for r in valid}) > 1:
        for r in valid:
            r["io_issues"].append("Prefill bytes differ between matched runs")
    pairs = []
    for rep in (1, 2):
        plain, inplace, ranked = (index[rep, mode] for mode in MODES)
        pairs.append(dict(repeat=rep, plain_id=plain["id"], inplace_id=inplace["id"], ranked_id=ranked["id"],
                          decode_reduction_vs_inplace_percent=pair_reduction(inplace, ranked),
                          decode_reduction_vs_plain_percent=pair_reduction(plain, ranked),
                          visible_interval_reduction_vs_plain_percent=visible_change(plain, ranked),
                          visible_interval_reduction_vs_inplace_percent=visible_change(inplace, ranked)))
    result = {"pairs": pairs, "arms": {m: summarize_arm([r for r in guests if r["mode"] == m]) for m in MODES}}
    for key in tuple(pairs[0]):
        if key.endswith("_percent"):
            values = [p[key] for p in pairs]
            med = median(values) if None not in values else None
            result["median_paired_" + key] = as_float(med)
            if key == "decode_reduction_vs_inplace_percent":
                result["decode_at_least_4_percent"] = med >= 4 if med is not None else None
            if key == "visible_interval_reduction_vs_plain_percent":
                result["secondary"] = med >= 5 if med is not None else None
            for pair in pairs:
                pair[key] = as_float(pair[key])
    routes = [r.get("route_sha256") if not r["issues"] and not r["io_issues"] else None
              for r in guests if r["mode"] != "plain"]
    result.update(
        verified_identical_routes=len(set(routes)) == 1 if None not in routes else None,
        all_guest_ids_match_reference=yes_all(r["matches_reference_ids"] for r in guests),
        ranked_within_3gib_no_swap=yes_all(
            r["peak_rss_kib"] <= 3 * 2**20 and r["process_swap_kib"] == 0 if not r["issues"] else None
            for r in guests if r["mode"] == "ranked"),
        all_exact_gold=yes_all(r["exact_gold"] if not r["issues"] else None for r in rows),
        all_ended_below_cap=yes_all(r["natural_stop"] if not r["issues"] else None for r in rows))
    result["primary"] = yes_all(result[k] for k in ("decode_at_least_4_percent", "verified_identical_routes",
                                                  "all_guest_ids_match_reference", "ranked_within_3gib_no_swap"))
    return result


def analyze(plan_path, plan_digest, raw_dir):
    plan, manifest, rows, records = read_cache_study(plan_path, plan_digest, raw_dir)
    validate_design(plan)
    sizes = layer_sizes()
    for row in rows:
        attempts = records[row["id"]]
        if row["issues"]:
            annotate(row, attempts)  # Preserve any partial output and failure counters.
        elif not row["io_issues"]:
            try:
                guest, = (a["guest"] for a in attempts if "receipt" in a)
                verify_trace(row, guest, sizes)
                if row["kind"] == "guest":
                    row["prefill_bytes_per_input_token"] = row["prefill_bytes"] / row["prompt_tokens"]
                    row["total_expert_bytes"] = row["prefill_bytes"] + row["decode_bytes"]
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                row["io_issues"].append(str(exc))
    by_prompt = {p: score_prompt([r for r in rows if r["prompt"] == p]) for p in plan["prompts"]}
    registered = {k: yes_all(doc[k] for doc in by_prompt.values())
                  for k in ("decode_at_least_4_percent", "all_guest_ids_match_reference", "verified_identical_routes",
                            "ranked_within_3gib_no_swap", "primary", "secondary")}
    return {"schema_version": 1, "plan_sha256": plan_digest, "plan": plan, "manifest": manifest,
            "header_sha256": HEADER_SHA, "observations": rows, "by_prompt": by_prompt,
            "registered": registered, "raw_attempts": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.plan, args.plan_sha256, args.raw_dir)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["registered"], indent=2))


if __name__ == "__main__":
    main()
