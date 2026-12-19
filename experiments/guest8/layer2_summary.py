#!/usr/bin/env python3
"""Audit the two-slot per-layer Kimi cache against plain buffered streaming."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean, median

from ngram_summary import conjunction, demand, read_study, summarize
from prefill_batch_summary import number

PLAN = Path(__file__).resolve().parents[2] / "results/kimi-layer2-plan.json"

# The pinned GGUF has two expert payload sizes (results/routes/coding-replay.json).
# Each buffered read transfers the exact projection size, without direct-I/O padding.
SMALL_BYTES, LARGE_BYTES = 5_226_496, 6_307_840
SMALL_LAYERS, LARGE_LAYERS = 14, 12
ONE_PER_LAYER = SMALL_LAYERS * SMALL_BYTES + LARGE_LAYERS * LARGE_BYTES
SLOTS = 2
PAYLOAD = SLOTS * ONE_PER_LAYER
PLAIN_STEP = 6 * ONE_PER_LAYER
LOOKUPS_PER_STEP = 6 * (SMALL_LAYERS + LARGE_LAYERS)
POOL_SLOTS = SLOTS * (SMALL_LAYERS + LARGE_LAYERS) + (6 - SLOTS)


def decode_diagnostics(samples):
    """CSV management includes other work besides copying. RSS samples cover generation only."""
    def value(sample, field):
        try:
            x = float(sample[field])
        except (ValueError, TypeError, KeyError):
            return None
        return x if number(x) else None

    def after_first(field):
        later = [value(r, field) for r in samples[1:]]
        return mean(later) if later and None not in later else None

    def peak(field):
        readings = (value(r, field) for r in samples)
        return max((v for v in readings if v is not None), default=None)

    return {"max_sampled_decode_rss_mib": peak("rss_mib"),
            "max_sampled_decode_anon_mib": peak("rss_anon_mib"),
            "first_step_mgmt_ms": value(samples[0], "mgmt_ms") if samples else None,
            "mean_later_mgmt_ms": after_first("mgmt_ms"),
            "mean_later_reader_ms": after_first("io_ms")}


def packed_counters(stderr, measured, n):
    lines = re.findall(r"^bmoe: layer2 slots=(\d+) payload_bytes=(\d+) lookups=(\d+) "
                       r"hits=(\d+) restored_bytes=(\d+) saved_bytes=(\d+)$", stderr, re.M)
    demand(len(lines) == 1, "Expected one layer-cache summary")
    keys = ("slots", "payload_bytes", "lookups", "hits", "restored_bytes", "saved_bytes")
    cache = dict(zip(keys, map(int, lines[0])))
    demand(cache == measured, "Observer disagrees with engine cache counters")
    demand(cache["slots"] == SLOTS and cache["payload_bytes"] == PAYLOAD <= 320 * 2**20,
           "Incorrect slot count or packed allocation")

    restored, saved = cache["restored_bytes"], cache["saved_bytes"]
    # An entry already in the retained pair can stay in place, avoiding a second copy.
    demand(PAYLOAD <= saved and 0 <= n * PAYLOAD - saved <= restored, "Impossible cache write volume")
    copy = re.findall(r"^bmoe: layer2_copy_ns=(\d+)$", stderr, re.M)
    demand(len(copy) == 1, "Missing or duplicated copy timer")
    return cache, restored, {"copy_ns": int(copy[0]), "copy_ms_per_emitted_id": int(copy[0]) / (n * 1e6),
                             "total_copy_bytes": restored + saved}


def inplace_counters(stderr, measured, n):
    lines = re.findall(r"^bmoe: inplace slots=(\d+) pool_slots=(\d+) pool_bytes=(\d+) lookups=(\d+) "
                       r"hits=(\d+) reused_bytes=(\d+) mapped_slices=(\d+) copied_bytes=(\d+)$", stderr, re.M)
    demand(len(lines) == 1, "Expected one in-place summary")
    keys = ("slots", "pool_slots", "pool_bytes", "lookups", "hits", "reused_bytes", "mapped_slices", "copied_bytes")
    cache = dict(zip(keys, map(int, lines[0])))
    demand(cache == measured, "Observer disagrees with in-place counters")
    # Four active work slots and two leases for each routed layer share the existing buffers.
    demand(cache["slots"] == SLOTS and cache["pool_slots"] == POOL_SLOTS
           and cache["pool_bytes"] == POOL_SLOTS * LARGE_BYTES, "Wrong in-place pool layout")
    demand(cache["mapped_slices"] == 3 * LOOKUPS_PER_STEP * n and cache["copied_bytes"] == 0,
           "Missing projection mapping or unexpected cache copy")
    return cache, cache["reused_bytes"], {"total_copy_bytes": cache["copied_bytes"]}


def check_cache(row, guest, samples):
    """Reconcile all hit reports with the reader charges for individual emitted IDs."""
    stderr = guest["engine_raw"]["stderr"]
    packed = guest["measurement"].get("layer2_cache")
    inplace = guest["measurement"].get("inplace_cache")
    # Every decode call emits one ID in this experiment. Preserve its actual buffered bytes.
    reads = [g["aligned_reader_bytes"] for g in row.pop("groups")]
    row["reader_bytes_by_step"] = reads if row["kind"] == "guest" else None
    in_place = row["mode"] in ("inplace", "ranked", "direct", "jepa")
    if not in_place:
        demand(inplace is None and "bmoe: inplace" not in stderr, "Unexpected in-place cache")
    if row["mode"] == "plain":
        demand(packed is None and "bmoe: layer2" not in stderr, "Layer cache active in control")
        if row["kind"] == "guest":
            demand(all(b == PLAIN_STEP for b in reads), "Plain step did not read the full routed payload")
        return
    n = row["output_tokens"]
    if in_place:
        demand(packed is None and "bmoe: layer2 slots=" not in stderr and "bmoe: layer2_copy_ns=" not in stderr,
               "Packed cache counters present in in-place arm")
        cache, reused, transfers = inplace_counters(stderr, inplace, n)
    else:
        cache, reused, transfers = packed_counters(stderr, packed, n)
    demand(row["decode_bytes"] + reused == PLAIN_STEP * n, "Reused bytes do not explain reader reduction")
    steps = re.findall(r"^bmoe: layer2_step step=(\d+) hits=(\d+)$", stderr, re.M)
    demand([int(i) for i, _ in steps] == list(range(1, n + 1)), "Missing or duplicate step evidence")
    hits = [int(count) for _, count in steps]
    demand(hits[0] == 0 and reads[0] == PLAIN_STEP, "Cache was not empty at first decode")
    demand(sum(hits) == cache["hits"] and cache["lookups"] == LOOKUPS_PER_STEP * n,
           "Demand and hit counters disagree")
    hit_pct = 100 * cache["hits"] / cache["lookups"]
    demand(abs(guest["measurement"]["expert_cache_hit_pct"] - hit_pct) <= .051,
           "CSV hit percentage disagrees with per-step hits")
    cumulative_hits = 0
    for step, (count, read, sample) in enumerate(zip(hits, reads, samples), 1):
        cumulative_hits += count
        expected_pct = 100 * cumulative_hits / (step * LOOKUPS_PER_STEP)
        demand(abs(float(sample["cache_hit_pct"]) - expected_pct) <= .0051,
               "Cumulative CSV hit rate disagrees with step counters")
        # Solve restored = small_bytes * (hits - large_hits) + large_bytes * large_hits.
        extra = PLAIN_STEP - read - count * SMALL_BYTES
        large, remainder = divmod(extra, LARGE_BYTES - SMALL_BYTES)
        demand(remainder == 0 and 0 <= large <= SLOTS * LARGE_LAYERS
               and 0 <= count - large <= SLOTS * SMALL_LAYERS, "Impossible hit/reader byte combination")
    row.update(cache_hits_by_step=hits, **cache, cache_hit_pct=hit_pct, **transfers)


def score_prompt(rows, candidate="layer2"):
    guests = [r for r in rows if r["kind"] == "guest"]
    valid = [r for r in guests if not r["issues"] and not r["io_issues"]]
    if len({r["prefill_bytes"] for r in valid}) > 1:
        for row in valid:
            row["io_issues"].append("Prefill bytes differ between matched runs")
    fields = ("first_to_last_visible_s", "host_input_blocks_512b", "process_swap_kib", "max_sampled_decode_rss_mib", "hits",
              "lookups", "cache_hit_pct", "payload_bytes", "saved_bytes", "restored_bytes", "total_copy_bytes",
              "copy_ms_per_emitted_id", "first_step_mgmt_ms", "mean_later_mgmt_ms", "mean_later_reader_ms",
              "max_sampled_decode_anon_mib")
    if candidate == "inplace":
        fields += ("pool_bytes", "pool_slots", "mapped_slices", "reused_bytes")
    result = summarize(rows, candidate=candidate, threshold=8, extra_fields=fields)
    indexed = {r["id"]: r for r in guests}
    for field in ("peak_rss_kib", "max_sampled_decode_rss_mib", "max_sampled_decode_anon_mib"):
        differences = []
        for pair in result["pairs"]:
            plain, cached = indexed[pair["plain_id"]], indexed[pair[candidate + "_id"]]
            if all(not r["issues"] and number(r.get(field)) for r in (plain, cached)):
                difference = cached[field] - plain[field]
                pair["added_" + field] = difference
                differences.append(difference)
        result["median_paired_added_" + field] = median(differences) if len(differences) == 2 else None
    return result


def read_cache_study(plan_path, plan_digest, raw_dir):
    plan, manifest, rows, records = read_study(plan_path, plan_digest, raw_dir)
    settings = plan["settings"]
    demand(settings["layer_slots"] == SLOTS and settings["layer_payload_limit_mib"] == 320
           and settings["prompt_lookup"] is False and len(plan["prompts"]) == (3 if settings.get("predictive") else 2),
           "Expected the two-slot study")
    for row in rows:
        if row["issues"]:
            continue
        if not row["timing_issues"]:
            row["first_to_last_visible_s"] = row["last_visible_s"] - row["first_visible_s"]
        if row["host_child_usage"]:
            row["host_input_blocks_512b"] = row["host_child_usage"].get("input_blocks_512b")
        receipt, = (a for a in records[row["id"]] if "receipt" in a)
        guest = receipt["guest"]
        lines = guest["engine_raw"]["csv"].splitlines()
        samples = list(csv.DictReader(line for line in lines if line and not line.startswith("#")))
        row.update(decode_diagnostics(samples))
        if not row["io_issues"]:
            try:
                check_cache(row, guest, samples)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                row["io_issues"].append(str(exc))
    return plan, manifest, rows, records


def analyze(plan_path, plan_digest, raw_dir):
    plan, manifest, rows, records = read_cache_study(plan_path, plan_digest, raw_dir)
    demand("inplace" not in plan["settings"], "Use slots_summary.py for the in-place comparison")
    prompts = {name: score_prompt([r for r in rows if r["prompt"] == name]) for name in plan["prompts"]}
    parity = conjunction(p["all_guest_ids_match_reference"] for p in prompts.values())
    threshold = conjunction(p["at_least_8_percent"] for p in prompts.values())
    endpoints = {"all_eight_guest_ids_match_native": parity, "both_at_least_8_percent": threshold,
                 "primary": conjunction([parity, threshold])}
    return {"schema_version": 1, "plan_sha256": plan_digest, "plan": plan, "manifest": manifest,
            "observations": rows, "by_prompt": prompts, "registered": endpoints, "raw_attempts": records}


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
