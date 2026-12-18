#!/usr/bin/env python3
"""Compare Kimi dense-weight placement and ordinary mmap on cold document restarts."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from layer2_summary import decode_diagnostics
from ngram_summary import csv_fields, demand, read_study
from onepass_summary import compare_ids
from prefill_batch_summary import as_float, fraction, number, reduction, yes_all
from resume_summary import check_prefixes, check_snapshot, prepare, summarize_arm

PLAN = Path(__file__).resolve().parents[2] / "results/kimi-dense-plan.json"
RESTORES = ("load", "mapped", "mmap512")
PRIMARY = ("first_visible_at_least_10_percent", "last_visible_no_slower", "stream_ids_match_reference",
           "streams_within_3gib_no_swap", "stream_prefixes_verified", "equal_stream_prefill_bytes")
SECONDARY = ("peak_rss_at_least_40_percent_vs_mmap", "first_visible_within_10_percent_vs_mmap",
             "mmap_comparison_ids_match_reference", "mmap_comparison_prefixes_verified")
FAULTS = ("major_page_faults", "minor_page_faults")
DIAGNOSTICS = (*FAULTS, "load_plus_prefill_s", "max_sampled_decode_rss_mib", "max_sampled_decode_anon_mib",
               "first_sampled_decode_anon_mib", "first_sampled_decode_file_mib", "decode_major_faults")


def validate_design(plan):
    cfg, docs, order = plan["settings"], plan["documents"], plan["order"]
    demand(cfg.get("resume_kv") is True and cfg.get("dense_trial") is True and len(docs) == 2
           and [cfg[k] for k in ("context", "generate", "ubatch", "threads", "io_threads", "cache_mib")]
           == [512, 64, 512, 1, 4, 0], "Unexpected dense study settings")
    expected = {(p, "native", "plain", 0) for p in plan["prompts"]}
    for doc in docs.values():
        expected.add((doc["prior"], "guest", "save", 1))
        expected.update((doc["reopen"], "guest", mode, rep) for mode in RESTORES for rep in (1, 2))
    demand(len(order) == len({r["id"] for r in order}) == len(expected) == 18
           and {d[k] for d in docs.values() for k in ("prior", "reopen")} == set(plan["prompts"])
           and {(r["prompt"], r["kind"], r["mode"], r["repeat"]) for r in order} == expected
           and all(r["ubatch"] == 512 for r in order), "Expected four references, two saves and twelve restores")
    for doc in docs.values():
        save, = (c for c in order if c["prompt"] == doc["prior"] and c["mode"] == "save")
        for c in order:
            if c["prompt"] == doc["reopen"] and c["kind"] == "guest":
                demand(c["source"] == save["id"] and order.index(save) < order.index(c),
                       "Restore requires this document's earlier save")


def annotate(row, attempts):
    prepare(row, attempts)
    terminal = [a["guest"] for a in attempts if "receipt" in a and "guest" in a]
    if len(terminal) != 1:
        return
    guest, = terminal
    raw = guest.get("engine_raw", {})
    metrics = guest.get("measurement", {})
    if "failure" in raw:
        try:
            metrics = json.loads(raw["failure"])
        except (TypeError, ValueError):
            return  # prepare() retained the original failure record and its parse error.
    for key in FAULTS:
        row[key] = metrics.get(key)
    if row["issues"]:
        return
    lines = raw["csv"].splitlines()
    samples = list(csv.DictReader(line for line in lines if line and not line.startswith("#")))
    row.update(decode_diagnostics(samples))
    # Only decode steps have per-step counters. wait4 measures the full process.
    for field, key in (("rss_anon_mib", "first_sampled_decode_anon_mib"),
                       ("rss_file_mib", "first_sampled_decode_file_mib")):
        try:
            value = float(samples[0][field])
            row[key] = value if number(value) else None
        except (IndexError, KeyError, TypeError, ValueError):
            row[key] = None
    try:
        row["decode_major_faults"] = sum(int(s["majflt"]) for s in samples) if samples else None
    except (KeyError, ValueError, TypeError):
        row["decode_major_faults"] = None
    timing = csv_fields(next(line for line in lines if line.startswith("# summary ")))
    try:
        demand(all(number(row[k]) and float(timing[k]) == row[k] for k in ("load_s", "prefill_s")),
               "Load or prompt time differs from the native summary")
        row["load_plus_prefill_s"] = as_float(fraction(row["load_s"]) + fraction(row["prefill_s"]))
    except (KeyError, TypeError, ValueError) as exc:
        row["timing_issues"].append(str(exc))


def arm(rows):
    result = summarize_arm(rows)
    for key in DIAGNOSTICS:
        samples = [r.get(key) if not r["issues"] else None for r in rows]
        result["median_" + key] = median(samples) if all(map(number, samples)) else None
    return result


def paired_changes(control, candidate):
    """Compare the same repetition. Positive savings always favor the mapped streamer."""
    changes = {}
    for metric in ("load", "prefill", "load_plus_prefill", "first_visible", "last_visible",
                   "process_exit", "peak_rss"):
        memory = metric == "peak_rss"
        key = metric + ("_kib" if memory else "_s")
        valid = all(not r["issues"] and (memory or not r["timing_issues"]) and number(r.get(key))
                    for r in (control, candidate))
        before, after = (fraction(r[key]) if valid else None for r in (control, candidate))
        label = metric + "_vs_" + control["mode"]
        changes[label + "_reduction_percent"] = reduction(before, after)
        if not memory:
            changes[label + "_saved_s"] = before - after if valid else None
    return changes


def verified_prefixes(rows):
    if any(r["issues"] for r in rows):
        return None
    return len({r["reused_tokens"] for r in rows}) == 1 and rows[0]["reused_tokens"] > 0


def score_document(doc, rows):
    refs = {r["prompt"]: r for r in rows if r["kind"] == "native"}
    guests = [r for r in rows if r["kind"] == "guest"]
    # Quarantine an invalid comparator before checking shared prefixes. In particular
    # an ordinary mmap failure must not invalidate the streaming-only comparison.
    for r in guests:
        ref = refs[r["prompt"]]
        if not r["issues"] and not ref["issues"] and r["input_ids"] != ref["input_ids"]:
            r["issues"].append("Input differs from the reference")
    check_prefixes(rows)
    for r in guests:
        ref = refs[r["prompt"]]
        r.update(reference_id=ref["id"], matches_reference_ids=compare_ids(r, ref))

    arms = {mode: [r for r in guests if r["mode"] == mode] for mode in ("save", *RESTORES)}
    index = {(r["repeat"], r["mode"]): r for r in guests if r["prompt"] == doc["reopen"]}
    result = {"arms": {k: arm(v) for k, v in arms.items()}, "pairs": []}
    samples = {}
    for rep in (1, 2):
        pair = {"repeat": rep, **{m + "_id": index[rep, m]["id"] for m in RESTORES}}
        for mode in ("load", "mmap512"):
            for key, value in paired_changes(index[rep, mode], index[rep, "mapped"]).items():
                samples.setdefault(key, []).append(value)
                pair[key] = as_float(value)
        result["pairs"].append(pair)
    medians = {key: median(v) if None not in v else None for key, v in samples.items()}
    result.update({"median_paired_" + key: as_float(value) for key, value in medians.items()})

    def meets(metric, cutoff):
        value = medians[metric + "_reduction_percent"]
        return value >= cutoff if value is not None else None

    reopened = arms["load"] + arms["mapped"]
    streamed = arms["save"] + reopened
    mmap = arms["mmap512"] + arms["mapped"]
    valid_reads = all(not r["issues"] and not r["io_issues"] and number(r.get("prefill_bytes")) for r in reopened)
    result.update(
        first_visible_at_least_10_percent=meets("first_visible_vs_load", 10),
        last_visible_no_slower=meets("last_visible_vs_load", 0),
        stream_ids_match_reference=yes_all(r["matches_reference_ids"] for r in streamed),
        streams_within_3gib_no_swap=yes_all(
            r["peak_rss_kib"] <= 3 * 2**20 and r["process_swap_kib"] == 0 if not r["issues"] else None
            for r in streamed),
        stream_prefixes_verified=verified_prefixes(reopened),
        equal_stream_prefill_bytes=len({r["prefill_bytes"] for r in reopened}) == 1 if valid_reads else None,
        peak_rss_at_least_40_percent_vs_mmap=meets("peak_rss_vs_mmap512", 40),
        first_visible_within_10_percent_vs_mmap=meets("first_visible_vs_mmap512", -10),
        mmap_comparison_ids_match_reference=yes_all(r["matches_reference_ids"] for r in mmap),
        mmap_comparison_prefixes_verified=verified_prefixes(mmap),
        all_exact_gold=yes_all(r["exact_gold"] if not r["issues"] else None for r in rows),
        all_ended_below_cap=yes_all(r["natural_stop"] if not r["issues"] else None for r in rows))
    result["primary"] = yes_all(result[k] for k in PRIMARY)
    result["secondary"] = (None if any(r["issues"] or r["timing_issues"] or r["io_issues"] for r in mmap)
                           else yes_all(result[k] for k in SECONDARY))
    return result


def analyze(plan_path, plan_digest, raw_dir):
    plan, manifest, rows, records = read_study(plan_path, plan_digest, raw_dir)
    validate_design(plan)
    for row in rows:
        annotate(row, records[row["id"]])
    by_doc = {name: score_document(doc, [r for r in rows if r["prompt"] in (doc["prior"], doc["reopen"])])
              for name, doc in plan["documents"].items()}
    registered = {key: yes_all(d[key] for d in by_doc.values())
                  for key in (*PRIMARY, *SECONDARY, "primary", "secondary")}
    return {"schema_version": 1, "plan_sha256": plan_digest, "plan": plan, "manifest": manifest,
            "observations": rows, "by_document": by_doc, "registered": registered, "raw_attempts": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--check-snapshots", action="store_true", help="also verify private local KV files")
    args = parser.parse_args()
    result = analyze(args.plan, args.plan_sha256, args.raw_dir)
    if args.check_snapshots:
        for row in result["observations"]:
            if row["mode"] == "save" and not row["issues"]:
                check_snapshot(args.raw_dir / row["id"] / row["snapshot_attempt"] / "prompt.kv", row)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["registered"], indent=2))


if __name__ == "__main__":
    main()
