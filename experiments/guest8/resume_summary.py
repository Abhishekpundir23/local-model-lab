#!/usr/bin/env python3
"""Audit Kimi prompt-state reuse across process exits and fresh guest boots."""
import argparse
import json
from math import gcd
from pathlib import Path
import stat
from statistics import median
import struct

from ngram_summary import demand, read_study
from onepass_summary import FULL_PASS, LARGE_BYTES, PLAIN_STEP, SMALL_BYTES, annotate, arm_summary, compare_ids
from prefill_batch_summary import as_float, fraction, number, reduction, sha, yes_all

PLAN = Path(__file__).resolve().parents[2] / "results/kimi-resume-plan.json"
ENDPOINTS = ("first_visible_at_least_25_percent", "all_guest_ids_match_reference",
             "all_restored_prefixes_verified", "all_guests_within_3gib_no_swap")


def validate_design(plan):
    cfg, documents, order = plan["settings"], plan["documents"], plan["order"]
    demand(cfg.get("resume_kv") is True and len(documents) == 2 and len(plan["prompts"]) == 4
           and [cfg[k] for k in ("context", "generate", "ubatch", "threads", "io_threads", "cache_mib")]
           == [512, 64, 512, 1, 4, 0], "Unexpected prompt-state settings")
    expected = {(p, "native", "plain", 0) for p in plan["prompts"]}
    for doc in documents.values():
        expected.update((doc["prior"], "guest", mode, 1) for mode in ("plain", "save"))
        expected.update((doc["reopen"], "guest", mode, rep) for mode in ("plain", "load") for rep in (1, 2))
    demand(len(order) == len({c["id"] for c in order}) == len(expected) == 16
           and {d[k] for d in documents.values() for k in ("prior", "reopen")} == set(plan["prompts"])
           and {(c["prompt"], c["kind"], c["mode"], c["repeat"]) for c in order} == expected
           and all(c["ubatch"] == 512 for c in order), "Expected four references and twelve guest launches")
    for doc in documents.values():
        save, = (c for c in order if c["prompt"] == doc["prior"] and c["mode"] == "save")
        for load in order:
            if load["prompt"] == doc["reopen"] and load["mode"] == "load":
                demand(load["source"] == save["id"] and order.index(save) < order.index(load),
                       "Restore must use this document's earlier save")


def prefix_length(stored, current):
    # Recompute at least one prompt token for logits, even on a complete match.
    n = 0
    for a, b in zip(stored, current[:-1]):
        if a != b:
            break
        n += 1
    return n


def check_snapshot(path, row):
    """Verify the private file, including cell positions in the pinned Kimi sequence format."""
    info = path.lstat()
    demand(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and stat.S_IMODE(info.st_mode) == 0o600,
           "Snapshot must be a private regular file")
    data = path.read_bytes()
    demand(len(data) == row["snapshot_bytes"] and sha(data) == row["snapshot_sha256"],
           "Saved file changed since inference")
    ids = row["input_ids"]
    n = len(ids)
    # Sequence header, n input token IDs, one stream with n cells, then
    # (position, count of sequence IDs, sequence ID) for each cell.
    prefix = struct.pack(f"<III{n}iII", 0x67677371, 2, n, *ids, 1, n)
    prefix += b"".join(struct.pack("<iIi", pos, 1, 0) for pos in range(n))
    demand(len(data) > len(prefix) and data.startswith(prefix), "Wrong prompt IDs or KV cell positions")


def prepare(row, attempts):
    groups = row.get("groups", [])
    annotate(row, attempts)  # Preserve partial output, host I/O, RSS and failure details.
    if row["issues"]:
        return
    mode = row["mode"]
    row.update(snapshot_bytes=0, verify_s=0, seal_s=0)
    restoring = mode in ("load", "mapped", "mmap512")
    if mode == "save" or restoring:
        # read_study already checked the in-process counters, paths and hashes.
        # Compare the two independent loads with the terminal save below.
        terminal, = (a for a in attempts if "receipt" in a)
        kv = terminal["guest"]["measurement"]["kv_file"]
        row.update(snapshot_sha256=kv["sha256"], snapshot_bytes=kv["file_bytes"],
                   snapshot_attempt=terminal["name"] if mode == "save" else Path(kv["path"]).parent.name,
                   stored_tokens=kv["stored_tokens"], verify_s=kv["verify_s"], seal_s=kv["seal_s"])
    if mode == "mmap512":
        # Ordinary mmap uses the file, but has no separate expert reader.
        row["restore_read_bytes"] = 2 * row["snapshot_bytes"]
    elif row["kind"] == "guest" and not row["io_issues"]:
        reads = [g["aligned_reader_bytes"] for g in groups]
        row["reader_bytes_by_step"] = reads
        if reads != [PLAIN_STEP] * row["output_tokens"]:
            row["io_issues"].append("Decode did not read six experts per routed layer")
        elif not PLAIN_STEP <= row["prefill_bytes"] <= FULL_PASS or row["prefill_bytes"] % gcd(SMALL_BYTES, LARGE_BYTES):
            row["io_issues"].append("Prompt reads incompatible with one-pass expert sizes")
        else:
            # Charge two complete file reads for validation and restoration. The
            # earlier save writes and seals the file outside the reopen window.
            row["restore_read_bytes"] = 2 * row["snapshot_bytes"] if restoring else 0
            row["charged_prefill_bytes"] = row["prefill_bytes"] + row["restore_read_bytes"]
            row["total_expert_bytes"] = row["prefill_bytes"] + row["decode_bytes"]


def check_prefixes(rows):
    for prompt in {r["prompt"] for r in rows}:
        good = [r for r in rows if r["prompt"] == prompt and not r["issues"]]
        if len({tuple(r["input_ids"]) for r in good}) > 1:
            for row in good:
                row["issues"].append("Input token IDs changed across runs of one prompt")
    save, = (r for r in rows if r["mode"] == "save")
    for row in rows:
        if row["mode"] not in ("load", "mapped", "mmap512") or row["issues"]:
            continue
        if save["issues"] or row["source"] != save["id"] or any(
                row[k] != save[k] for k in ("snapshot_attempt", "snapshot_sha256", "snapshot_bytes", "stored_tokens")):
            row["issues"].append("Restore cannot be linked to the original snapshot")
            continue
        row["expected_reused_tokens"] = prefix_length(save["input_ids"], row["input_ids"])
        if row["reused_tokens"] != row["expected_reused_tokens"]:
            row["issues"].append("Reuse differs from exact token prefix length")


def summarize_arm(rows):
    result = arm_summary(rows)
    for key in ("evaluated_tokens", "reused_tokens", "snapshot_bytes", "verify_s", "seal_s",
                "restore_read_bytes", "charged_prefill_bytes"):
        values = [r.get(key) for r in rows if not r["issues"]]
        result["median_" + key] = median(values) if len(values) == len(rows) and all(map(number, values)) else None
    return result


def clock(row, key):
    if not row["issues"] and not row["timing_issues"]:
        return fraction(row[key])


def both_answers(prior, reopen):
    # Start the second request after the prior process exits and its file is
    # sealed. Load verification already runs inside the second request clock.
    exit_s, last = clock(prior, "process_exit_s"), clock(reopen, "last_visible_s")
    if exit_s is not None and last is not None:
        return exit_s + fraction(prior["seal_s"]) + last


def charged(row):
    if not row["issues"] and not row["io_issues"]:
        return fraction(row["charged_prefill_bytes"])


def score_document(doc, rows):
    check_prefixes(rows)
    refs = {r["prompt"]: r for r in rows if r["kind"] == "native"}
    guests = [r for r in rows if r["kind"] == "guest"]
    for row in guests:
        ref = refs[row["prompt"]]
        row.update(reference_id=ref["id"], matches_reference_ids=compare_ids(row, ref))

    prior, save = [next(r for r in guests if r["prompt"] == doc["prior"] and r["mode"] == mode)
                   for mode in ("plain", "save")]
    reopened = [r for r in guests if r["prompt"] == doc["reopen"]]
    arms = {"prior_plain": [prior], "save": [save],
            "reopen_plain": [r for r in reopened if r["mode"] == "plain"],
            "load": [r for r in reopened if r["mode"] == "load"]}
    result = {"pairs": [], "arms": {k: summarize_arm(v) for k, v in arms.items()}}
    changes = {}
    for rep in (1, 2):
        plain, load = [next(r for r in reopened if r["repeat"] == rep and r["mode"] == mode)
                       for mode in ("plain", "load")]
        control, resumed = both_answers(prior, plain), both_answers(save, load)
        pair = dict(repeat=rep, plain_id=plain["id"], load_id=load["id"],
                    plain_both_answers_s=as_float(control), resumed_both_answers_s=as_float(resumed))
        deltas = {
            "first_visible": reduction(clock(plain, "first_visible_s"), clock(load, "first_visible_s")),
            "last_visible": reduction(clock(plain, "last_visible_s"), clock(load, "last_visible_s")),
            "charged_prefill_bytes": reduction(charged(plain), charged(load)),
            "both_answers": reduction(control, resumed),
        }
        for key, change in deltas.items():
            changes.setdefault(key, []).append(change)
            pair[key + "_reduction_percent"] = as_float(change)
        result["pairs"].append(pair)

    medians = {k: median(v) if None not in v else None for k, v in changes.items()}
    for key, value in medians.items():
        result["median_paired_" + key + "_reduction_percent"] = as_float(value)
    for key, target in (("first_visible", 25), ("charged_prefill_bytes", 15)):
        value = medians[key]
        result[f"{key}_at_least_{target}_percent"] = value >= target if value is not None else None
    result.update(
        all_guest_ids_match_reference=yes_all(r["matches_reference_ids"] for r in guests),
        all_restored_prefixes_verified=yes_all(
            r["reused_tokens"] > 0 if not r["issues"] else None for r in arms["load"]),
        all_guests_within_3gib_no_swap=yes_all(
            r["peak_rss_kib"] <= 3 * 2**20 and r["process_swap_kib"] == 0 if not r["issues"] else None for r in guests),
        all_exact_gold=yes_all(r["exact_gold"] if not r["issues"] else None for r in rows),
        all_ended_below_cap=yes_all(r["natural_stop"] if not r["issues"] else None for r in rows))
    result["primary"] = yes_all(result[k] for k in ENDPOINTS)
    result["secondary"] = result["charged_prefill_bytes_at_least_15_percent"]
    return result


def analyze(plan_path, plan_digest, raw_dir):
    plan, manifest, rows, records = read_study(plan_path, plan_digest, raw_dir)
    validate_design(plan)
    for row in rows:
        prepare(row, records[row["id"]])
    by_doc = {name: score_document(doc, [r for r in rows if r["prompt"] in (doc["prior"], doc["reopen"])])
              for name, doc in plan["documents"].items()}
    registered = {k: yes_all(d[k] for d in by_doc.values())
                  for k in (*ENDPOINTS, "charged_prefill_bytes_at_least_15_percent", "primary", "secondary")}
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
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["registered"], indent=2))


if __name__ == "__main__":
    main()
