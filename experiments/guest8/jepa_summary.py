#!/usr/bin/env python3
"""Reconstruct every live retention decision and audit the three-way Kimi trial."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import jepa_train as model
from layer2_summary import read_cache_study
from length_trial import save
from ngram_summary import demand
from ngram_trial import load_plan
from ranked_summary import RESULTS, TRACE, layer_sizes

PLAN = RESULTS / "kimi-jepa-plan.json"
PLAN_SHA = "15e77f4be3eb3d36d788ca886f01bc2fb6cff6e9de4fe0f738ab1c52eaf2407f"
POLICIES = {"ranked": "current_only", "direct": "direct", "jepa": "jepa"}


def policies(plan, trainer=model):
    expected = {"experiments/guest8/jepa_data.py", "experiments/guest8/jepa_train.py"}
    if trainer is not model:
        expected.add("experiments/guest8/jepa_equal.py")
    if "calibration" in plan["training"]:
        expected.add("experiments/guest8/jepa_gate.py")
    demand(plan["training"]["sources"].keys() == expected, "Unexpected training sources")
    for path, digest in plan["training"]["sources"].items():
        demand(hashlib.sha256((RESULTS.parent / path).read_bytes()).hexdigest() == digest,
               "Different training code")
    params, info = trainer.fit()
    if "calibration" in plan["training"]:
        for field in ("calibration", "calibration_visits", "equal_header_sha256"):
            demand(plan["training"][field] == info[field], f"Wrong calibration metadata for {field}")
    for field in ("direct_parameter_bytes", "jepa_parameter_bytes", "training_steps", "examples"):
        demand(plan["training"][field] == info[field], f"Wrong training metadata for {field}")
    demand(hashlib.sha256(trainer.header(params).encode()).hexdigest() == plan["training"]["header_sha256"],
           "Generated header differs from frozen model")
    return params


def replay(row, guest, params, sizes, predict=model.predict, calibration=None):
    mode = row["mode"]
    policy = POLICIES[mode]
    count = len(sizes) * row["output_tokens"]
    stderr = guest["engine_raw"]["stderr"]
    lines = [s for s in stderr.splitlines() if s.startswith("bmoe: retention")]
    demand(guest["measurement"]["retention_trace"] == {"policy": policy, "rows": count}
           and len(lines) == count + 1 and lines[0] == f"bmoe: retention_trace policy={policy} rows={count}",
           "Wrong trace metadata")
    counters = re.findall(r"^bmoe: predictor policy=(\w+) calls=(\d+) cpu_ns=(\d+) history_bytes=(\d+)$",
                          stderr, re.M)
    walls = re.findall(r"^bmoe: predictor_wall_ns=(\d+)$", stderr, re.M)
    demand(len(counters) == len(walls) == 1 and counters[0][:2] == (policy, str(count)),
           "Missing or invalid predictor metrics")
    history_bytes = int(counters[0][3])
    demand(history_bytes == (3456 if mode == "ranked" else 10368), "Unexpected policy state")
    row.update(predictor_calls=count, predictor_cpu_ns=int(counters[0][2]),
               predictor_wall_ns=int(walls[0]), history_bytes=history_bytes)
    scores = {layer: [0] * 64 for layer in sizes}
    past = {layer: [] for layer in sizes}
    held = {layer: () for layer in sizes}
    routes = bytearray()
    ceiling_bytes = 0
    # Exploratory diagnostic. Reproduce the baseline alongside each learner
    # to distinguish new hits from lost opportunities on the exact same demand.
    baseline = {layer: () for layer in sizes}
    gated = calibration is not None and mode != "ranked"
    ungated = {layer: () for layer in sizes}
    raw = dict(hits=0, decode_bytes=0, gained_hits=0, lost_hits=0, different_incoming_pairs=0)
    gained = lost = moved = delta = 0
    for step in range(1, row["output_tokens"] + 1):
        hits = width = 0
        for layer, payload in sizes.items():
            match = TRACE.fullmatch(lines[(step - 1) * len(sizes) + layer])
            demand(match and (int(match[1]), int(match[2])) == (step, layer), "Invalid route order")
            ids = list(map(int, match[3].split(",")))
            demand(len(set(ids)) == 6 and max(ids) < 64, "Invalid expert IDs")
            routes.extend(ids)
            # Charge demand using only the pair retained on the previous step.
            used = len(set(held[layer]).intersection(ids))
            prior = set(held[layer])
            ranked = set(baseline[layer])
            if gated:
                # The model history depends on routing only. Charge the earlier
                # unconstrained pair before learning this visit's scores.
                alternative = set(ungated[layer])
                would_hit = len(alternative.intersection(ids))
                raw["hits"] += would_hit
                raw["decode_bytes"] += (6 - would_hit) * payload
                raw["gained_hits"] += len((alternative - ranked).intersection(ids))
                raw["lost_hits"] += len((ranked - alternative).intersection(ids))
                raw["different_incoming_pairs"] += int(alternative != ranked)
            gain = len((prior - ranked).intersection(ids))
            loss = len((ranked - prior).intersection(ids))
            gained += gain
            lost += loss
            moved += int(prior != ranked)
            delta += (gain - loss) * payload
            hits += used
            width += (6 - used) * payload
            history = past[layer]
            # Diagnostic lower bound on requests with perfect hindsight.
            possible = min(2, len(set(history[0]).intersection(ids))) if history else 0
            ceiling_bytes += (6 - possible) * payload
            state = [7 * s // 8 for s in scores[layer]]
            for i in ids:
                state[i] += 64
            scores[layer] = state
            baseline[layer] = sorted(ids, key=lambda i: -state[i])[:2]
            if mode == "ranked":
                values = [state[i] for i in ids]
            else:
                x = []
                for rank, i in enumerate(ids, 1):
                    prior = [r.index(i) + 1 if i in r else 0 for r in history]
                    x.append(model.features(layer, rank, state[i], prior + [0] * (4 - len(prior))))
                values = predict(params, np.array(x), mode == "jepa")
            order = sorted(range(6), key=lambda j: -values[j])
            held[layer] = tuple(ids[j] for j in order[:2])
            if gated:
                ungated[layer] = held[layer]
                gap = sum(int(values[j]) for j in order[:2]) - sum(
                    int(values[ids.index(i)]) for i in baseline[layer])
                if gap < calibration[mode]["cutoff"]:
                    held[layer] = tuple(baseline[layer])
            demand(held[layer] == tuple(map(int, match[4].split(","))),
                   f"Wrong retained pair at step {step}, layer {layer}")
            past[layer] = [ids, *history[:3]]
        demand((hits, width) == (row["cache_hits_by_step"][step-1], row["reader_bytes_by_step"][step-1]),
               "Replay disagrees with live hits or bytes")
    row["exploratory_vs_ranked"] = dict(gained_hits=gained, lost_hits=lost, saved_bytes=delta,
                                         different_incoming_pairs=moved)
    if gated:
        row["ungated_replay"] = raw
    row.update(route_sha256=hashlib.sha256(routes).hexdigest(), perfect_foresight_min_bytes=ceiling_bytes)


def compare(rows):
    for row in rows:
        demand(not (row["issues"] or row["io_issues"] or row["timing_issues"]),
               f"Incomplete audit for {row['id']}")
    totals = {mode: 0 for mode in POLICIES}
    by_prompt = {}
    eligible = True
    no_regression = True
    for name in sorted({r["prompt"] for r in rows}):
        subset = [r for r in rows if r["prompt"] == name]
        ref, = (r for r in subset if r["kind"] == "native")
        guests = {r["mode"]: r for r in subset if r["kind"] == "guest"}
        demand(len(subset) == 4 and guests.keys() == POLICIES.keys(), "Incomplete crossover")
        amounts = {}
        for mode, row in guests.items():
            row["matches_reference_ids"] = row["output_ids"] == ref["output_ids"]
            amounts[mode] = row["decode_bytes"]
            totals[mode] += row["decode_bytes"]
        checks = dict(identical_ids=all(r["matches_reference_ids"] for r in guests.values()),
                      identical_routes=len({r["route_sha256"] for r in guests.values()}) == 1,
                      identical_prefill_bytes=len({r["prefill_bytes"] for r in guests.values()}) == 1,
                      no_swap=all(r["process_swap_kib"] == 0 for r in guests.values()))
        if all(checks.values()):
            for r in guests.values():
                if "exploratory_vs_ranked" in r:
                    diff = r["exploratory_vs_ranked"]
                    demand(r["decode_bytes"] + diff["saved_bytes"] == guests["ranked"]["decode_bytes"]
                           and r["hits"] - guests["ranked"]["hits"] == diff["gained_hits"] - diff["lost_hits"],
                           "Baseline accounting disagrees with observed demand")
        eligible &= all(checks.values())
        no_regression &= amounts["jepa"] == min(amounts.values())
        by_prompt[name] = dict(**checks, decode_bytes=amounts,
                               matches_gold=ref["exact_gold"], output_tokens=ref["output_tokens"])
    demand(len(by_prompt) == 3, "Expected three tasks")
    gains = {m: 100 * (1 - totals["jepa"] / totals[m]) for m in ("ranked", "direct")}
    primary = no_regression and all(100 * totals["jepa"] <= 99 * totals[m] for m in gains)
    return dict(by_prompt=by_prompt, total_decode_bytes=totals, jepa_reduction_pct=gains,
                eligible=eligible, no_task_regression=no_regression, primary=primary if eligible else None)


def paired_diagnostic(direct, jepa, sizes, logistic):
    """Score incoming pairs on observed demand. Logistic is a replay control only."""
    previous = {layer: (set(), set(), set()) for layer in sizes}
    history = {layer: [] for layer in sizes}
    scores = {layer: [0] * 64 for layer in sizes}
    changed = gained = lost = delta = simulated_hits = simulated_bytes = 0
    for left, right in zip(direct, jepa, strict=True):
        demand(left[:3] == right[:3], "Mismatched routes for paired diagnostic")
        layer = int(left[1])
        ids = list(map(int, left[2].split(",")))
        first, second, simple = previous[layer]
        gain = len((second - first).intersection(ids))
        loss = len((first - second).intersection(ids))
        changed += int(first != second)
        gained += gain
        lost += loss
        delta += (gain - loss) * sizes[layer]
        hits = len(simple.intersection(ids))
        simulated_hits += hits
        simulated_bytes += (6 - hits) * sizes[layer]

        # Fit no parameters on the evaluation documents. Reconstruct the
        # original pilot's logistic ranks, keeping the previous four visits.
        state = [7 * s // 8 for s in scores[layer]]
        features = []
        prior = history[layer]
        for rank, i in enumerate(ids, 1):
            state[i] += 64
            h = [order.get(i, 0) for order in prior]
            features.append(model.features(layer, rank, state[i], h + [0] * (4 - len(h))))
        scores[layer] = state
        history[layer] = [{i: k for k, i in enumerate(ids, 1)}, *prior[:3]]
        values = model.predict(logistic, np.array(features), False)
        best = sorted(range(6), key=lambda j: -values[j])[:2]
        previous[layer] = (set(map(int, left[3].split(","))), set(map(int, right[3].split(","))),
                           {ids[j] for j in best})
    return dict(different_incoming_pairs=changed, jepa_gained_hits=gained, jepa_lost_hits=lost,
                jepa_saved_bytes=delta, logistic_replay_hits=simulated_hits,
                logistic_replay_requested_bytes=simulated_bytes)


def score_matched(rows, records, sizes):
    pilot = policies(json.loads(PLAN.read_bytes()))
    result = {}
    for name in sorted({r["prompt"] for r in rows}):
        subset = {r["mode"]: r for r in rows if r["prompt"] == name}
        traces = []
        for mode in ("direct", "jepa"):
            key = subset[mode]["id"]
            attempt, = (a for a in records[key] if "receipt" in a)
            traces.append(TRACE.findall(attempt["guest"]["engine_raw"]["stderr"]))
        diag = paired_diagnostic(*traces, sizes, pilot)
        demand(diag["jepa_saved_bytes"] == subset["direct"]["decode_bytes"] - subset["jepa"]["decode_bytes"]
               and diag["jepa_gained_hits"] - diag["jepa_lost_hits"] == subset["jepa"]["hits"] - subset["direct"]["hits"],
               "Direct versus latent accounting differs from engine")
        result[name] = diag
    return result


def score_gate(rows):
    result = {}
    ranked = sum(r["hits"] for r in rows if r["mode"] == "ranked")
    for mode in ("direct", "jepa"):
        cells = [r for r in rows if r["mode"] == mode]
        fields = ("hits", "decode_bytes", "gained_hits", "lost_hits", "different_incoming_pairs")
        raw = {k: sum(r["ungated_replay"][k] for r in cells) for k in fields}
        live = {k: sum(r[k] if k in ("hits", "decode_bytes") else r["exploratory_vs_ranked"][k]
                       for r in cells) for k in fields}
        for arm in (raw, live):
            demand(arm["hits"] == ranked + arm["gained_hits"] - arm["lost_hits"],
                   "Displacement totals disagree with ranked hits")
        result[mode] = dict(live=live, ungated_replay=raw,
                            secondary=raw["lost_hits"] > 0 and 2 * live["lost_hits"] <= raw["lost_hits"]
                            and live["decode_bytes"] < raw["decode_bytes"])
    return result


def analyze(args):
    design = load_plan(args)
    demand(design["settings"]["predictive"] is True, "Unexpected plan")
    plan, manifest, rows, records = read_cache_study(args.plan, args.plan_sha256, args.raw_dir)
    trainer = model
    calibration = plan["training"].get("calibration")
    if calibration is not None:
        import jepa_gate as trainer
    elif plan["training"].get("direct_target") == "next_use_centered":
        import jepa_equal as trainer
    params, sizes = policies(plan, trainer), layer_sizes()
    for row in rows:
        if row["kind"] == "guest" and not (row["issues"] or row["io_issues"]):
            attempt, = (a for a in records[row["id"]] if "receipt" in a)
            replay(row, attempt["guest"], params, sizes, trainer.predict, calibration)
    report = dict(schema_version=1, plan=plan, plan_sha256=args.plan_sha256, manifest=manifest,
                  observations=rows, registered=compare(rows), raw_attempts=records)
    if calibration is not None and report["registered"]["eligible"]:
        report["gate_diagnostic"] = score_gate(rows)
    elif trainer is not model and report["registered"]["eligible"]:
        report["matched_diagnostic"] = score_matched(rows, records, sizes)
    return report


def verify_report(args):
    """Rebuild artifacts under fixed local names, then repeat the full audit."""
    plan = load_plan(args)
    stored = json.loads(args.verify.read_bytes())
    with tempfile.TemporaryDirectory() as directory:
        args.raw_dir = Path(directory)
        save(args.raw_dir / "manifest.json", stored["manifest"])
        for cell in plan["order"]:
            records = stored["raw_attempts"][cell["id"]]
            for i, a in enumerate(records, 1):
                dest = args.raw_dir / cell["id"] / f"attempt-{i:02d}"
                dest.mkdir(parents=True)
                for key in ("guest", "receipt"):
                    if key in a:
                        save(dest / (key + ".json"), a[key])
                if "boot_log" in a:
                    (dest / "boot.log").write_bytes(a["boot_log"].encode())
        fresh = analyze(args)
    demand(stored == fresh, "Published report and reconstructed results differ")
    return fresh


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--plan-sha256", default=PLAN_SHA)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-dir", type=Path)
    source.add_argument("--verify", type=Path, help="audit a combined report offline without a GGUF")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.out) != bool(args.raw_dir):
        parser.error("use --raw-dir with --out, or --verify alone")
    if args.verify:
        report = verify_report(args)
    else:
        report = analyze(args)
        save(args.out, report)
    print(json.dumps(report["registered"], indent=2))
