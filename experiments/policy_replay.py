#!/usr/bin/env python3
"""Replay three pinned Kimi route traces against exact global cache budgets."""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

from replay import ByteLRU, SegmentedLRU, inspect_model, read_trace

ROOT = Path(__file__).resolve().parent.parent
MIB = 1 << 20
BUDGETS = (1536, 2048, 3072, 4096, 5120)
MODEL_SHA256 = "74e9aa21a6a6e90d6ff56b7ec311f830a0b6cf88ff7dababacc8f34c867bde1e"
MODEL_BYTES = 10540748320
LAYOUT_SHA256 = "406890e86497a4cbb00cfbaee1d5c04b32b9a60b2a2f034969ce63e2eb5b35e4"
TRACE_SHA256 = {
    "coding": "c8154df065e6e470041f7fd9edb2a1e5e765ae4c01c40396eceb2662780cac94",
    "cooking": "decdcf5c4a255f80279b0646f088d7146c74ce163b70329410c04ef2b046b645",
    "editing": "5d5d063488a6d49eca546da01583eb63330ea96507d5971a9441abd5e88acef9",
}
POLICIES = {"lru": ByteLRU, "segmented_lru": SegmentedLRU}


class CountPops(OrderedDict):
    """Count the underlying removal operations without changing cache decisions."""
    pops = 0

    def popitem(self, last=True):
        item = super().popitem(last=last)
        self.pops += 1
        return item

    def pop(self, key):
        value = super().pop(key)
        self.pops += 1
        return value


def replay_policy(create_cache, capacity, sizes, routes, tokens):
    cache = create_cache(capacity, sizes)
    if isinstance(cache, ByteLRU):
        cache.entries = CountPops()
        queues = [cache.entries]
    else:
        cache.protected, cache.probation = CountPops(), CountPops()
        queues = [cache.protected, cache.probation]
    seen = set()
    result = {}
    for phase in ("prompt", "decode"):
        previous_count = sum(len(q) for q in queues)
        previous_pops = sum(q.pops for q in queues)
        start_used = cache.used
        missed = loaded = compulsory = 0
        for key in routes[phase]:
            amount = cache.access(key)
            if amount:
                missed += 1
                loaded += amount
                if key not in seen:
                    compulsory += amount
                    seen.add(key)
        # All expert entries in this model fit even the smallest budget.
        evicted = previous_count + missed - sum(len(q) for q in queues)
        result[phase] = {
            "cache_bytes_at_start": start_used, "cache_bytes_at_end": cache.used,
            "misses": missed, "read_bytes": loaded, "read_mib_per_forward_token": loaded / (MIB * tokens[phase]),
            "first_use_bytes": compulsory, "reload_bytes": loaded - compulsory,
            "evicted_entries": evicted, "queue_pop_operations": sum(q.pops for q in queues) - previous_pops,
        }
    return result


def comparison(lru_bytes, segmented_bytes, tokens):
    saved = lru_bytes - segmented_bytes
    return {"read_mib_saved_per_forward_token": saved / (tokens * MIB),
            "read_percent_saved_vs_lru": 100 * saved / lru_bytes if lru_bytes else None}


def run(path):
    if path.stat().st_size != MODEL_BYTES:
        raise ValueError("GGUF length differs from the pinned model")
    model = inspect_model(path)
    # Only layout and routes can change these modeled results. Hash the canonical metadata
    # consumed by the replay, independently of the filesystem name and GGUF tensor values.
    layout = {k: v for k, v in model.items() if k != "file"}
    digest = hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != LAYOUT_SHA256:
        raise ValueError("GGUF layout differs from the pinned model")
    sizes = {layer: v["bytes_per_expert"] for layer, v in model["layers"].items()}
    if max(sizes.values()) > min(BUDGETS) * MIB:
        raise ValueError("Oversize expert invalidates eviction accounting")
    report = {
        "schema_version": 1, "model_sha256_pinned": MODEL_SHA256, "validated_layout_sha256": digest,
        "model_bytes": MODEL_BYTES, "capacities_mib": BUDGETS,
        "replay_implementation_sha256": hashlib.sha256(Path(__file__).with_name("replay.py").read_bytes()).hexdigest(),
        "method": ("One token-serial global cache of complete routed expert payloads, initially empty per trace. "
                   "Decode inherits prompt state. First use charges the expert in full. Reuse after eviction charges "
                   "a reload. One modeled MiB is 1,048,576 bytes. Segmented LRU protects repeat hits in at most 80% "
                   "of the payload budget. Positive savings mean fewer bytes for segmented LRU. Queue pops count "
                   "OrderedDict.pop and popitem calls, including transfers, and do not measure CPU time. "
                   "Payload traffic excludes non-routed weights, page rounding, engine metadata and I/O overhead. "
                   "Wall time and physical I/O require separate measurements."),
        "traces": {}, "pooled": [],
    }
    for case, expected in TRACE_SHA256.items():
        routes, tokens, sha = read_trace(ROOT / f"results/routes/{case}.jsonl", model)
        if sha != expected or tokens["decode"] != 96:
            raise ValueError(f"Unexpected trace revision for {case}")
        cells = []
        for cap in BUDGETS:
            cell = {"capacity_mib": cap}
            for key, cls in POLICIES.items():
                cell[key] = replay_policy(cls, cap * MIB, sizes, routes, tokens)
            cell["segmented_vs_lru"] = {phase: comparison(cell["lru"][phase]["read_bytes"],
                                                         cell["segmented_lru"][phase]["read_bytes"], tokens[phase])
                                        for phase in ("prompt", "decode")}
            cells.append(cell)
        report["traces"][case] = {"sha256": sha, "forward_tokens": dict(tokens), "cells": cells}
    for i, cap in enumerate(BUDGETS):
        summary = {"capacity_mib": cap}
        for phase in ("prompt", "decode"):
            traces = report["traces"].values()
            n = sum(t["forward_tokens"][phase] for t in traces)
            reads = {p: sum(t["cells"][i][p][phase]["read_bytes"] for t in traces) for p in POLICIES}
            summary[phase] = {"forward_tokens": n, "read_mib_per_forward_token": {p: b / (MIB * n) for p, b in reads.items()},
                              **comparison(reads["lru"], reads["segmented_lru"], n)}
        report["pooled"].append(summary)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="previously checksum-verified pinned Kimi Q4_K_M GGUF")
    parser.add_argument("--output", type=Path, required=True, help="new result JSON file")
    args = parser.parse_args()
    try:
        result = run(args.model)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
