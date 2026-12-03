#!/usr/bin/env python3
r"""Replay a token-major JSONL MoE route trace against a byte-budgeted RAM cache.

Read a single complete GGUF (v2/v3) without reading its tensor payload. Example:
  python replay.py --model kimi.gguf --trace routes.jsonl --ram-gib 4 8 16 \
    --reserve-gib 1.5 --runtime-gib 0.5 --bandwidth-gbps 1.0 --output report.json

Each JSON line must contain phase ("prompt" or "decode"), token_index, layer and
experts (selected zero-based IDs). Within each phase, token indices are contiguous;
each token must include all routed layers in ascending order. Use one trace per chat.
"""
import argparse
from collections import Counter, OrderedDict, defaultdict
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import re
import struct
import sys

# (values in block, on-disk bytes in block), ggml v b12939. Includes quant scales.
# Source: https://github.com/ggml-org/llama.cpp/blob/b12939/ggml/src/ggml.c
BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
    7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110),
    12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50),
    20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
    24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66),
    39: (32, 17), 40: (64, 36), 41: (128, 18), 42: (64, 18), 43: (1, 1),
}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}
PROJECTION = re.compile(r"blk\.(\d+)\.ffn_(up|gate|down|gate_up)_exps\.weight")
GIB = 1 << 30


class HeaderReader:
    def __init__(self, handle, length):
        self.file = handle
        self.length = length
        if self.read(4) != b"GGUF":
            raise ValueError("invalid GGUF magic")
        raw_version = self.read(4)
        self.endian = "<" if raw_version[0] else ">"
        self.version = struct.unpack(self.endian + "I", raw_version)[0]
        if self.version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {self.version}")

    def read(self, n):
        data = self.file.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF header")
        return data

    def number(self, fmt):
        return struct.unpack(self.endian + fmt, self.read(struct.calcsize(fmt)))[0]

    def skip(self, n):
        if n > self.length - self.file.tell():
            raise ValueError("GGUF metadata extends beyond end of file")
        self.file.seek(n, 1)

    def string(self, keep=True):
        size = self.number("Q")
        if not keep:
            return self.skip(size)
        if size > (1 << 20):
            raise ValueError("excessive GGUF key, name or architecture string length")
        return self.read(size).decode("utf-8")

    def metadata(self, kind, keep):
        if kind in SCALARS:
            return self.number(SCALARS[kind])
        if kind == 8:
            return self.string(keep)
        if kind != 9:
            raise ValueError(f"unknown GGUF metadata type {kind}")
        elem, count = self.number("I"), self.number("Q")
        if elem in SCALARS:
            self.skip(count * struct.calcsize(SCALARS[elem]))
        elif elem == 8:
            if count > (self.length - self.file.tell()) // 8:
                raise ValueError("invalid GGUF array length")
            for _ in range(count):
                self.string(False)
        else:
            raise ValueError(f"unsupported GGUF array element type {elem}")
        if keep:
            raise ValueError("expected scalar GGUF metadata")


def inspect_model(path):
    length = path.stat().st_size
    with path.open("rb") as source:
        reader = HeaderReader(source, length)
        tensor_count, kv_count = reader.number("Q"), reader.number("Q")
        fields = {}
        for _ in range(kv_count):
            key = reader.string()
            keep = (key in ("general.alignment", "general.architecture", "split.count")
                    or key.endswith((".expert_count", ".expert_used_count")))
            value = reader.metadata(reader.number("I"), keep)
            if keep:
                if key in fields:
                    raise ValueError(f"duplicate GGUF metadata key {key}")
                fields[key] = value
        if fields.get("split.count", 1) != 1:
            raise ValueError("sharded GGUF unsupported; use a merged GGUF")
        alignment = fields.get("general.alignment", 32)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("invalid GGUF alignment")

        regions, layer_parts, names = [], defaultdict(dict), set()
        other_bytes = 0
        for _ in range(tensor_count):
            name, rank = reader.string(), reader.number("I")
            if name in names or not 1 <= rank <= 4:
                raise ValueError(f"duplicate tensor or invalid rank: {name}")
            names.add(name)
            dims = tuple(reader.number("Q") for _ in range(rank))
            ggtype, offset = reader.number("I"), reader.number("Q")
            if ggtype not in BLOCKS:
                raise ValueError(f"unsupported GGML type {ggtype} in {name}")
            block, encoded = BLOCKS[ggtype]
            if min(dims) < 1 or dims[0] % block or offset % alignment:
                raise ValueError(f"invalid quantized row length, dimensions, or offset: {name}")
            size = (dims[0] // block) * encoded * math.prod(dims[1:])
            regions.append((offset, offset + size))
            match = PROJECTION.fullmatch(name)
            if match:
                if rank != 3:
                    raise ValueError(f"expected a 3-D routed expert tensor: {name}")
                layer_parts[int(match[1])][match[2]] = (dims[2], size // dims[2], offset)
            else:
                # Other tensors, including shared experts and small biases/scales, stay resident.
                if name.endswith("_exps.weight") or name.endswith("_chexps.weight"):
                    raise ValueError(f"unrecognized routed expert projection layout: {name}")
                other_bytes += size
        header_end = reader.file.tell()
        data_start = (header_end + alignment - 1) // alignment * alignment
        last_end = 0
        for start, end in sorted(regions):
            if start < last_end or end > length - data_start:
                raise ValueError("GGUF tensor data overlaps or extends beyond file")
            last_end = end

    if not layer_parts:
        raise ValueError("no supported routed MoE weight tensors")
    arch = fields.get("general.architecture", "")
    n_experts = fields.get(f"{arch}.expert_count")
    top_k = fields.get(f"{arch}.expert_used_count")
    if top_k is not None and (type(top_k) is not int or top_k <= 0):
        raise ValueError("invalid GGUF expert_used_count")
    layers = {}
    for layer, parts in sorted(layer_parts.items()):
        if set(parts) not in ({"gate", "up", "down"}, {"gate_up", "down"}):
            raise ValueError(f"incomplete or mixed expert projections in layer {layer}: {list(parts)}")
        counts = {value[0] for value in parts.values()}
        if len(counts) != 1:
            raise ValueError(f"inconsistent expert dimensions in layer {layer}")
        count = counts.pop()
        if (n_experts is not None and count != n_experts) or (top_k and top_k > count):
            raise ValueError(f"GGUF metadata disagrees with tensor dimensions in layer {layer}")
        part_bytes = {name: v[1] for name, v in sorted(parts.items())}
        layers[layer] = {"expert_count": count, "bytes_per_expert": sum(part_bytes.values()),
                         "projection_bytes_per_expert": part_bytes,
                         "projection_file_offsets": {name: data_start + v[2] for name, v in sorted(parts.items())}}
    expert_bytes = sum(v["expert_count"] * v["bytes_per_expert"] for v in layers.values())
    return {"file": path.name, "file_bytes": length, "gguf_version": reader.version,
            "architecture": arch, "tensor_count": tensor_count, "selected_per_layer": top_k,
            "resident_non_routed_tensor_bytes": other_bytes, "routed_tensor_bytes": expert_bytes,
            "header_padding_and_other_file_bytes": length - other_bytes - expert_bytes,
            "layers": layers}


def expert_slices(model, layer, expert_id):
    """Return sorted (absolute GGUF file offset, byte length) for one routed expert."""
    info = model["layers"][layer]
    if type(expert_id) is not int or not 0 <= expert_id < info["expert_count"]:
        raise ValueError(f"invalid expert ID {expert_id} for layer {layer}")
    return sorted((info["projection_file_offsets"][name] + expert_id * size, size)
                  for name, size in info["projection_bytes_per_expert"].items())


def read_trace(path, model):
    ordered_layers = list(model["layers"])
    phase_tokens = Counter()
    routes = {"prompt": [], "decode": []}
    previous_token = None
    layer_position = 0
    digest = hashlib.sha256()
    observed_k = {}
    with path.open("rb") as handle:
        for lineno, line in enumerate(handle, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                phase, token, layer, experts = (row[k] for k in ("phase", "token_index", "layer", "experts"))
                if phase not in ("prompt", "decode") or type(token) is not int or token < 0:
                    raise ValueError("invalid phase or token_index")
                if type(layer) is not int or layer not in model["layers"]:
                    raise ValueError("invalid routed layer")
                if not isinstance(experts, list) or not experts:
                    raise ValueError("experts must be a nonempty list")
                n = model["layers"][layer]["expert_count"]
                if any(type(e) is not int or not 0 <= e < n for e in experts):
                    raise ValueError("expert outside range or noninteger")
                k = model["selected_per_layer"] or observed_k.setdefault(layer, len(experts))
                if len(experts) != k or len(set(experts)) != k:
                    raise ValueError(f"expected {k} distinct selected experts")
                if (phase, token) != previous_token:
                    if previous_token:
                        prev_phase, prev_index = previous_token
                        if layer_position != len(ordered_layers):
                            raise ValueError(f"partial layer coverage at {previous_token}")
                        if phase == prev_phase and token != prev_index + 1:
                            raise ValueError("noncontiguous token_index")
                        if prev_phase == "decode" and phase != prev_phase:
                            raise ValueError("prompt after decode")
                    previous_token, layer_position = (phase, token), 0
                    phase_tokens[phase] += 1
                if layer_position >= len(ordered_layers) or layer != ordered_layers[layer_position]:
                    raise ValueError("unexpected layer order, missing layer, or duplicate row")
                layer_position += 1
                routes[phase].extend((layer, e) for e in experts)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"trace line {lineno}: {exc}") from exc
    if previous_token is None or layer_position != len(ordered_layers):
        raise ValueError("empty trace or incomplete final token")
    if not phase_tokens["decode"]:
        raise ValueError("trace has no decode steps")
    return routes, phase_tokens, digest.hexdigest()


class ByteLRU:
    def __init__(self, capacity, sizes):
        self.capacity, self.sizes = capacity, sizes
        self.entries = OrderedDict()
        self.used = 0

    def access(self, key):
        if key in self.entries:
            self.entries.move_to_end(key)
            return 0
        size = self.sizes[key[0]]
        if size <= self.capacity:
            while self.used + size > self.capacity:
                old, _ = self.entries.popitem(last=False)
                self.used -= self.sizes[old[0]]
            self.entries[key] = None
            self.used += size
        return size


class SegmentedLRU:
    """Start entries on probation. Protect repeat hits in up to 80% of cache bytes."""
    def __init__(self, capacity, sizes):
        self.capacity, self.sizes = capacity, sizes
        self.probation, self.protected = OrderedDict(), OrderedDict()
        self.used = self.hot_bytes = 0
        self.hot_limit = 4 * capacity // 5

    def access(self, key):
        size = self.sizes[key[0]]
        if key in self.protected:
            self.protected.move_to_end(key)
            return 0
        if key in self.probation:
            self.probation.pop(key)
            self.protected[key] = size
            self.hot_bytes += size
            while self.hot_bytes > self.hot_limit:
                old, demoted = self.protected.popitem(last=False)
                self.hot_bytes -= demoted
                self.probation[old] = demoted
            return 0
        if size <= self.capacity:
            while self.used + size > self.capacity:
                if self.probation:
                    _, evicted = self.probation.popitem(last=False)
                else:
                    _, evicted = self.protected.popitem(last=False)
                    self.hot_bytes -= evicted
                self.used -= evicted
            self.probation[key] = size
            self.used += size
        return size


def stats(misses, reads, requests, tokens, bandwidth):
    per_token = reads / tokens if tokens else None
    result = {"expert_requests": requests, "expert_misses": misses, "modeled_read_bytes": reads,
              "modeled_read_bytes_per_forward_token": per_token}
    if bandwidth and per_token:
        result["io_only_upper_bound_tokens_per_second"] = bandwidth * 1e9 / per_token
    return result


def layer_partition_replay(capacity, model, sizes, routes, tokens, bandwidth):
    """Share slots round-robin by layer, then keep local LRU caches across tokens."""
    layers = model["layers"]
    slots = {layer: 0 for layer in layers}
    remaining = capacity
    while True:
        allocated = False
        for layer in layers:
            if slots[layer] < layers[layer]["expert_count"] and sizes[layer] <= remaining:
                slots[layer] += 1
                remaining -= sizes[layer]
                allocated = True
        if not allocated:
            break
    caches = {layer: ByteLRU(n * sizes[layer], sizes) for layer, n in slots.items()}
    result = {}
    for phase in ("prompt", "decode"):
        steps, count = routes[phase], tokens[phase]
        stride = len(steps) // count if count else 1
        misses = reads = 0
        for i in range(0, len(steps), stride):
            for layer, selected in groupby(steps[i:i + stride], key=lambda entry: entry[0]):
                cache = caches[layer]
                # The router reveals the whole selection before the expert matmuls.
                # Touch resident hits first to avoid evicting one in the same selection.
                for key in sorted(selected, key=lambda entry: entry not in cache.entries):
                    fault = cache.access(key)
                    misses += int(fault > 0)
                    reads += fault
        result[phase + "_layer_partition_lru"] = stats(misses, reads, len(steps), count, bandwidth)
    return result


def interval_lower_bounds(routes, decode_tokens, sizes):
    """Describe disjoint token windows for an optimistic bound on any cache policy.

    A window must read its distinct payload minus its initial cache capacity. It
    must also read every globally new entry at least once, whatever fits in RAM.
    No expert prefetch before the prompt is assumed. This is a bound, not Belady.
    """
    prompt_keys = set(routes["prompt"])
    stride = len(routes["decode"]) // decode_tokens
    by_window = []
    window = 1
    while True:
        seen = prompt_keys.copy()
        intervals = []
        for start in range(0, len(routes["decode"]), window * stride):
            keys = set(routes["decode"][start:start + window * stride])
            total = sum(sizes[k[0]] for k in keys)
            unseen = sum(sizes[k[0]] for k in keys.difference(seen))
            intervals.append((total, unseen))
            seen.update(keys)
        by_window.append(intervals)
        if window >= decode_tokens:
            return by_window
        window *= 2


def replay_budget(ram, reserve, runtime, bandwidth, model, routes, tokens, bounds=None):
    sizes = {layer: data["bytes_per_expert"] for layer, data in model["layers"].items()}
    capacity = int(ram * GIB) - int(reserve * GIB) - int(runtime * GIB) - model["resident_non_routed_tensor_bytes"]
    result = {"ram_gib": ram, "expert_cache_budget_bytes": capacity}
    if capacity < 0:
        return {**result, "status": "resident_weights_plus_reserves_exceed_ram"}
    result["status"] = "modeled"
    if bounds is None:
        bounds = interval_lower_bounds(routes, tokens["decode"], sizes)
    lower = max(sum(max(payload - capacity, unseen) for payload, unseen in intervals)
                for intervals in bounds)
    result["decode_any_policy_read_lower_bound_bytes"] = lower
    result["decode_any_policy_read_lower_bound_bytes_per_forward_token"] = lower / tokens["decode"]
    lru = ByteLRU(capacity, sizes)
    segmented = SegmentedLRU(capacity, sizes)
    prompt_misses = prompt_bytes = segmented_prompt_misses = segmented_prompt_bytes = 0
    frequencies = Counter()
    for key in routes["prompt"]:
        frequencies[key] += 1
        fault = lru.access(key)
        prompt_misses += int(fault > 0)
        prompt_bytes += fault
        fault = segmented.access(key)
        segmented_prompt_misses += int(fault > 0)
        segmented_prompt_bytes += fault
    result["prompt_lru"] = stats(prompt_misses, prompt_bytes, len(routes["prompt"]), tokens["prompt"], bandwidth)
    result["prompt_segmented_lru"] = stats(segmented_prompt_misses, segmented_prompt_bytes,
                                         len(routes["prompt"]), tokens["prompt"], bandwidth)
    # Each miss costs exactly the same bytes as the cache space its entry requires.
    # Frequency is therefore the estimated saved bytes per unit capacity. A size-aware
    # greedy packing is deterministic but need not be globally optimal for unequal sizes.
    static_keys = set()
    remaining = capacity
    # Give unseen experts zero score. Fill spare space deterministically so the
    # policy can retain all experts when the entire model fits in the budget.
    all_keys = ((layer, e) for layer, v in model["layers"].items() for e in range(v["expert_count"]))
    for key in sorted(all_keys, key=lambda k: (-frequencies[k], k)):
        if sizes[key[0]] <= remaining:
            static_keys.add(key)
            remaining -= sizes[key[0]]
    # Carry over only selected prompt entries actually still in RAM. First demand for
    # a selected nonresident is charged in full. Other decode misses are streamed.
    static_resident = static_keys.intersection(lru.entries)
    static_misses = static_bytes = misses = reads = seg_misses = seg_bytes = 0
    for key in routes["decode"]:
        fault = lru.access(key)
        misses += int(fault > 0)
        reads += fault
        fault = segmented.access(key)
        seg_misses += int(fault > 0)
        seg_bytes += fault
        if key not in static_resident and frequencies:
            static_misses += 1
            static_bytes += sizes[key[0]]
            if key in static_keys:
                static_resident.add(key)
    n = len(routes["decode"])
    result["decode_lru"] = stats(misses, reads, n, tokens["decode"], bandwidth)
    result["decode_segmented_lru"] = stats(seg_misses, seg_bytes, n, tokens["decode"], bandwidth)
    if frequencies:
        result["decode_prompt_trained_static"] = stats(static_misses, static_bytes, n, tokens["decode"], bandwidth)
    result.update(layer_partition_replay(capacity, model, sizes, routes, tokens, bandwidth))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="omit to inspect the model header only")
    parser.add_argument("--ram-gib", type=float, nargs="+", default=[4, 8, 16])
    parser.add_argument("--reserve-gib", type=float, default=1.5, help="RAM reserved for the OS and other apps")
    parser.add_argument("--runtime-gib", type=float, default=0.5, help="RAM for KV cache and inference working buffers")
    parser.add_argument("--bandwidth-gbps", type=float, help="assumed sustained decimal GB/s, not Gbit/s")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    values = [*args.ram_gib, args.reserve_gib, args.runtime_gib]
    if any(not math.isfinite(v) or v < 0 for v in values) or min(args.ram_gib) <= 0:
        parser.error("RAM tiers must be positive, reserves nonnegative and finite")
    if args.bandwidth_gbps is not None and (not math.isfinite(args.bandwidth_gbps) or args.bandwidth_gbps <= 0):
        parser.error("bandwidth must be finite and positive")
    try:
        model = inspect_model(args.model)
        report = {"model": model}
        if args.trace:
            routes, tokens, digest = read_trace(args.trace, model)
            sizes = {layer: data["bytes_per_expert"] for layer, data in model["layers"].items()}
            bounds = interval_lower_bounds(routes, tokens["decode"], sizes)
            report.update({
                "trace_file": args.trace.name, "trace_sha256": digest,
                "prompt_tokens": tokens["prompt"], "decode_forward_tokens": tokens["decode"],
                "reserve_gib": args.reserve_gib, "runtime_gib": args.runtime_gib,
                "assumed_ssd_decimal_GB_per_second": args.bandwidth_gbps,
                "policies": {
                    "lru": "One global byte-budgeted least-recently-used cache for complete routed layer-experts.",
                    "segmented_lru": "New entries start on probation. Hits become protected, up to 80% of cache bytes. Evict probationary entries first.",
                    "prompt_trained_static": "Train on prompt frequencies. Freeze the selected entries for decode, break ties by layer and ID, retain prompt-resident selections, and charge new entries on first demand. Omitted for traces without a prompt.",
                    "layer_partition_lru": "Allocate expert slots round-robin by layer within the byte budget, keep a separate LRU in each layer, and touch hits before misses within the current known selection.",
                },
                "interpretation": "Modeled weight payload I/O for token-serial replay. Each miss reads all routed projections of one expert. All other tensors stay resident. Decode carries prompt state forward. Real disk I/O and tokens/s depend on batching, page size, prefetch, compute, bandwidth and overlap. No SSD or inference timing is measured here.",
                "lower_bound_method": "Optimistic bound for demand caching from an empty prompt cache. In each disjoint window, misses must cover newly seen experts and distinct expert bytes beyond cache capacity. Take the strongest bound across power-of-two window sizes. A zero bound proves nothing about achievable throughput.",
                "budgets": [replay_budget(ram, args.reserve_gib, args.runtime_gib, args.bandwidth_gbps,
                                          model, routes, tokens, bounds) for ram in args.ram_gib],
            })
        rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            if args.output.resolve() in {p.resolve() for p in (args.model, args.trace) if p}:
                raise ValueError("output would overwrite an input")
            args.output.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(2, f"replay: {exc}\n")


if __name__ == "__main__":
    main()
