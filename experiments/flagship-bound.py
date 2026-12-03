#!/usr/bin/env python3
"""Count mandatory projection bytes in one conventional Ergo decode step, from GGUF headers."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen

CHECKPOINTS = {
    "dwarfstar": ("antirez/ergo-gguf", "6d4d3445d2d0a91250a5c898e1a4fbe05584ef16",
                  ["Ergo-IQ2_XXS-Q2_K.gguf"]),
    "onecard": ("HumanjavaEnterprises/Ergo-upstream-GGUF", "084a733da485e6a8e6e26f46ee491f701da83754",
                [f"Ergo-IQ2_XXS-onecard-{i:05d}-of-00007.gguf" for i in range(1, 8)]),
    "firworks": ("Firworks/Ergo-IQ2_S-GGUF", "f67cb6c23558e0d09ad7eb2d9c6c5d76e07f0d1f",
                 [f"Ergo-IQ2_S-{i:05d}-of-00009.gguf" for i in range(1, 10)]),
}
GIB = 2**30
# GGML block encodings (elements per block, serialized bytes per block).
BLOCK = {0: ("F32", 1, 4), 30: ("BF16", 1, 2), 10: ("Q2_K", 256, 84),
         16: ("IQ2_XXS", 256, 66), 22: ("IQ2_S", 256, 82),
         12: ("Q4_K", 256, 144), 14: ("Q6_K", 256, 210),
         8: ("Q8_0", 32, 34), 29: ("IQ1_M", 256, 56)}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
           10: "Q", 11: "q", 12: "d"}


class HeaderReader:
    """Only fetch ranges structurally guaranteed to end within the header."""
    def __init__(self, url):
        self.url = url
        self.data = bytearray()
        self.pos = 0
        self.known_header_end = 24
        self.size = None
        self.requests = 0

    def guarantee(self, minimum_end):
        self.known_header_end = max(self.known_header_end, minimum_end)

    def take(self, count):
        end = self.pos + count
        self.guarantee(end)
        if end > len(self.data):
            start = len(self.data)
            stop = min(self.known_header_end, max(end, start + 2**20))
            if stop > 64 * 2**20:
                raise ValueError("unexpected header over 64 MiB")
            request = Request(f"{self.url}?header={start}-{stop - 1}", headers={
                "Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"})
            with urlopen(request, timeout=40) as response:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status != 206 or not match:
                    raise ValueError("server did not honor range request")
                low, high, size = map(int, match.groups())
                if (low, high) != (start, stop - 1) or self.size not in (None, size):
                    raise ValueError("incorrect Content-Range")
                payload = response.read(stop - start + 1)
                if len(payload) != stop - start:
                    raise ValueError("incorrect range payload size")
                self.size = size
                self.requests += 1
                self.data.extend(payload)
        result = self.data[self.pos:end]
        self.pos = end
        return result

    def number(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self):
        return self.take(self.number("Q"))

    def value(self, kind, tensor_min):
        if kind == 8:
            return self.string().decode()
        if kind != 9:
            return self.number(SCALARS[kind])
        elem = self.number("I")
        count = self.number("Q")
        if elem == 8:
            for remaining in range(count, 0, -1):
                # Each remaining string has an 8-byte length prefix.
                self.guarantee(self.pos + 8 * remaining + tensor_min)
                self.string()
        else:
            self.take(count * struct.calcsize("<" + SCALARS[elem]))
        return None


def read_gguf(reader):
    if reader.take(4) != b"GGUF" or reader.number("I") != 3:
        raise ValueError("expected little-endian GGUF version 3")
    tensors, keys = reader.number("Q"), reader.number("Q")
    reader.guarantee(reader.pos + 24 * tensors + 12 * keys)
    metadata = {}
    for _ in range(keys):
        key = reader.string().decode()
        metadata[key] = reader.value(reader.number("I"), 24 * tensors)
    info = []
    for remaining in range(tensors, 0, -1):
        # Every descriptor has a name length, rank, type and offset (24 bytes).
        reader.guarantee(reader.pos + 24 * remaining)
        name = reader.string().decode()
        dims = [reader.number("Q") for _ in range(reader.number("I"))]
        kind, offset = reader.number("I"), reader.number("Q")
        encoding, block, octets = BLOCK[kind]
        if not dims or dims[0] % block:
            raise ValueError(f"partial block in {name}")
        info.append((offset, name, dims, encoding, math.prod(dims) // block * octets))
    align = metadata.get("general.alignment", 32)
    start = ((reader.pos + align - 1) // align) * align
    reader.data_start = start
    ordered = sorted(info)
    for i, (offset, name, _, _, size) in enumerate(ordered):
        limit = ordered[i + 1][0] if i + 1 < tensors else reader.size - start
        if offset % align or (i == 0 and offset != 0) or not 0 <= limit - offset - size < align:
            raise ValueError(f"tensor length disagrees with alignment or end offset for {name}")
    if len(reader.data) > reader.pos:
        raise ValueError("read beyond header")
    return metadata, info


def analyze(meta, info):
    experts = meta["ergo.expert_count"]
    selected = meta["ergo.expert_used_count"]
    layers = meta["ergo.block_count"]
    dense = meta.get("ergo.leading_dense_block_count", 1)
    regime = range(dense, layers)
    routed = defaultdict(dict)
    shared = defaultdict(dict)
    shapes = Counter()
    for _, name, dims, kind, size in info:
        match = re.fullmatch(r"blk\.(\d+)\.ffn_(up|down)_(exps|shexp)\.weight", name)
        if not match:
            continue
        layer, part, family = int(match[1]), match[2], match[3]
        if family == "exps":
            if len(dims) != 3 or dims[2] != experts or size % experts:
                raise ValueError(f"unexpected expert axis in {name}")
            routed[layer][part] = size // experts
        else:
            if len(dims) != 2:
                raise ValueError(f"unexpected shared expert matrix in {name}")
            shared[layer][part] = size
        shapes[(family, part, kind, tuple(dims), size)] += 1
    for groups in (shared, routed):
        if set(groups) != set(regime) or any(set(parts) != {"up", "down"} for parts in groups.values()):
            raise ValueError("missing projections, extra layer or unexpected routing scope")
    active = selected * sum(sum(x.values()) for x in routed.values())
    shared_bytes = sum(sum(x.values()) for x in shared.values())
    dense_patterns = {"attention": r"blk\.(\d+)\.attn_(qkv|output)\.weight",
                      "first_block_ffn": r"blk\.(\d+)\.ffn_(up|down)\.weight"}
    dense_inputs = {}
    dense_types = {}
    for group, pattern in dense_patterns.items():
        seen = [(re.fullmatch(pattern, name), kind, size) for _, name, _, kind, size in info]
        matched = [(int(match[1]), kind, size) for match, kind, size in seen if match]
        blocks = range(layers) if group == "attention" else range(dense)
        if Counter(i for i, _, _ in matched) != Counter({i: 2 for i in blocks}):
            raise ValueError(f"missing standard {group} projections")
        dense_inputs[group] = sum(size for _, _, size in matched)
        dense_types[group] = dict(Counter(kind for _, kind, _ in matched))
    curves = []
    for label, compulsory in [("routed_only", active), ("routed_plus_shared", active + shared_bytes),
                              ("routed_shared_attention_dense_ffn", active + shared_bytes + sum(dense_inputs.values()))]:
        for gib in (8, 16):
            missing = max(0, compulsory - gib * GIB)
            curves.append({"projection_set":label, "initial_fast_cache_GiB":gib,
                           "minimum_bytes_from_outside_cache_per_step":missing,
                           "minimum_GiB_per_step": missing / GIB,
                           "minimum_decimal_GB_s_for_3_tokens_s":3 * missing / 1e9})
    return {"blocks":layers, "leading_dense_blocks":dense, "routed_blocks":len(routed),
            "experts_per_routed_block":experts, "selected_per_block":selected,
            "shapes":[{"family":f, "projection":p, "encoding":q, "ggml_dimensions":d,
                       "tensor_bytes":s, "occurrences":n} for (f,p,q,d,s),n in sorted(shapes.items())],
            "selected_routed_projection_bytes_per_step":active, "shared_projection_bytes_per_step":shared_bytes,
            "selected_routed_plus_shared_projection_bytes_per_step":active + shared_bytes,
            "other_always_used_projection_bytes":dense_inputs, "other_projection_encodings":dense_types,
            "lower_bounds":curves}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tensor", action="append", help="Include absolute range for a named tensor. Repeat as needed.")
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, default="dwarfstar")
    args = parser.parse_args()
    repo, revision, names = CHECKPOINTS[args.checkpoint]
    readers = [HeaderReader(f"https://huggingface.co/{repo}/resolve/{revision}/{name}") for name in names]
    with ThreadPoolExecutor(max_workers=3) as executor:
        scans = list(executor.map(read_gguf, readers))
    meta = scans[0][0]
    info = [tensor for _, shard in scans for tensor in shard]
    for index, (entries, _) in enumerate(scans):
        if entries.get("split.no", 0) != index or entries.get("split.count", 1) != len(scans):
            raise ValueError("unexpected GGUF split numbering")
    if len({record[1] for record in info}) != len(info) or len(info) != meta.get("split.tensors.count", len(info)):
        raise ValueError("duplicate or missing tensors in GGUF set")
    targets = args.tensor or ["blk.1.ffn_up_shexp.weight", "blk.32.ffn_down_shexp.weight"]
    descriptors = {}
    for filename, reader, (_, shard) in zip(names, readers, scans):
        for offset, name, dims, encoding, size in shard:
            if name in targets:
                begin = reader.data_start + offset
                descriptors[name] = {"file":filename, "url":reader.url, "byte_offset":begin,
                                     "byte_length":size, "inclusive_end":begin + size - 1,
                                     "encoding":encoding, "ggml_dimensions":dims}
    if set(descriptors) != set(targets):
        raise ValueError(f"no descriptor for {set(targets) - set(descriptors)}")
    result = {"selected_tensor_ranges":descriptors, "repository":repo, "revision":revision,
              "gguf_file_bytes":sum(r.size for r in readers),
              "gguf_header_bytes_read":sum(len(r.data) for r in readers),
              "verified_http_206_responses":sum(r.requests for r in readers),
              "shards":[{"file":name, "header_bytes":len(reader.data), "file_bytes":reader.size,
                         "header_sha256":hashlib.sha256(reader.data).hexdigest()}
                        for name, reader in zip(names, readers)],
              "gguf_tensor_count":len(info), **analyze(meta, info)}
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
