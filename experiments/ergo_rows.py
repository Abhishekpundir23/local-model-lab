"""Measure GGML quantization error on small row samples of authentic Ergo weights.

Requires NumPy and libggml-base from llama.cpp b12939. No model inference.
"""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


# This is the public ggml_type_traits ABI in the pinned b12939 release.
class Traits(C.Structure):
    _fields_ = [("name", C.c_char_p), ("block", C.c_int64), ("interleave", C.c_int64),
                ("size", C.c_size_t), ("quantized", C.c_bool),
                ("to_float", C.CFUNCTYPE(None, C.c_void_p, C.c_void_p, C.c_int64)),
                ("from_float_ref", C.c_void_p)]


def load_library(path):
    lib = C.CDLL(str(path.resolve()))
    lib.ggml_get_type_traits.argtypes = [C.c_int]
    lib.ggml_get_type_traits.restype = C.POINTER(Traits)
    lib.ggml_row_size.argtypes = [C.c_int, C.c_int64]
    lib.ggml_row_size.restype = C.c_size_t
    lib.ggml_quantize_chunk.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_int64,
                                        C.c_int64, C.c_int64, C.c_void_p]
    lib.ggml_quantize_chunk.restype = C.c_size_t
    return lib


def read_range(url, start, length, file_size):
    end = start + length - 1
    req = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urlopen(req, timeout=60) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{file_size}":
            raise ValueError("The host did not confirm the exact requested byte range")
        data = response.read(length + 1)
        if len(data) != length:
            raise ValueError("Unexpected response length")
    return data


def round_trip(lib, weights, qtype, name):
    traits = lib.ggml_get_type_traits(qtype).contents
    if traits.name.decode() != name or not traits.quantized or not traits.to_float:
        raise ValueError("Expected GGML b12939 type table")
    rows, cols = weights.shape
    quant = np.empty((rows, lib.ggml_row_size(qtype, cols)), dtype=np.uint8)
    size = lib.ggml_quantize_chunk(qtype, weights.ctypes.data, quant.ctypes.data, 0, rows, cols, None)
    if size != quant.nbytes:
        raise ValueError("Unexpected quantized size")
    restored = np.empty_like(weights)
    for packed, row in zip(quant, restored):
        traits.to_float(packed.ctypes.data, row.ctypes.data, cols)
    return restored, size


def test_matrix(spec, lib, rng, url, file_size):
    cols = spec["columns"]
    samples = []
    blocks = []
    for row in spec["first_rows"]:
        start = spec["offset_bytes"] + 2 * cols * row
        n = 2 * cols * spec["rows_per_window"]
        if start < spec["offset_bytes"] or start + n > spec["offset_bytes"] + spec["tensor_bytes"]:
            raise ValueError("Sample exceeds tensor boundaries")
        data = read_range(url, start, n, file_size)
        samples.append({"start": start, "bytes": n, "sha256": hashlib.sha256(data).hexdigest()})
        blocks.append((np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32))
    weights = np.concatenate(blocks).reshape(-1, cols)
    # Shared draws across quant formats. Synthetic inputs do not model real hidden states.
    vectors = rng.standard_normal((cols, 32), dtype=np.float32)
    original = weights @ vectors
    formats = {}
    for qtype, name in [(8, "q8_0"), (12, "q4_K"), (11, "q3_K")]:
        quantized, size = round_trip(lib, weights, qtype, name)
        probe = quantized @ vectors
        relative = np.linalg.norm(original - probe, axis=0) / np.linalg.norm(original, axis=0)
        formats[name] = {"encoded_bytes": size,
                         "encoded_fraction_of_bf16": size / (weights.size * 2),
                         "weight_relative_l2": float(np.linalg.norm(quantized - weights) / np.linalg.norm(weights)),
                         "synthetic_matvec_relative_l2_median": float(np.median(relative)),
                         "synthetic_matvec_relative_l2_max": float(np.max(relative))}
    return {"tensor": spec["tensor"], "sampled_shape": list(weights.shape),
            "sourced_windows": samples, "formats": formats}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ggml", type=Path, required=True, help="pinned GGML base shared library")
    p.add_argument("--samples", type=Path, default=Path(__file__).with_name("ergo-samples.json"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    config = json.loads(args.samples.read_text())
    rng = np.random.default_rng(20261203)
    lib = load_library(args.ggml)
    out = {"source": config["url"], "ggml_version": "llama.cpp b12939", "numpy": np.__version__,
           "seed": 20261203, "synthetic_gaussian_vectors_per_tensor": 32,
           "interpretation": "Matrix reconstruction and partial output-coordinate error only. "
                             "Two matrices, four fixed row windows each. No actual hidden states or language quality measured.",
           "matrices": [test_matrix(s, lib, rng, config["url"], config["file_bytes"]) for s in config["samples"]]}
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
