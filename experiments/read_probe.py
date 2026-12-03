#!/usr/bin/env python3
"""Time serial Linux O_DIRECT reads for plain-LRU misses in a real MoE route trace.

The cache contains only expert IDs and sizes. The prompt and any preceding decode
steps warm this simulated cache without I/O. Each measured miss reads the actual
GGUF slices into one aligned scratch buffer and discards them. No model inference
or data reuse from cached expert weights occurs. O_DIRECT requests bypass the
Linux page cache on filesystems that honor it. Device and host caches can remain.
"""
import argparse
import ctypes
import json
import math
import mmap
import os
from pathlib import Path
import platform
import sys
import time

from replay import ByteLRU, GIB, expert_slices, inspect_model, read_trace


def padded_span(offset, length, alignment):
    start = offset // alignment * alignment
    end = (offset + length + alignment - 1) // alignment * alignment
    return start, end


def sample_token(fd, scratch, file_size, alignment, spans, deadline, result):
    """Record aligned preadv request sizes and all actual successful return counts."""
    start_ns = time.perf_counter_ns()
    result.update({"direct_bytes_requested": 0, "direct_bytes_returned": 0, "read_syscalls": 0,
                   "logical_slices_completed": 0, "direct_syscall_total_ns": 0})
    try:
        for offset, length in spans:
            pos, end = padded_span(offset, length, alignment)
            while pos < end:
                if time.monotonic() >= deadline:
                    raise TimeoutError("time budget exhausted before next direct read")
                size = min(len(scratch), end - pos)
                result["direct_bytes_requested"] += size
                result["read_syscalls"] += 1
                before = time.perf_counter_ns()
                try:
                    with scratch[:size] as part:
                        nread = os.preadv(fd, [part], pos)
                except OSError:
                    result["failed_read_offset"] = pos
                    result["failed_read_bytes_requested"] = size
                    raise
                finally:
                    result["direct_syscall_total_ns"] += time.perf_counter_ns() - before
                result["direct_bytes_returned"] += nread
                # Linux may return short only for the padding that crosses EOF.
                if nread != min(size, file_size - pos):
                    raise OSError(f"unexpected short read at {pos}: got {nread}, requested {size}")
                pos += size
            result["logical_slices_completed"] += 1
    finally:
        result["read_loop_elapsed_ns"] = time.perf_counter_ns() - start_ns


def run(args, report):
    if sys.platform != "linux" or not hasattr(os, "O_DIRECT"):
        raise OSError("this probe requires Linux with O_DIRECT")
    model = inspect_model(args.model)
    routes, counts, sha = read_trace(args.trace, model)
    n_decode = counts["decode"]
    if args.start + args.tokens > n_decode:
        raise ValueError(f"requested steps {args.start} to {args.start + args.tokens - 1}, "
                         f"but the trace has {n_decode} decode steps (zero-based)")
    sizes = {layer: info["bytes_per_expert"] for layer, info in model["layers"].items()}
    capacity = (int(args.ram_gib * GIB) - int(args.reserve_gib * GIB)
                - int(args.runtime_gib * GIB) - model["resident_non_routed_tensor_bytes"])
    report.update({"model_file": args.model.name, "model_bytes": model["file_bytes"],
                   "architecture": model["architecture"], "trace_file": args.trace.name,
                   "trace_sha256": sha, "prompt_token_count": counts["prompt"],
                   "decode_token_count": n_decode, "cache_policy": "byte LRU, one whole expert per layer",
                   "ram_gib": args.ram_gib, "reserve_gib": args.reserve_gib,
                   "runtime_gib": args.runtime_gib, "expert_cache_budget_bytes": capacity,
                   "unmeasured_decode_steps_warming_cache": args.start, "requested_decode_steps": args.tokens,
                   "time_budget_seconds": args.time_budget})
    if capacity < 0:
        raise ValueError("resident tensor bytes plus reserves exceed the RAM tier")
    cache = ByteLRU(capacity, sizes)
    for key in routes["prompt"]:
        cache.access(key)
    per_step, rest = divmod(len(routes["decode"]), n_decode)
    if rest:
        raise ValueError("inconsistent number of routed expert requests per decode step")
    decode = routes["decode"]
    for idx in range(args.start * per_step):
        cache.access(decode[idx])
    size = args.model.stat().st_size
    fs = os.statvfs(args.model)
    # Conservative across common filesystems. Allow an explicit override for
    # devices with a different alignment; an EINVAL produces a failed report.
    alignment = args.alignment or max(4096, fs.f_frsize)
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("direct-read alignment must be a positive power of two")
    chunk = max(4 << 20, alignment)
    report.update({"direct_alignment_bytes": alignment, "scratch_bytes": chunk,
                   "filesystem_block_bytes": fs.f_frsize, "open_mode": "O_RDONLY | O_DIRECT",
                   "ordering": "one blocking preadv at a time, trace expert order, projection file-offset order"})
    fd = os.open(args.model, os.O_RDONLY | os.O_DIRECT)
    try:
        with mmap.mmap(-1, chunk + alignment) as region:
            address = ctypes.addressof(ctypes.c_char.from_buffer(region))
            delta = -address % alignment
            with memoryview(region)[delta:delta + chunk] as scratch:
                deadline = time.monotonic() + args.time_budget
                for step in range(args.start, args.start + args.tokens):
                    spans = []
                    misses = 0
                    for layer, expert in decode[step * per_step:(step + 1) * per_step]:
                        if cache.access((layer, expert)):
                            misses += 1
                            spans.extend(expert_slices(model, layer, expert))
                    result = {"decode_step_zero_based": step, "expert_requests": per_step, "expert_misses": misses,
                              "logical_payload_bytes": sum(length for _, length in spans),
                              "logical_slices": len(spans), "status": "incomplete"}
                    report["steps"].append(result)
                    sample_token(fd, scratch, size, alignment, spans, deadline, result)
                    result["status"] = "complete"
    finally:
        os.close(fd)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--ram-gib", type=float, default=8)
    ap.add_argument("--reserve-gib", type=float, default=1.5)
    ap.add_argument("--runtime-gib", type=float, default=0.5)
    ap.add_argument("--start", type=int, default=0, help="first zero-based decode step to measure")
    ap.add_argument("--tokens", type=int, default=6, help="number of consecutive decode steps")
    ap.add_argument("--alignment", type=int, help="power-of-two direct-I/O alignment in bytes")
    ap.add_argument("--time-budget", type=float, default=60,
                    help="soft seconds for measurement loop, checked before each blocking read")
    ap.add_argument("--output", type=Path, help="write JSON, including partial results if a read failed")
    args = ap.parse_args(argv)
    if args.output and args.output.resolve() in (args.model.resolve(), args.trace.resolve()):
        ap.error("output must differ from inputs")
    if args.start < 0 or args.tokens < 1:
        ap.error("start must be nonnegative and tokens positive")
    if (not all(math.isfinite(v) for v in (args.ram_gib, args.reserve_gib, args.runtime_gib, args.time_budget))
            or args.ram_gib <= 0 or min(args.reserve_gib, args.runtime_gib) < 0 or args.time_budget <= 0):
        ap.error("RAM and time budget must be finite and positive, reserves finite and nonnegative")
    if args.alignment is not None and (args.alignment <= 0 or args.alignment & (args.alignment - 1)
                                       or args.alignment > (4 << 20)):
        ap.error("alignment must be a power of two from 1 to 4194304 bytes")
    report = {"status": "complete", "platform": platform.platform(), "steps": [],
              "interpretation": "Serial direct read timings for simulated cache misses only. "
              "No weights are evaluated. A direct read's returned bytes include alignment padding and may "
              "be served from storage-layer caches. They do not measure device media traffic or model speed."}
    try:
        run(args, report)
    except (OSError, ValueError, OverflowError) as exc:
        report.update({"status": "partial" if report["steps"] else "failed",
                       "error": str(exc), "errno": getattr(exc, "errno", None)})
    report["totals"] = {k: sum(step.get(k, 0) for step in report["steps"]) for k in
                        ("read_syscalls", "direct_bytes_requested", "direct_bytes_returned",
                         "read_loop_elapsed_ns", "direct_syscall_total_ns")}
    report["completed_steps"] = sum(s["status"] == "complete" for s in report["steps"])
    blob = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(blob, encoding="utf-8")
    else:
        sys.stdout.write(blob)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
