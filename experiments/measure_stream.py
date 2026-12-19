#!/usr/bin/env python3
"""Run one CPU inference process and retain its output token IDs and timings (Linux)."""
import argparse
from csv import DictReader
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
import tempfile
import time


def snapshot_identity(path, expected=None):
    """Validate a private, locally made llama.cpp sequence and hash it in one pass."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
        raise ValueError("expected a private regular KV file")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        header = f.read(12)
        magic, version, count = struct.unpack("<III", header)
        if (magic, version) != (0x67677371, 2) or not 0 < count <= 512:
            raise ValueError("unexpected sequence format or token count")
        raw = f.read(4 * count)
        ids = list(struct.unpack(f"<{count}i", raw))
        digest.update(header + raw)
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if expected is not None and digest.hexdigest() != expected:
        raise ValueError("KV file differs from original save")
    return ids, digest.hexdigest(), info.st_size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("mode", choices=("resident", "stream"))
    p.add_argument("message")
    p.add_argument("--out", type=Path, help="save JSON to this file (default: stdout)")
    p.add_argument("--raw-dir", type=Path,
                   help="save the original engine stdout, stderr and metrics CSV in this directory")
    p.add_argument("--generate", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ubatch", type=int, default=16,
                   help="maximum tokens in one prompt compute microbatch (default 16)")
    p.add_argument("--ngram-draft", type=int, metavar="N",
                   help="verify up to N prompt-lookup draft tokens after a three-token match")
    cache = p.add_mutually_exclusive_group()
    cache.add_argument("--layer2-cache", action="store_true",
                       help="retain two experts per layer in separate buffers between decode steps")
    cache.add_argument("--layer2-inplace", action="store_true",
                       help="retain two experts per layer directly in the shared work buffers")
    p.add_argument("--layer2-trace", action="store_true",
                   help="record selected and retained experts for --layer2-inplace in the raw engine log")
    policy = p.add_mutually_exclusive_group()
    for name in ("ranked", "direct", "jepa"):
        policy.add_argument("--layer2-" + name, dest="retention", action="store_const", const=name,
                            help="select the " + name + " two-slot policy for --layer2-inplace")
    kv = p.add_mutually_exclusive_group()
    kv.add_argument("--kv-save", type=Path, help="write a private prompt snapshot in a fresh path")
    kv.add_argument("--kv-load", type=Path, help="restore a trusted snapshot from this engine and model")
    p.add_argument("--kv-sha256", help="digest recorded when saving, required for --kv-load")
    p.add_argument("--cache-mib", type=int, default=2048)
    p.add_argument("--dense-weights", choices=("anon", "mmap"), default="anon",
                   help="store shared weights in anonymous buffers or leave them mapped while streaming experts")
    p.add_argument("--cache-policy", choices=("lru", "slru", "srrip", "slru8", "lru8-decode"),
                   help="request and verify a policy on a cache-policy-enabled streaming engine")
    p.add_argument("--buffered", "--buffered-experts", dest="buffered_experts", action="store_true",
                   help="use buffered reads for routed experts where direct I/O is unavailable")
    p.add_argument("--drop-file-cache", action="store_true",
                   help="request POSIX_FADV_DONTNEED on this model before timing")
    args = p.parse_args()
    if sys.platform != "linux":
        p.error("measurement requires Linux wait4 and procfs")
    if args.generate < 1 or args.threads < 1 or args.cache_mib < 0:
        p.error("positive token/threads and nonnegative cache required")
    if not 1 <= args.ubatch <= 512:
        p.error("--ubatch must be between 1 and the 512-token context size")
    if args.ngram_draft is not None and not 1 <= args.ngram_draft <= min(args.ubatch - 1, 8):
        p.error("--ngram-draft must be between 1 and 8 and smaller than --ubatch")
    if args.cache_policy and (args.mode != "stream" or args.cache_mib == 0):
        p.error("--cache-policy requires streaming mode and a nonzero cache")
    if (args.layer2_cache or args.layer2_inplace) and (
            args.mode != "stream" or args.cache_mib or args.ngram_draft is not None):
        p.error("the two-expert layer caches require stream mode, --cache-mib 0 and plain single-token decoding")
    if args.layer2_inplace and (args.threads != 1 or not args.buffered_experts):
        p.error("--layer2-inplace requires --threads 1 and --buffered")
    if (args.layer2_trace or args.retention) and not args.layer2_inplace:
        p.error("trace and retention policies require --layer2-inplace")
    if bool(args.kv_load) != bool(args.kv_sha256):
        p.error("--kv-load and --kv-sha256 must be used together")
    kv_path = args.kv_load or args.kv_save
    if args.mode != "stream" and args.dense_weights != "anon":
        p.error("--dense-weights mmap controls only non-expert weights during streaming")
    if kv_path and (args.threads != 1 or args.ngram_draft or args.layer2_cache or args.layer2_inplace
                    or args.ubatch != 512 or (args.mode == "resident" and args.kv_save)
                    or (args.mode == "stream" and (args.cache_mib or not args.buffered_experts))):
        p.error("KV trials require one thread, width 512 and either uncached buffered streaming or mmap restore")
    if args.raw_dir:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
        if any((args.raw_dir / name).exists() for name in ("engine.stdout", "engine.stderr", "engine.csv", "engine.failure")):
            p.error("--raw-dir already contains an engine log")
    if args.drop_file_cache:
        with args.model.open("rb") as fp:
            os.posix_fadvise(fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def read_limit(name):
        file = Path("/sys/fs/cgroup") / name
        return file.read_text().strip() if file.exists() else None

    with tempfile.TemporaryDirectory() as temp:
        csv = Path(temp) / "metrics.csv"
        cmd = [str(args.engine.resolve()), "-m", str(args.model.resolve()),
               "-p", args.message, "-n", str(args.generate), "-t", str(args.threads),
               "-c", "512", "--ubatch", str(args.ubatch), "--chatml", "--temp", "0",
               "--progress", "--csv", str(csv)]
        if args.mode == "stream":
            cmd += ["--moe-stream", "--cache-mb", str(args.cache_mib), "--io-threads", "4",
                    "--dense-weights", args.dense_weights]
            if args.buffered_experts:
                cmd.append("--no-odirect")
            if args.cache_policy:
                cmd += ["--cache-policy", args.cache_policy]
            if args.layer2_cache:
                cmd.append("--layer2-cache")
            elif args.layer2_inplace:
                cmd.append("--layer2-inplace")
                if args.layer2_trace:
                    cmd.append("--layer2-trace")
                if args.retention:
                    cmd.append("--layer2-" + args.retention)
        if args.ngram_draft is not None:
            cmd += ["--ngram", "--draft", str(args.ngram_draft), "--ngram-min-match", "3"]
        if kv_path:
            action = "load" if args.kv_load else "save"
            cmd += ["--kv-" + action, str(kv_path)]
        # Disallow process-environment overrides of this experiment's configuration.
        env = {k: v for k, v in os.environ.items() if not k.startswith("BMOE_")}
        start = time.perf_counter()
        verify_s = seal_s = 0
        if args.kv_load:
            # Include validation in all user-facing clocks. No free cache warming.
            stored, sha256, file_size = snapshot_identity(kv_path, args.kv_sha256)
            verify_s = time.perf_counter() - start
        with tempfile.TemporaryFile(mode="w+") as error:
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=error, text=True,
                                    encoding="utf-8", errors="replace")
            tokens = []
            answer = ""
            first = None
            first_visible = last_visible_update = first_visible_event = None
            sampled_swap = []
            raw_output = [] if args.raw_dir else None
            arrivals = []
            try:
                for line in proc.stdout:
                    if raw_output is not None:
                        raw_output.append(line)
                    if not line.startswith("BMOE_PROGRESS "):
                        continue
                    row = json.loads(line.split(" ", 1)[1])
                    received = time.perf_counter() - start
                    if args.raw_dir:
                        arrivals.append(received)
                    if first is None:
                        first = received
                    tokens.append(row["token_id"])
                    updated = row["delta_text"] if row.get("reset") else answer + row["delta_text"]
                    if updated != answer and updated.strip():
                        if first_visible is None:
                            first_visible = received
                            first_visible_event = len(tokens)
                        last_visible_update = received
                    answer = updated
                    try:
                        proc_status = (Path("/proc") / str(proc.pid) / "status").read_text()
                        swap = re.search(r"^VmSwap:\s+(\d+) kB", proc_status, re.M)
                        if swap:
                            sampled_swap.append(int(swap[1]))
                    except FileNotFoundError:
                        pass
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
            finally:
                proc.stdout.close()
                if proc.returncode is None:
                    proc.kill()
                    proc.wait()
            elapsed = time.perf_counter() - start
            error.seek(0)
            stderr = error.read()
        if args.raw_dir:
            (args.raw_dir / "engine.stdout").write_text("".join(raw_output), encoding="utf-8")
            (args.raw_dir / "engine.stderr").write_text(stderr, encoding="utf-8")
            if csv.exists():
                (args.raw_dir / "engine.csv").write_bytes(csv.read_bytes())
        if proc.returncode:
            if args.raw_dir:
                # Keep partial output and wait4 counters even when no CSV summary was written.
                failure = {"engine_argv": cmd, "returncode": proc.returncode, "wall_process_s": elapsed,
                           "major_page_faults": usage.ru_majflt, "minor_page_faults": usage.ru_minflt,
                           "kv_verify_s": verify_s,
                           "peak_process_rss_kib": usage.ru_maxrss, "filesystem_input_blocks_512b": usage.ru_inblock,
                           "max_observed_process_swap_kib_at_token_event": max(sampled_swap, default=None),
                           "output_token_ids": tokens, "visible_answer": answer, "token_arrivals_s": arrivals,
                           "wall_to_first_visible_text_s": first_visible,
                           "wall_to_last_visible_text_update_s": last_visible_update}
                (args.raw_dir / "engine.failure").write_text(json.dumps(failure), encoding="utf-8")
            raise SystemExit(f"bmoe-cli exited {proc.returncode}\n{stderr[-5000:]}")
        stream = re.search(r"expert streaming ON +n_expert=(\d+) o_direct=(\d+) io_threads=(\d+) cache=(\d+) MiB", stderr)
        if args.mode == "stream" and not stream:
            raise SystemExit("streaming path was not activated")
        policy = re.search(r"^bmoe: expert cache policy=([a-z0-9-]+)$", stderr, re.M)
        if args.cache_policy and (not policy or policy[1] != args.cache_policy):
            raise SystemExit("streaming engine did not confirm the requested cache policy")
        csv_lines = csv.read_text().splitlines()
        summary = next(line for line in csv_lines if line.startswith("# summary "))
        fields = dict(kv.split("=", 1) for kv in summary.split()[2:])
        if not tokens or len(tokens) != int(fields["tokens"]):
            raise SystemExit("incomplete token sequence")
        batch_limits = {name: int(value) for name, value in re.findall(
            r"^llama_context: (n_batch|n_ubatch)[ \t]*=[ \t]*(\d+)[ \t]*$", stderr, re.M)}
        prefill = re.search(r"^bmoe: expert prefill read_bytes=(\d+)$", stderr, re.M)
        report = {
            "engine_argv": cmd,
            "mode": args.mode, "model": args.model.name, "message": args.message,
            "n_predict": args.generate, "threads": args.threads, "context_tokens": 512,
            "ubatch": args.ubatch, "runtime_batch_limits": batch_limits,
            "prompt_tokens": int(fields["n_prompt"]), "output_token_ids": tokens,
            "visible_answer": answer, "load_s": float(fields["load_s"]),
            "prefill_s": float(fields["prefill_s"]), "engine_decode_tok_s": float(fields["tok/s"]),
            "wall_to_first_token_event_s": round(first, 4), "wall_process_s": round(elapsed, 4),
            "wall_to_first_visible_text_s": round(first_visible, 4) if first_visible is not None else None,
            "first_visible_event_number": first_visible_event,
            "wall_to_last_visible_text_update_s": round(last_visible_update, 4) if last_visible_update is not None else None,
            "peak_process_rss_kib": usage.ru_maxrss,
            "major_page_faults": usage.ru_majflt, "minor_page_faults": usage.ru_minflt,
            "filesystem_input_blocks_512b": usage.ru_inblock,
            "max_observed_process_swap_kib_at_token_event": max(sampled_swap, default=None),
            "host_swap_devices": max(0, len(Path("/proc/swaps").read_text().splitlines()) - 1),
            "expert_read_mib_decode": float(fields["read_MiB"]),
            "expert_prefill_read_bytes": int(prefill[1]) if prefill and stream else None,
            "expert_cache_hit_pct": float(fields["cache_hit_pct"]),
            "experts_dropped": int(fields["experts_dropped"]),
            "expert_opened_direct_io": bool(int(stream[2])) if stream else None,
            "expert_cache_mib": int(stream[4]) if stream else None,
            "expert_cache_policy": policy[1] if policy and stream else None,
            "expert_cache_final_resident_mib": float(fields["cache_resident_MiB"]),
            "expert_evictions_whole_process": int(fields["evictions"]),
            "expert_rereads_whole_process": int(fields["rereads"]),
            "requested_drop_model_file_cache": args.drop_file_cache,
            "cgroup_root_memory_max": read_limit("memory.max"), "cgroup_root_cpu_max": read_limit("cpu.max"),
            "engine_config": [line.removeprefix("# ") for line in csv_lines[:6] if line.startswith("# ")],
        }
        if report["experts_dropped"] != 0:
            raise SystemExit("unexpected approximate routing")
        inputs = re.findall(r"^bmoe: kv_input full_tokens=(\d+) reused_tokens=(\d+) ids=([0-9,]+)$", stderr, re.M)
        if inputs or kv_path:
            (full, reused, ids), = inputs
            ids = list(map(int, ids.split(",")))
            evaluated = report["prompt_tokens"]  # Native CSV reports just the evaluated suffix.
            if len(ids) != int(full) or int(reused) + evaluated != len(ids) or evaluated < 1:
                raise SystemExit("inconsistent prompt trace")
            report.update(prompt_tokens=len(ids), evaluated_tokens=evaluated, input_ids=ids,
                          reused_tokens=int(reused))
        if kv_path:
            if args.kv_save:
                seal_start = time.perf_counter()
                stored, sha256, file_size = snapshot_identity(kv_path)
                seal_s = time.perf_counter() - seal_start
                if stored != ids:
                    raise SystemExit("saved input IDs differ from prompt")
            line = (f"bmoe: kv_file action={action} stored_tokens={len(stored)} reused_tokens={reused} "
                    f"evaluated_tokens={evaluated} file_bytes={file_size}")
            if [s for s in stderr.splitlines() if s.startswith("bmoe: kv_file")] != [line]:
                raise SystemExit("missing or inconsistent KV file counters")
            report["kv_file"] = dict(action=action, stored_tokens=len(stored), reused_tokens=int(reused),
                                     evaluated_tokens=evaluated, file_bytes=file_size, sha256=sha256,
                                     path=str(kv_path), verify_s=verify_s, seal_s=seal_s)
        layer2 = re.findall(r"^bmoe: layer2 slots=(\d+) payload_bytes=(\d+) lookups=(\d+) "
                            r"hits=(\d+) restored_bytes=(\d+) saved_bytes=(\d+)$", stderr, re.M)
        if len(layer2) != int(args.layer2_cache):
            raise SystemExit("unexpected or missing layer cache counters")
        if args.layer2_cache:
            counters = ("slots", "payload_bytes", "lookups", "hits", "restored_bytes", "saved_bytes")
            report["layer2_cache"] = dict(zip(counters, map(int, layer2[0])))
            if report["layer2_cache"]["slots"] != 2 or not prefill:
                raise SystemExit("incorrect layer cache size or missing prefill measurements")
        inplace = re.findall(r"^bmoe: inplace slots=(\d+) pool_slots=(\d+) pool_bytes=(\d+) lookups=(\d+) "
                             r"hits=(\d+) reused_bytes=(\d+) mapped_slices=(\d+) copied_bytes=(\d+)$", stderr, re.M)
        if len(inplace) != int(args.layer2_inplace):
            raise SystemExit("unexpected or missing in-place cache counters")
        if args.layer2_inplace:
            counters = ("slots", "pool_slots", "pool_bytes", "lookups", "hits", "reused_bytes",
                        "mapped_slices", "copied_bytes")
            values = dict(zip(counters, map(int, inplace[0])))
            if values["slots"] != 2 or values["pool_slots"] != 56 or not prefill:
                raise SystemExit("incorrect in-place cache size or missing prefill measurements")
            report["inplace_cache"] = values
        traces = re.findall(r"^bmoe: retention_trace .*$", stderr, re.M)
        route_rows = re.findall(r"^bmoe: retention step=(\d+) layer=(\d+) ", stderr, re.M)
        if args.layer2_trace:
            policy = "current_only" if args.retention == "ranked" else args.retention or "first_two"
            count = 26 * len(tokens)
            if (traces != [f"bmoe: retention_trace policy={policy} rows={count}"]
                    or len(route_rows) != count
                    or any((int(step), int(layer)) != (i // 26 + 1, i % 26 + 1)
                           for i, (step, layer) in enumerate(route_rows))):
                raise SystemExit("incorrect retention policy, row count or step/layer sequence")
            report["retention_trace"] = {"policy": policy, "rows": count}
        elif traces or route_rows:
            raise SystemExit("unexpected retention trace")
        if args.raw_dir:
            report["token_arrivals_s"] = arrivals
        if args.ngram_draft is not None or args.raw_dir:
            config = dict(w.split("=", 1) for line in report["engine_config"] for w in line.split() if "=" in w)
            if args.ngram_draft is not None and (config.get("spec") != "ngram"
                    or config.get("spec_draft_max") != str(args.ngram_draft) or config.get("ngram_min_match") != "3"):
                raise SystemExit("engine did not confirm the requested n-gram verification settings")
            if ({"spec", "spec_draft_max", "ngram_min_match"} <= config.keys()
                    and {"mtp_drafted", "mtp_accepted", "mtp_decodes", "drafted_steps"} <= fields.keys()):
                report["speculation"] = {
                    "source": config["spec"], "draft_max": int(config["spec_draft_max"]),
                    "min_match": int(config["ngram_min_match"]), "drafted_tokens": int(fields["mtp_drafted"]),
                    "accepted_tokens": int(fields["mtp_accepted"]), "verify_decodes": int(fields["mtp_decodes"]),
                    "drafted_steps": int(fields["drafted_steps"]),
                }
        if args.cache_policy in ("slru8", "lru8-decode"):
            events = re.findall(r"^bmoe: admission phase=(prefill|complete) steps=(\d+) "
                                r"bypasses=(\d+) peak_transient_bytes=(\d+)$", stderr, re.M)
            if [row[0] for row in events] != ["prefill", "complete"]:
                raise SystemExit("missing or duplicated admission counters")
            report["admission"] = {
                phase: {"steps": int(steps), "bypasses": int(bypasses),
                        "peak_transient_bytes": int(peak)}
                for phase, steps, bypasses, peak in events
            }
        if args.cache_policy or (prefill and stream):
            rows = DictReader(line for line in csv_lines if line and not line.startswith("#"))
            reads = []
            for step, row in enumerate(rows, 1):
                amount = int(row["read_bytes"])
                if int(row["step"]) != step or amount < 0:
                    raise SystemExit("invalid expert-read token record")
                reads.append(amount)
            if len(reads) != len(tokens) or abs(sum(reads) / 2**20 - report["expert_read_mib_decode"]) > 0.051:
                raise SystemExit("expert-read token records disagree with the generation summary")
            report["expert_read_bytes_by_output_token"] = reads
            report["engine_management_s_per_decode_token"] = float(fields["mgmt_s/tok"])
            report["engine_reader_io_s_per_decode_token"] = float(fields["io_s/tok"])
        data = json.dumps(report, indent=2) + "\n"
        if args.out:
            args.out.write_text(data, encoding="utf-8")
        else:
            sys.stdout.write(data)


if __name__ == "__main__":
    main()
