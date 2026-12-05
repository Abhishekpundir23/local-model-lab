#!/usr/bin/env python3
"""Run or resume the prespecified Linux Kimi SRRIP versus LRU benchmark."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import cache_policy_trial as common


HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / "results" / "kimi-srrip-plan.json"
FROZEN_PLAN_SHA256 = "54b647ba9cd9566cf612ac6ef486a91ba4106116eba84a1e536057ce33fe8d77"


def provenance(args, plan):
    cfg = plan["settings"]
    env = common.host()
    cpu_limit = (env["cpu_max"] or "").split()
    four_core_limit = (len(cpu_limit) == 2 and all(v.isdecimal() for v in cpu_limit) and
                       int(cpu_limit[0]) == cfg["cgroup_cpu_quota_cores"] * int(cpu_limit[1]))
    planned = (env["memory_max"] == str(cfg["cgroup_memory_bytes"]) and env["swap_devices"] == 0 and four_core_limit)
    if not planned and not args.replication:
        raise ValueError("host differs from the frozen 16 GiB / four-core / zero-swap condition; use --replication for another Linux host")
    env["host_kernel_memory_kib"] = {line.split(":")[0]: int(line.split()[1])
                                    for line in Path("/proc/meminfo").read_text().splitlines()
                                    if line.startswith(("MemTotal:", "SwapTotal:"))}
    env["swap_backing_types_and_sizes_kib"] = [{"type": item[1], "size_kib": int(item[2])}
                                               for item in (line.split() for line in Path("/proc/swaps").read_text().splitlines()[1:])]
    env["observed_frozen_host_limits"] = planned
    if args.model.name != plan["model"]["filename"] or args.model.stat().st_size != plan["model"]["bytes"]:
        raise ValueError("GGUF filename or size differs from plan")
    model_sha = common.digest(args.model)
    if model_sha != plan["model"]["sha256"]:
        raise ValueError("GGUF SHA-256 differs from plan")
    return {"execution_profile": "external_linux_replication" if args.replication else "frozen_host",
            "environment": env, "plan_sha256": common.digest(PLAN), "model_sha256": model_sha,
            "engine_sha256": common.digest(args.engine), "measure_stream_sha256": common.digest(common.MEASURE),
            "runner_sha256": common.digest(Path(__file__)), "helpers_sha256": common.digest(Path(common.__file__))}


def outcome(plan, cell, row, refs, replication=False):
    common.check(row, cell, plan)
    streamed = cell["arm"] != "resident"
    if not replication and (row["host_swap_devices"] or row["max_observed_process_swap_kib_at_token_event"] not in (None, 0)):
        raise ValueError("unexpected swap in measurement")
    config = dict(word.split("=", 1) for line in row["engine_config"] for word in line.split() if "=" in word)
    for key, value in {"temp": "0", "chatml": "1", "spec": "off", "n_expert_used": "6",
                       "moe_stream": str(int(streamed))}.items():
        if config.get(key) != value:
            raise ValueError(f"expected {key}={value} in measured engine configuration")
    tokens = row["output_token_ids"]
    byte_count = None
    if streamed:
        if config.get("io_threads") != str(plan["settings"]["io_threads"]) or config.get("dense_weights") != "anon":
            raise ValueError("unexpected stream I/O or dense-weight configuration")
        reads = row["expert_read_bytes_by_output_token"]
        if len(reads) != len(tokens) or any(type(x) is not int or x < 0 for x in reads):
            raise ValueError("one nonnegative integer expert byte count is required for each output ID")
        byte_count = sum(reads)
        # Upstream CLI rounds the legacy decode byte total to 0.1 MiB.
        if abs(byte_count / 2**20 - row["expert_read_mib_decode"]) > 0.051:
            raise ValueError("per-token read bytes disagree with the engine's decode total")
    answer = row["visible_answer"].strip()
    expected = plan["prompts"][cell["prompt"]]["expected"]
    first = row["wall_to_first_visible_text_s"]
    last = row["wall_to_last_visible_text_update_s"]
    if answer and not (isinstance(first, (int, float)) and isinstance(last, (int, float)) and
                       0 < first <= last <= row["wall_process_s"]):
        raise ValueError("visible answer lacks consistent first/last visible timestamps")
    if not streamed:
        refs[cell["prompt"]] = tokens
    return {**cell, "measurement": row, "matches_resident": tokens == refs[cell["prompt"]],
            "natural_stop": len(tokens) < plan["settings"]["generate"], "has_visible_answer": bool(answer),
            "answer_matches_expected": len(answer.splitlines()) == 1 and common.normalized(answer) == common.normalized(expected),
            "decode_expert_bytes": byte_count,
            "decode_expert_mib_per_token": byte_count / (2**20 * len(tokens)) if streamed else None}


def reduction(candidate, baseline):
    return 100 * (baseline - candidate) / baseline if baseline > 0 else None


def median_of_both(values):
    return median(values) if len(values) == 2 and None not in values else None


def summarize(runs, plan):
    lookup = {(x["prompt"], x["repeat"], x["arm"]): x for x in runs}
    pairs, tasks = [], {}
    for prompt in plan["prompts"]:
        reads, times = [], []
        for repeat in (1, 2):
            old, new = (lookup[prompt, repeat, arm] for arm in ("lru", "srrip"))
            match = old["matches_resident"] and new["matches_resident"]
            complete = all(x["natural_stop"] and x["has_visible_answer"] for x in (old, new))
            # The identical token sequences have the same denominator, so use integer byte totals.
            b = reduction(new["decode_expert_bytes"], old["decode_expert_bytes"]) if match else None
            t = reduction(new["measurement"]["wall_process_s"], old["measurement"]["wall_process_s"]) if match and complete else None
            pairs.append({"prompt": prompt, "repeat": repeat, "lru_id": old["id"], "srrip_id": new["id"],
                          "both_match_resident": match, "both_finished_with_visible_answer": complete,
                          "decode_mib_per_token_reduction_pct": b, "complete_wall_reduction_pct": t})
            reads.append(b)
            times.append(t)
        tasks[prompt] = {"median_decode_mib_per_token_reduction_pct": median_of_both(reads),
                         "median_complete_wall_reduction_pct": median_of_both(times),
                         "resident_answer_matches_expected": lookup[prompt, 0, "resident"]["answer_matches_expected"]}
    exact = all(r["matches_resident"] for r in runs)
    read_wins = sum(t["median_decode_mib_per_token_reduction_pct"] is not None and
                    t["median_decode_mib_per_token_reduction_pct"] >= 5 for t in tasks.values())
    time_wins = sum(t["median_complete_wall_reduction_pct"] is not None and
                    t["median_complete_wall_reduction_pct"] > 0 for t in tasks.values())
    return {"all_streams_token_identical_to_resident": exact, "paired_repetitions": pairs, "by_prompt": tasks,
            "read_reduction_at_least_5pct_tasks": read_wins, "complete_wall_improved_tasks": time_wins,
            "primary_met": exact and read_wins >= 3, "secondary_met": exact and time_wins >= 3}


def trial(args, lock):
    if common.digest(PLAN) != FROZEN_PLAN_SHA256:
        raise ValueError("plan differs from the original preregistered artifact")
    plan = json.loads(PLAN.read_text())
    fingerprint = provenance(args, plan)
    checkpoint = args.workdir / "state.json"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["fingerprint"] != fingerprint:
            raise ValueError("checkpoint program, host or inputs changed; use a fresh workdir")
    else:
        patch_hashes = {p.name: common.digest(p) for p in sorted(HERE.glob("*.patch"))}
        state = {"schema_version": 1, "started_utc": common.now(), "fingerprint": fingerprint,
                 "model": plan["model"], "engine": plan["engine"], "settings": plan["settings"],
                 "patch_artifacts_present_at_start": patch_hashes, "runs": [], "attempts": []}
    if args.out.exists() and json.loads(args.out.read_text()).get("fingerprint") != fingerprint:
        raise ValueError("output exists with a different fingerprint")
    order = plan["order"]
    if [r["id"] for r in state["runs"]] != [c["id"] for c in order[:len(state["runs"])]]:
        raise ValueError("checkpoint is not a prefix of the frozen run order")
    refs = {}
    for cell, saved in zip(order, state["runs"]):
        if outcome(plan, cell, saved["measurement"], refs, args.replication) != saved:
            raise ValueError(f"{cell['id']} checkpoint inconsistent with raw measurements")
    for attempt in state["attempts"]:
        if attempt["status"] == "started":
            attempt.update(status="interrupted_before_checkpoint", noticed_utc=common.now())
    common.write_json(checkpoint, state)
    cfg = plan["settings"]
    for cell in order[len(state["runs"]):]:
        streamed = cell["arm"] != "resident"
        cmd = [sys.executable, str(common.MEASURE), str(args.engine.resolve()), str(args.model.resolve()),
               "stream" if streamed else "resident", plan["prompts"][cell["prompt"]]["message"],
               "--generate", str(cfg["generate"]), "--threads", str(cfg["threads"]), "--drop-file-cache"]
        if streamed:
            cmd += ["--cache-mib", str(cell["cache_mib"]), "--cache-policy", cell["arm"]]
        attempt = {"run_id": cell["id"], "started_utc": common.now(), "command": cmd, "status": "started"}
        state["attempts"].append(attempt)
        common.write_json(checkpoint, state)
        print(f"Running {cell['id']}", file=sys.stderr, flush=True)
        try:
            row = common.invoke(cmd, args.timeout, lock.fileno())
            state["runs"].append(outcome(plan, cell, row, refs, args.replication))
            attempt.update(status="completed", finished_utc=common.now())
        except BaseException as err:
            attempt.update(status="error", finished_utc=common.now(), error=f"{type(err).__name__}: {err}")
            common.write_json(checkpoint, state)
            raise
        common.write_json(checkpoint, state)
    report = {**state, "finished_utc": common.now(), "summary": summarize(state["runs"], plan)}
    common.write_json(args.out, report)
    print(f"Saved {len(report['runs'])} measurements to {args.out}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "model", "workdir", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--timeout", type=int, default=300, help="maximum wall seconds per measurement")
    p.add_argument("--replication", action="store_true",
                   help="label an external Linux replication and record its actual cgroup and swap settings")
    args = p.parse_args()
    if args.timeout <= 0:
        p.error("timeout must be positive")
    args.workdir.mkdir(parents=True, exist_ok=True)
    try:
        with (args.workdir / "trial.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            trial(args, lock)
    except BlockingIOError:
        p.exit(1, "Another process is using this workdir.\n")
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.TimeoutExpired) as err:
        p.exit(1, f"{err}\n")


if __name__ == "__main__":
    main()
