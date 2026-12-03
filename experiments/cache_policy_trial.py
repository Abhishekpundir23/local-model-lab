#!/usr/bin/env python3
"""Execute or resume the frozen Linux Kimi LRU/SLRU trial. Requires no Python packages."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
from statistics import median
import subprocess
import sys
import tempfile
import unicodedata


HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / "results" / "kimi-cache-policy-plan.json"
MEASURE = HERE / "measure_stream.py"


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def host():
    def read(name):
        path = Path("/sys/fs/cgroup") / name
        return path.read_text().strip() if path.exists() else None

    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), None)
    return {"kernel": platform.release(), "architecture": platform.machine(),
            "cpu": cpu, "affinity": sorted(os.sched_getaffinity(0)), "cpu_max": read("cpu.max"),
            "memory_max": read("memory.max"), "python": platform.python_version(),
            "swap_devices": max(0, len(Path("/proc/swaps").read_text().splitlines()) - 1)}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).removesuffix(".")


def invoke(command, timeout, lock_fd):
    # The measurement wrapper inherits the lock so an abrupt controller exit cannot
    # start a competing trial while the original model and wrapper are still running.
    with subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          pass_fds=(lock_fd,), start_new_session=True) as child:
        try:
            stdout, stderr = child.communicate(timeout=timeout)
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise
    if child.returncode:
        raise RuntimeError(f"measurement exited {child.returncode}: {stderr[-4000:]}")
    return json.loads(stdout)


def check(row, cell, plan):
    cfg = plan["settings"]
    streamed = cell["arm"] != "resident"
    expected = {"mode": "stream" if streamed else "resident", "model": plan["model"]["filename"],
                "message": plan["prompts"][cell["prompt"]]["message"], "n_predict": cfg["generate"],
                "threads": cfg["threads"], "context_tokens": cfg["context"], "ubatch": cfg["ubatch"],
                "expert_cache_mib": cell["cache_mib"], "experts_dropped": 0,
                "requested_drop_model_file_cache": True, "expert_opened_direct_io": True if streamed else None}
    if streamed:
        expected["expert_cache_policy"] = cell["arm"]
    for key, target in expected.items():
        if key not in row or row[key] != target:
            raise ValueError(f"{cell['id']} expected {key}={target!r}; got {row.get(key)!r}")
    tokens = row["output_token_ids"]
    if not isinstance(tokens, list) or not 0 < len(tokens) <= cfg["generate"] or not all(type(x) is int and x >= 0 for x in tokens):
        raise ValueError("invalid output token IDs")
    for key in ("wall_process_s", "wall_to_first_token_event_s", "load_s", "prefill_s", "engine_decode_tok_s",
                "expert_read_mib_decode", "peak_process_rss_kib"):
        if not math.isfinite(row[key]) or row[key] < 0:
            raise ValueError(f"invalid metric {key}")
    if min(row["wall_process_s"], row["wall_to_first_token_event_s"], row["engine_decode_tok_s"],
           row["peak_process_rss_kib"]) <= 0 or row["wall_to_first_token_event_s"] > row["wall_process_s"]:
        raise ValueError("inconsistent timing or memory measurements")


def pct(candidate, baseline):
    return 100 * (candidate / baseline - 1) if baseline > 0 else None


def summarize(runs, plan):
    by_cell = {(r["prompt"], r["cache_mib"], r["repeat"], r["arm"]): r for r in runs}
    pairs, interactions = [], []
    for name in plan["prompts"]:
        at_size = {}
        for cap in plan["settings"]["cache_sizes_mib"]:
            group = []
            for rep in (1, 2):
                a = by_cell[name, cap, rep, "lru"]
                b = by_cell[name, cap, rep, "slru"]
                paired = {"prompt": name, "cache_mib": cap, "repeat": rep,
                          "lru_run": a["id"], "slru_run": b["id"],
                          "token_matched": a["matches_resident"] and b["matches_resident"],
                          "natural_stop": a["natural_stop"] and b["natural_stop"]}
                for metric in ("decode_expert_mib_per_token", "wall_process_s"):
                    if not paired["token_matched"]:
                        change = None
                    else:
                        x, y = (r["decode_expert_mib_per_token"] if metric == "decode_expert_mib_per_token"
                                else r["measurement"][metric] for r in (a, b))
                        change = pct(y, x)
                    paired[metric + "_change_pct"] = change
                pairs.append(paired)
                group.append(paired)
            at_size[str(cap)] = {}
            for key in ("decode_expert_mib_per_token_change_pct", "wall_process_s_change_pct"):
                values = [r[key] for r in group]
                at_size[str(cap)][key] = median(values) if None not in values else None
            at_size[str(cap)]["all_pairs_natural_stop"] = all(r["natural_stop"] for r in group)
        interaction = {"prompt": name, "median_change_by_cache_mib": at_size}
        for key in ("decode_expert_mib_per_token_change_pct", "wall_process_s_change_pct"):
            low, high = (at_size[str(size)][key] for size in (2048, 4096))
            interaction[key + "_4096_minus_2048_pp"] = high - low if high is not None and low is not None else None
        lo, hi = (at_size[str(s)]["decode_expert_mib_per_token_change_pct"] for s in (2048, 4096))
        if None in (lo, hi):
            sign = "unavailable"
        elif lo == 0 or hi == 0:
            sign = "tie at one or both sizes"
        elif lo > 0 > hi:
            sign = "predicted crossover"
        elif lo < 0 < hi:
            sign = "reverse crossover"
        else:
            sign = "same sign"
        interaction["decode_read_sign"] = sign
        interactions.append(interaction)
    return {"pairs": pairs, "by_prompt": interactions}


def trial(args, lock):
    plan = json.loads(PLAN.read_text())
    if args.model.name != plan["model"]["filename"] or args.model.stat().st_size != plan["model"]["bytes"]:
        raise ValueError("model filename or size differs from frozen plan")
    model_sha = digest(args.model)
    if model_sha != plan["model"]["sha256"]:
        raise ValueError("model SHA-256 differs from frozen plan")
    fingerprint = {"plan_sha256": digest(PLAN), "engine_sha256": digest(args.engine),
                   "model_sha256": model_sha, "runner_sha256": digest(Path(__file__)),
                   "measure_stream_sha256": digest(MEASURE), "environment": host()}
    checkpoint = args.workdir / "state.json"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["fingerprint"] != fingerprint:
            raise ValueError("checkpoint environment, inputs or program changed; use a fresh workdir")
    else:
        state = {"schema": 1, "started_utc": now(), "fingerprint": fingerprint, "runs": [], "attempts": []}
    if args.out.exists() and json.loads(args.out.read_text()).get("fingerprint") != fingerprint:
        raise ValueError("output already contains a different trial")
    order = plan["order"]
    if [r["id"] for r in state["runs"]] != [c["id"] for c in order[:len(state["runs"])]]:
        raise ValueError("checkpoint run ordering differs from plan")
    for cell, saved in zip(order, state["runs"]):
        check(saved["measurement"], cell, plan)
    for attempt in state["attempts"]:
        if attempt["status"] == "started":
            attempt.update(status="interrupted_before_checkpoint", noticed_utc=now())
    write_json(checkpoint, state)
    refs = {r["prompt"]: r["measurement"]["output_token_ids"] for r in state["runs"] if r["arm"] == "resident"}
    for cell in order[len(state["runs"]):]:
        prompt = plan["prompts"][cell["prompt"]]
        streamed = cell["arm"] != "resident"
        cmd = [sys.executable, str(MEASURE), str(args.engine.resolve()), str(args.model.resolve()),
               "stream" if streamed else "resident", prompt["message"], "--generate", str(plan["settings"]["generate"]),
               "--threads", str(plan["settings"]["threads"]), "--drop-file-cache"]
        if streamed:
            cmd += ["--cache-mib", str(cell["cache_mib"]), "--cache-policy", cell["arm"]]
        attempt = {"run_id": cell["id"], "started_utc": now(), "status": "started"}
        state["attempts"].append(attempt)
        write_json(checkpoint, state)
        print(f"Running {cell['id']}", file=sys.stderr, flush=True)
        try:
            row = invoke(cmd, args.timeout, lock.fileno())
            check(row, cell, plan)
            tokens = row["output_token_ids"]
            if not streamed:
                refs[cell["prompt"]] = tokens
            result = {**cell, "measurement": row, "natural_stop": len(tokens) < plan["settings"]["generate"],
                      "matches_resident": tokens == refs[cell["prompt"]],
                      "answer_matches_expected": normalized(row["visible_answer"]) == normalized(prompt["expected"]),
                      "decode_expert_mib_per_token": row["expert_read_mib_decode"] / len(tokens)}
            state["runs"].append(result)
            attempt.update(status="completed", finished_utc=now())
        except BaseException as err:
            attempt.update(status="error", finished_utc=now(), error=f"{type(err).__name__}: {err}")
            write_json(checkpoint, state)
            raise
        write_json(checkpoint, state)
    report = {**state, "finished_utc": now(), "summary": summarize(state["runs"], plan)}
    write_json(args.out, report)
    print(f"Saved {len(report['runs'])} runs to {args.out}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "model", "workdir", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--timeout", type=int, default=300, help="wall seconds allowed for each measurement")
    args = p.parse_args()
    if args.timeout <= 0:
        p.error("timeout must be positive")
    args.workdir.mkdir(parents=True, exist_ok=True)
    try:
        with (args.workdir / "trial.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                p.exit(1, "Another trial process is holding the workdir lock.\n")
            trial(args, lock)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as err:
        p.exit(1, f"{err}\n")


if __name__ == "__main__":
    main()
