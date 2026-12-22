#!/usr/bin/env python3
"""Measure prompt reuse with sequential execution and server-confirmed slot IDs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from queue_policy import assign
from work_reuse import (HOST, GENERATE, TOKENIZE, completion, counters, guest,
                        post, prefix, ready)


def measured_completion(response, sent):
    # b12939 reports -1 on partial chunks. Only the final event names the slot.
    observed = []

    def lines():
        for line in response:
            if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                event = json.loads(line[5:])
                if event["stop"]:
                    observed.append(event["id_slot"])
            yield line

    result = completion(lines(), sent)
    if len(observed) != 1:
        raise ValueError("No unique completion slot")
    return dict(result, observed_slot=observed[0])


def batch(report, requests, pid, port):
    before = report["server_before"] = counters(pid)
    client = time.process_time()
    start = time.perf_counter()
    inputs = {}
    for name, request in requests.items():
        tokens = post(port, "/tokenize", dict(TOKENIZE, content=request["prompt"]), json.load)["tokens"]
        if not tokens or len(tokens) + GENERATE["n_predict"] > 1024:
            raise ValueError(f"Invalid input length for {name}")
        inputs[name] = tokens
    selected = time.perf_counter()
    assignments = assign(inputs, report["arm"])
    report["schedule_s"] = time.perf_counter() - selected
    report["tokenize_s"] = selected - start
    report["order"] = [key for key, _ in assignments]
    rows = report["results"] = []
    held = [[], []]
    for name, slot in assignments:
        tokens = inputs[name]
        shared = prefix(held[slot], tokens)
        sent = time.perf_counter()
        result = post(port, "/completion", dict(GENERATE, prompt=tokens, id_slot=slot),
                      lambda response: measured_completion(response, sent))
        rows.append(dict(id=name, slot=slot, sent_s=sent-start, input_ids=tokens,
                         adjacent_prefix_n=shared, exact=result["answer"].strip() == requests[name]["expected"],
                         server_after=counters(pid), **result))
        if result["observed_slot"] != slot:
            raise ValueError("Engine selected a different slot")
        held[slot] = tokens
    positions = {key: i for i, key in enumerate(requests)}
    rows.sort(key=lambda row: positions[row["id"]])
    report["batch_wall_s"] = time.perf_counter() - start
    report["client_cpu_s"] = time.process_time() - client
    after = report["server_after"] = counters(pid)
    report["server_cpu_s"] = sum(after[k] - before[k] for k in ("user_s", "system_s"))
    report["batch_cpu_s"] = report["server_cpu_s"] + report["client_cpu_s"]
    report["peak_rss_kib"] = after["VmHWM_kib"]
    report["client_after"] = counters(os.getpid())


def run(args, requests, report):
    info = report["guest_before"] = guest()
    if not (info["cpus"] == 1 and info["affinity"] == [0] and info["interfaces"] == ["lo"]
            and 7 * 2**20 < info["memory_kib"]["MemTotal"] <= 8 * 2**20
            and info["swap_devices"] == info["memory_kib"]["SwapTotal"] == 0):
        raise ValueError("Expected one vCPU, 8 GiB guest, no swap and loopback only")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    slots = 2 if args.arm in ("lru", "ahead") else 1
    cmd = [str(args.engine), "-m", str(args.model), "--host", HOST, "--port", str(port),
           "--offline", "--no-webui", "--device", "none", "-ngl", "0", "--no-repack",
           "--threads", "1", "--threads-batch", "1", "--parallel", str(slots), "-c", str(1024 * slots),
           "-b", "128", "-ub", "128", "--cache-ram", "0", "--cache-prompt",
           "--ctx-checkpoints", "4", "--checkpoint-min-step", "128",
           "--reasoning", "off", "--temp", "0", "--seed", "42", "--warmup"]
    env = dict(LD_LIBRARY_PATH=str(args.engine.parent), HOME="/tmp", LC_ALL="C.UTF-8")
    report.update(command=cmd, env=env, tokenize=TOKENIZE, generate=GENERATE,
                  io_note="Guest process counters. Hostfs can hide storage reads.",
                  hash_note="Model and executable hashes must be checked on the host before boot.")
    with tempfile.TemporaryFile() as log:
        launch = time.perf_counter()
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            ready(proc, port)
            report["startup_s"] = time.perf_counter() - launch
            batch(report, requests, proc.pid, port)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            report["exit_code"] = proc.returncode
            log.seek(0)
            lines = log.read().decode(errors="replace").splitlines()
            report["checkpoint_log"] = [line for line in lines if "checkpoint" in line.lower()]
            if "batch_wall_s" not in report or proc.returncode:
                report["log_tail"] = lines[-30:]
            report["guest_after"] = guest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "engine", "model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--arm", choices=("fifo", "grouped", "lru", "ahead"), required=True)
    args = parser.parse_args()
    data = args.plan.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.plan_sha256:
        raise ValueError("Plan SHA-256 mismatch")
    rows = json.loads(data)["requests"]
    requests = {r["id"]: r for r in rows}
    if len(rows) != 6 or len(requests) != 6:
        raise ValueError("Expected six independent requests with unique IDs")
    report = dict(arm=args.arm, plan_sha256=args.plan_sha256)
    with args.out.open("x") as output:
        try:
            run(args, requests, report)
        except Exception as exc:
            report["error"] = repr(exc)
            raise
        finally:
            json.dump(report, output, ensure_ascii=False, allow_nan=False, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
