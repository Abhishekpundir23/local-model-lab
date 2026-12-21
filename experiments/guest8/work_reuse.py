#!/usr/bin/env python3
"""Compare FIFO and prefix grouping of independent, already queued public prompts in guest8."""
import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time

HOST = "127.0.0.1"
TOKENIZE = {"add_special": True, "parse_special": True}
GENERATE = {"cache_prompt": True, "stream": True, "return_tokens": True,
            "temperature": 0, "seed": 42, "n_predict": 24}


def prefix(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return min(len(a), len(b))


def schedule(inputs, arm):
    """Start with the oldest request. On ties max returns the first remaining ID."""
    pending = list(inputs)
    if arm == "fifo":
        return pending
    order = [pending.pop(0)]
    while pending:
        previous = inputs[order[-1]]
        choice = max(pending, key=lambda name: prefix(previous, inputs[name]))
        order.append(choice)
        pending.remove(choice)
    return order


def guest():
    mem = Path("/proc/meminfo").read_text()
    pattern = r"^(MemTotal|MemAvailable|Cached|SwapTotal|SwapFree):\s+(\d+) kB"
    return dict(utc=datetime.now(timezone.utc).isoformat(), kernel=os.uname().release,
                machine=os.uname().machine, cpus=os.cpu_count(), affinity=sorted(os.sched_getaffinity(0)),
                interfaces=[name for _, name in socket.if_nameindex()],
                swap_devices=len(Path("/proc/swaps").read_text().splitlines()[1:]),
                memory_kib={k: int(v) for k, v in re.findall(pattern, mem, re.M)})


def counters(pid):
    root = Path("/proc") / str(pid)
    # The comm field may contain spaces or parentheses. State is field 3.
    fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
    hz = os.sysconf("SC_CLK_TCK")
    row = dict(user_s=int(fields[11]) / hz, system_s=int(fields[12]) / hz,
               ticks_per_s=hz, major_faults=int(fields[9]), minor_faults=int(fields[7]))
    pattern = r"^(VmRSS|VmHWM|VmSwap|RssAnon|RssFile):\s+(\d+) kB"
    row.update({k + "_kib": int(v) for k, v in re.findall(pattern, (root / "status").read_text(), re.M)})
    io = root / "io"
    row["io"] = ({k: int(v) for k, v in re.findall(r"^(\w+):\s+(-?\d+)", io.read_text(), re.M)}
                 if io.exists() else None)
    return row


def post(port, path, body, consume):
    conn = http.client.HTTPConnection(HOST, port, timeout=300)
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"{path} returned HTTP {response.status}: {response.read(512)!r}")
        return consume(response)
    finally:
        conn.close()


def completion(lines, sent):
    """Use the actual native stream IDs, including any end token carrying empty text."""
    answer, ids, events = "", [], []
    first = last = final = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        elapsed = time.perf_counter() - sent
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        evt = json.loads(payload)
        if "error" in evt or final is not None:
            raise ValueError(f"Unexpected stream event: {evt}")
        delta = evt["content"]
        ids.extend(evt["tokens"])
        answer += delta
        events.append(dict(s=elapsed, text=delta, ids=evt["tokens"]))
        if delta.strip():
            if first is None:
                first = elapsed
            last = elapsed
        if evt["stop"]:
            final = evt
    if final is None:
        raise ValueError("Truncated completion stream")
    counts = {key: final.get(key) for key in ("tokens_evaluated", "tokens_predicted",
                                             "tokens_cached", "stop_type", "truncated")}
    return dict(answer=answer, token_ids=ids, events=events, timings=final["timings"],
                ids_complete=len(ids) == final["tokens_predicted"], first_visible_s=first,
                last_visible_s=last, done_s=time.perf_counter() - sent, **counts)


def batch(report, requests, pid, port):
    before = report["server_before"] = counters(pid)
    client = time.process_time()
    start = time.perf_counter()
    inputs = {}
    for name, request in requests.items():
        tokens = post(port, "/tokenize", dict(TOKENIZE, content=request["prompt"]), json.load)["tokens"]
        if not tokens or len(tokens) + GENERATE["n_predict"] > 1024:
            raise ValueError(f"Invalid length for {name}")
        inputs[name] = tokens
    selected = time.perf_counter()
    order = report["order"] = schedule(inputs, report["arm"])
    report["schedule_s"] = time.perf_counter() - selected
    report["tokenize_s"] = selected - start
    rows = report["results"] = []
    previous = []
    for name in order:
        tokens = inputs[name]
        shared = prefix(previous, tokens)
        sent = time.perf_counter()
        result = post(port, "/completion", dict(GENERATE, prompt=tokens),
                      lambda response: completion(response, sent))
        rows.append(dict(id=name, sent_s=sent-start, input_ids=tokens, adjacent_prefix_n=shared,
                         exact=result["answer"].strip() == requests[name]["expected"],
                         server_after=counters(pid), **result))
        previous = tokens
    positions = {name: i for i, name in enumerate(requests)}
    rows.sort(key=lambda row: positions[row["id"]])
    report["batch_wall_s"] = time.perf_counter() - start
    report["client_cpu_s"] = time.process_time() - client
    after = report["server_after"] = counters(pid)
    report["server_cpu_s"] = sum(after[k] - before[k] for k in ("user_s", "system_s"))
    report["batch_cpu_s"] = report["server_cpu_s"] + report["client_cpu_s"]
    report["peak_rss_kib"] = after["VmHWM_kib"]
    report["client_after"] = counters(os.getpid())


def ready(proc, port):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited at launch ({proc.returncode})")
        conn = http.client.HTTPConnection(HOST, port, timeout=2)
        try:
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(0.1)
    raise TimeoutError("Server did not become ready")


def run(args, requests, report):
    info = report["guest_before"] = guest()
    if not (info["cpus"] == 1 and info["affinity"] == [0] and info["interfaces"] == ["lo"]
            and 7 * 2**20 < info["memory_kib"]["MemTotal"] <= 8 * 2**20
            and info["swap_devices"] == info["memory_kib"]["SwapTotal"] == 0):
        raise ValueError("Expected one vCPU, 8 GiB guest, no swap and loopback only")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    cmd = [str(args.engine), "-m", str(args.model), "--host", HOST, "--port", str(port),
           "--offline", "--no-webui", "--device", "none", "-ngl", "0", "--no-repack",
           "--threads", "1", "--threads-batch", "1", "--parallel", "1", "-c", "1024",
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
    parser.add_argument("--arm", choices=("fifo", "grouped"), required=True)
    args = parser.parse_args()
    data = args.plan.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.plan_sha256:
        raise ValueError("Plan SHA-256 mismatch")
    rows = json.loads(data)["requests"]
    requests = {r["id"]: r for r in rows}
    if len(rows) != 4 or len(requests) != 4:
        raise ValueError("Expected four independent requests with unique IDs")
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
