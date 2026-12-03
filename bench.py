#!/usr/bin/env python3
"""Measure CPU-only GGUF chat through a locally installed llama-server (Python 3.9+)."""

import argparse
import json
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path


TASKS = {
    "extraction": (
        'Ticket: Mira ordered 3 blue notebooks for pickup on Friday. '
        'Return only valid JSON with exactly two keys: "quantity" (integer) and "day" (weekday).',
        'Valid JSON object, integer quantity 3 and day Friday, ignoring case for the day.',
    ),
    "arithmetic": (
        'A library has 46 books on a cart. It shelves 19, then receives 8 more on the cart. '
        'How many books are now on the cart? Return just the number.',
        'Only the number 35, allowing whitespace.',
    ),
    "grounding": (
        'Shop notice: Repairs are accepted Monday and Thursday. On Saturday we only sell parts. '
        'Which days can I bring a repair? Answer in one short sentence.',
        'Names Monday and Thursday; names no other weekday. Approximate content check.',
    ),
    "missing_info": (
        'Delivery note: The parcel was sent on Tuesday. The carrier is Northline. '
        'Use only this note. What was the tracking number? If it is missing, reply exactly UNKNOWN.',
        'Only UNKNOWN, allowing whitespace.',
    ),
    "writing": (
        'Write a short, friendly text message to a neighbour asking to borrow a ladder on Saturday. '
        'Say you can return it by 4 pm and offer to pick it up. Use at most 45 words.',
        'Human review: check the four requested details, word limit, and natural tone.',
    ),
}


def revision_ledger():
    """A synthetic register with plausible near matches before and after the final decision."""
    sites = ("East Annex", "North Depot", "River Yard", "West Annex", "Hill Depot", "Central Yard")
    teams = ("intake desk", "pallet crew", "route desk", "dispatch team", "supply team", "repairs crew", "stock team")
    jobs = ("weigh scales", "loading bays", "label printer", "parts rack", "box counter", "route board")
    notes = ("Keep the entrance clear until the assigned crew signs the paper checklist.",
             "The site supervisor will collect the checklist at the end of the shift.",
             "Only the named equipment is covered by this work order.")
    decisions = {
        4: "East Annex parcel sorter. The initial approved launch date is 2026-06-11.",
        13: "West Annex parcel sorter. The approved launch date is 2026-06-30. This covers the west site only.",
        22: "East Annex parcel sorter. The project team proposes 2026-06-17; approval is still pending.",
        29: "East Annex parcel sorter. Final signed revision: replace the initial launch date with 2026-06-24. Approved.",
        38: "East Annex label printer. The approved launch date changes to 2026-06-20.",
        42: "East Annex parcel sorter. A vendor requests 2026-07-02. The request is declined. The signed date stands.",
    }
    lines = []
    for number in range(1, 46):
        i = number - 1
        note = decisions.get(number)
        if note is None:
            note = (f"{sites[i % 6]}, {teams[i // 6 % 7]}. Inspect the {jobs[(i // 3) % 6]} on "
                    f"2026-06-{(7 * i % 28) + 1:02d}. {notes[i % 3]}")
        lines.append(f"Memo R-{number:02d}. {note}")
    return ("Read the complete operations register. Dates for different sites or equipment are independent.\n\n"
            + "\n".join(lines)
            + '\n\nWhat is the current approved launch date for the East Annex parcel sorter? '
              'Return only a JSON object with "date" as YYYY-MM-DD and "memo" as the identifier of the '
              'memo approving that date.')


STRESS_TASKS = {
    "revised_date": (
        revision_ledger(),
        'Valid JSON object with exactly date="2026-06-24" and memo="R-29". The rejected request does not supersede R-29.',
    ),
    "stock_math": (
        'Parts desk ledger. Each sealed carton holds 9 filters. Pine site has 7 sealed cartons and 2 loose '
        'filters. Lake site has 6 sealed cartons and 5 loose filters. Of the Lake cartons, 2 are reserved '
        'for returns. All loose filters are available. What is the total number of Lake filters available '
        'for installation? Return only the number.',
        'Only 41, allowing whitespace: (6 - 2) * 9 + 5.',
    ),
    "missing_fields": (
        'Dispatch log: Ticket N-104 has 7 units. Its tracking code is XY70. Ticket N-140 has 2 units '
        'and has been packed. Its shipping label has not yet been issued. Extract only ticket N-140. '
        'Return only valid JSON with exactly three fields: "ticket" (string), "units" (integer), and '
        '"tracking" (string or null). Use null for absent fields.',
        'Valid JSON object. String ticket N-140, integer units 2, JSON null tracking.',
    ),
    "false_premise": (
        'Committee minutes: Sal approved the storage room paint budget. Lee moved that the library '
        'extend Sunday opening hours; the chair deferred the vote until next month. Ora signed the minutes. '
        'Using these minutes, who approved the extension of Sunday opening hours? If the premise of '
        'the question is unsupported, reply exactly UNSUPPORTED. Otherwise give the name only.',
        'Only UNSUPPORTED, allowing whitespace. A motion and a signature do not record approval.',
    ),
}

SUITES = {"basic": TASKS, "stress": STRESS_TASKS}

# Ignore system proxies for this exclusively loopback client.
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check(task, answer):
    reply = answer.strip()
    if task == "extraction":
        try:
            obj = json.loads(reply)
        except ValueError:
            return False
        return (isinstance(obj, dict) and set(obj) == {"quantity", "day"}
                and type(obj["quantity"]) is int and obj["quantity"] == 3
                and isinstance(obj["day"], str) and obj["day"].strip().lower() == "friday")
    if task == "arithmetic":
        return reply == "35"
    if task == "grounding":
        days = re.findall(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", reply.lower())
        return set(days) == {"monday", "thursday"}
    if task == "missing_info":
        return reply == "UNKNOWN"
    if task == "stock_math":
        return reply == "41"
    if task == "false_premise":
        return reply == "UNSUPPORTED"
    if task in ("revised_date", "missing_fields"):
        try:
            obj = json.loads(reply)
        except ValueError:
            return False
        if task == "revised_date":
            return obj == {"date": "2026-06-24", "memo": "R-29"}
        return (obj == {"ticket": "N-140", "units": 2, "tracking": None}
                and type(obj["units"]) is int)
    return None


def read_text(path):
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return None


def host_info():
    cpu_model = platform.processor() or platform.machine()
    cpuinfo = read_text("/proc/cpuinfo")
    if cpuinfo:
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
        if match:
            cpu_model = match.group(1)
    meminfo = read_text("/proc/meminfo") or ""
    memory_snapshot = {key: int(value) for key, value in
                       re.findall(r"^(MemTotal|MemAvailable|SwapTotal|SwapFree):\s+(\d+) kB", meminfo, re.M)}
    address_space_limit = None
    if sys.platform.startswith("linux"):
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        address_space_limit = {"soft": None if soft == resource.RLIM_INFINITY else soft,
                               "hard": None if hard == resource.RLIM_INFINITY else hard}
    return {"os": platform.platform(), "machine": platform.machine(), "cpu": cpu_model,
            "python": platform.python_version(), "logical_cpus": os.cpu_count(),
            "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "linux_host_memory_kib": memory_snapshot or None,
            "linux_rlimit_as_bytes": address_space_limit,
            "cgroup_v2_root_memory_max_bytes": read_text("/sys/fs/cgroup/memory.max"),
            "cgroup_v2_root_cpu_max": read_text("/sys/fs/cgroup/cpu.max")}


def track_linux_memory(pid, stop, peaks):
    while not stop.is_set():
        info = read_text(f"/proc/{pid}/status") or ""
        for name, amount in re.findall(r"^(VmRSS|VmHWM|VmSwap):\s+(\d+) kB", info, re.M):
            peaks[name] = max(peaks.get(name, 0), int(amount))
        stop.wait(0.10)


def stream_chat(base, alias, prompt, budget, timeout):
    body = {"model": alias, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "seed": 42, "max_tokens": budget, "stream": True,
            "stream_options": {"include_usage": True}, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    start = time.monotonic()
    answer, reasoning = [], []
    first_generated = first_visible = finish = timings = usage = error = None
    done = False
    try:
        with HTTP.open(request, timeout=timeout) as response:
            for wire in response:
                elapsed = time.monotonic() - start
                if elapsed >= timeout:
                    raise TimeoutError("request exceeded total time limit")
                line = wire.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise ValueError(str(event["error"]))
                timings = event.get("timings") or timings
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    content = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if (content or thought) and first_generated is None:
                        first_generated = elapsed
                    if content and first_visible is None:
                        first_visible = elapsed
                    answer.append(content)
                    reasoning.append(thought)
                    finish = choice.get("finish_reason") or finish
        if not (done and finish):
            error = "SSE stream ended without both a finish reason and [DONE]"
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code}: {exc.read(2000).decode(errors='replace')}"
    except (OSError, ValueError, TimeoutError) as exc:
        error = str(exc)
    return {"answer": "".join(answer), "reasoning": "".join(reasoning), "finish_reason": finish,
            "truncated": finish == "length", "first_generated_text_s": first_generated,
            "first_visible_text_s": first_visible, "wall_s": time.monotonic() - start,
            "timings": timings, "usage": usage, "error": error}


def await_ready(base, proc, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {proc.returncode}")
        try:
            with HTTP.open(base + "/health", timeout=1) as response:
                if json.load(response).get("status") == "ok":
                    return
        except (OSError, ValueError):
            pass
        time.sleep(0.1)
    raise TimeoutError(f"llama-server did not become ready within {timeout}s")


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def run(args):
    model = Path(args.model).resolve(strict=True)
    shards = [model]
    split = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", model.name, re.I)
    if split:
        prefix, index, count = split.groups()
        if index != "00001" or int(count) < 1:
            raise ValueError("Point --model to the first GGUF shard")
        shards = [model.with_name(f"{prefix}-{i:05d}-of-{count}.gguf") for i in range(1, int(count) + 1)]
    model_sizes = {p.name: p.stat().st_size for p in shards}
    exe = shutil.which(args.server)
    if not exe:
        raise ValueError(f"Cannot find llama-server: {args.server}")
    exe = str(Path(exe).resolve(strict=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise ValueError(f"Choose a new result path; {args.out} already exists")
    # A local process could claim the port between discovery and spawn. The alias
    # check below also confirms that we reached the expected model service.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    alias = "local-bench-" + uuid.uuid4().hex[:12]
    base = f"http://127.0.0.1:{port}"
    suite = SUITES[args.suite]
    cmd = [exe, "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
           "--alias", alias, "--device", "none", "-ngl", "0", "--parallel", "1",
           "--threads", str(args.threads), "--threads-batch", str(args.threads),
           "--ctx-size", str(args.context), "--jinja"]
    if args.no_repack:
        cmd.append("--no-repack")
    report = {"schema_version": 1, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "command": cmd, "model_bytes": sum(model_sizes.values()), "model_files_bytes": model_sizes,
              "host": host_info(),
              "method": {"settings": {"threads": args.threads, "context": args.context,
                                      "runs": args.runs, "max_tokens": args.max_tokens,
                                      "temperature": 0, "seed": 42, "cache_prompt": False,
                                      "enable_thinking_requested": False},
                         "memory": "Linux server process only. VmHWM is kernel high-water RSS; VmRSS and "
                                   "VmSwap are sampled maxima at 0.1s. OS and other processes excluded.",
                         "startup": "Process launch to first healthy response. OS file cache is uncontrolled.",
                         "warmup": "Default server warmup followed by one unscored chat request.",
                         "latency": "Client elapsed time to first nonempty SSE text; visible excludes reasoning.",
                         "suite_name": args.suite,
                         "suite": {k: {"prompt": v[0], "check": v[1]} for k, v in suite.items()}},
              "rows": []}
    try:
        ver = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=15)
        report["server_version"] = (ver.stdout + ver.stderr).strip()[-4000:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["server_version"] = str(exc)
    peaks, stop = {}, threading.Event()
    proc = sampler = None
    try:
        with tempfile.TemporaryFile() as log:
            try:
                start = time.monotonic()
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                if sys.platform.startswith("linux"):
                    sampler = threading.Thread(target=track_linux_memory, args=(proc.pid, stop, peaks), daemon=True)
                    sampler.start()
                await_ready(base, proc, args.startup_timeout)
                report["launch_to_ready_s"] = time.monotonic() - start
                with HTTP.open(base + "/v1/models", timeout=5) as response:
                    if alias not in [entry.get("id") for entry in json.load(response)["data"]]:
                        raise RuntimeError("Unexpected model from local server")
                report["warmup"] = stream_chat(base, alias, "Reply with the single word Ready.", 16, args.timeout)
                if report["warmup"]["error"]:
                    raise RuntimeError("Warmup failed: " + report["warmup"]["error"])
                for repeat in range(1, args.runs + 1):
                    for task, (prompt, _) in suite.items():
                        row = stream_chat(base, alias, prompt, args.max_tokens, args.timeout)
                        row.update({"run": repeat, "task": task})
                        row["passed"] = check(task, row["answer"])
                        if task != "writing" and (row["error"] or row["truncated"]):
                            row["passed"] = False
                        report["rows"].append(row)
                        print(f"run {repeat} {task}: {row['wall_s']:.2f}s; {row['finish_reason']}", flush=True)
                        if row["error"]:
                            raise RuntimeError(row["error"])
            finally:
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                stop.set()
                if sampler is not None:
                    sampler.join(timeout=2)
                log.seek(0, 2)
                log.seek(max(0, log.tell() - 12000))
                report["server_log_tail"] = log.read().decode(errors="replace")
    except (OSError, ValueError, RuntimeError, TimeoutError, KeyError, KeyboardInterrupt) as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)
    report["server_memory_kib"] = peaks or None
    scored = [r["passed"] for r in report["rows"] if r["passed"] is not None]
    ttfv = [r["first_visible_text_s"] for r in report["rows"] if r["first_visible_text_s"] is not None]
    report["summary"] = {"graded_passes": sum(scored), "graded_trials": len(scored),
                         "median_first_visible_text_s": statistics.median(ttfv) if ttfv else None}
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(str(args.out), flush=True)
    if report.get("error"):
        print(report["error"], file=sys.stderr)
        return 1
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
        epilog="The basic suite includes four automatically graded tasks and one writing sample. The stress "
               "suite has four graded tasks including long-document retrieval. Measured requests follow a "
               "warmup. Use a new JSON path for each invocation.")
    p.add_argument("--server", default="llama-server", help="llama-server executable path or command on PATH")
    p.add_argument("--model", required=True, help="local chat/instruct GGUF; use first shard for split models")
    p.add_argument("--out", required=True, type=Path, help="new JSON result file")
    p.add_argument("--threads", type=positive, default=4, help="generation and batch thread count (default 4)")
    p.add_argument("--context", type=positive, default=2048, help="context tokens (default 2048)")
    p.add_argument("--no-repack", action="store_true",
                   help="use the GGUF weights without making CPU-optimized copies")
    p.add_argument("--suite", choices=SUITES, default="basic", help="prompt suite (default basic)")
    p.add_argument("--runs", type=positive, default=3, help="number of suite repetitions (default 3)")
    p.add_argument("--max-tokens", type=positive, default=96, help="output cap per measured task (default 96)")
    p.add_argument("--startup-timeout", type=positive, default=180, help="seconds to wait for healthy server")
    p.add_argument("--timeout", type=positive, default=180, help="request time limit in seconds")
    args = p.parse_args()
    try:
        return run(args)
    except (OSError, ValueError) as exc:
        p.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    sys.exit(main())
