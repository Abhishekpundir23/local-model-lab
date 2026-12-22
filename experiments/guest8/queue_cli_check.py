#!/usr/bin/env python3
"""Exercise the actual offline Linux batch command on the frozen public queue."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from build_batch import build
from queue_slots_host import PLAN, SHA
from work_reuse_host import digest, hardware

ROOT = PLAN.parents[1]
BEGIN = "<|im_start|>user\n"
END = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def exercise(cache, requests, two_slots, archive):
    flags = ["--json-lines"] + (["--two-slots"] if two_slots else [])
    cmd = [sys.executable, "-I", "-B", str(archive), "--cache", str(cache), *flags]
    texts = [q["prompt"].removeprefix(BEGIN).removesuffix(END) for q in requests]
    if [BEGIN + s + END for s in texts] != [q["prompt"] for q in requests]:
        raise ValueError("Public prompts cannot be reconstructed with the CLI template")
    arrivals = []
    answers = []
    with tempfile.TemporaryFile() as data:
        data.write(json.dumps(texts).encode())
        data.seek(0)
        start = time.perf_counter()
        with subprocess.Popen(cmd, cwd=archive.parent, stdin=data, stdout=subprocess.PIPE) as proc:
            for line in proc.stdout:
                arrivals.append(time.perf_counter() - start)
                answers.append(json.loads(line))
            status = proc.wait()
        elapsed = time.perf_counter() - start
    return dict(command=["python3", "-I", "-B", "lab-batch.pyz", "--cache", "$CACHE_2B", *flags],
                replies=answers, line_after_launch_s=arrivals, exit_code=status, process_wall_s=elapsed,
                exact=[r["answer"].strip() == q["expected"] for r, q in zip(answers, requests)],
                delivered_incrementally=len(arrivals) == len(requests) and arrivals[0] < arrivals[-1] - 0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(PLAN.read_bytes()).hexdigest() != SHA:
        parser.error("Expected the preregistered public prompts")
    requests = json.loads(PLAN.read_bytes())["requests"]
    cache = args.cache.resolve()
    with args.out.open("x") as output, tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "lab-batch.pyz"
        checksum = build(archive)
        report = dict(plan_sha256=SHA, zipapp_sha256=checksum, batch_sha256=digest(ROOT / "batch.py"), host=hardware(),
                      note="Linux host CLI control. Existing local cache, no forced eviction. "
                           "Line timing includes verification and launch. No guest timing claims.")
        for name in ("fifo", "ahead"):
            print("Checking", name, flush=True)
            report[name] = exercise(cache, requests, name == "ahead", archive)
        fifo, ahead = report["fifo"], report["ahead"]
        report["matches_fifo"] = ([r["answer"] for r in fifo["replies"]] ==
                                  [r["answer"] for r in ahead["replies"]])
        report["passed"] = report["matches_fifo"] and all(
            cell["exit_code"] == 0 and cell["delivered_incrementally"] and all(cell["exact"])
            and all(row["stop"] == "eos" for row in cell["replies"]) for cell in (fifo, ahead))
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    if not report["passed"]:
        raise SystemExit("CLI validation failed. Inspect the saved evidence.")


if __name__ == "__main__":
    main()
