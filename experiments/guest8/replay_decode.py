#!/usr/bin/env python3
"""Recompute a published decode trial from its raw records, offline and without the GGUF."""
import argparse
import json
from pathlib import Path
import re
import tempfile

import dense_summary
import layer2_summary
import ngram_summary
import onepass_summary
import ranked_summary
import resume_summary
import slots_summary
from ngram_summary import demand
from prefill_batch_summary import sha

RESULTS = Path(__file__).resolve().parents[2] / "results"
SCORERS = {"ngram": ngram_summary, "layer2": layer2_summary, "slots": slots_summary,
           "onepass": onepass_summary, "ranked": ranked_summary, "resume": resume_summary,
           "dense": dense_summary}


def serialized(value):
    # Match length_trial.save, including the newline and literal UTF-8 text.
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def replay(study, results=RESULTS):
    plan = results / f"kimi-{study}-plan.json"
    report = json.loads((results / f"kimi-{study}-trial.json").read_bytes())
    digest = sha(plan.read_bytes())
    demand(report["plan_sha256"] == digest, "Plan and published hash differ")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        (raw / "manifest.json").write_bytes(serialized(report["manifest"]))
        for cell, attempts in report["raw_attempts"].items():
            demand(re.fullmatch(r"[A-Za-z0-9_-]+", cell), "Invalid cell name")
            for attempt in attempts:
                name = attempt["name"]
                demand(re.fullmatch(r"attempt-[0-9]+", name), "Invalid attempt name")
                dest = raw / cell / name
                dest.mkdir(parents=True)
                for filename, key in (("boot.log", "boot_log"), ("guest.json", "guest"), ("receipt.json", "receipt")):
                    if key in attempt:
                        data = attempt[key].encode() if key == "boot_log" else serialized(attempt[key])
                        demand(sha(data) == attempt["sha256"][filename], f"Hash mismatch in {cell}/{name}/{filename}")
                        (dest / filename).write_bytes(data)
        recomputed = SCORERS[study].analyze(plan, digest, raw)
        demand(serialized(recomputed) == serialized(report), "Replayed study differs from published report")
    return recomputed["registered"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=SCORERS, nargs="?", default="slots")
    args = parser.parse_args()
    endpoints = replay(args.study)
    print("Replay matches the published report.")
    print(json.dumps(endpoints, indent=2))
