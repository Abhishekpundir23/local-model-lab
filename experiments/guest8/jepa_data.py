"""Frozen public Kimi decode routes. Keep transitions within each prompt."""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
RETENTION_SHA = "defbe13e06dd244da3eaa05d31869acd4e9b03407d92d0a902b8e9b6471fa3ae"
RANKED_SHA = "590fc040a8c43c513dae95b5a5c4c28f0880015a9db5bb0002e983d2e542b228"
ROUTE = re.compile(r"bmoe: retention step=(\d+) layer=(\d+) ids=(\d+(?:,\d+){5}) keep=\d+,\d+")


def _read(path, expected):
    raw = (ROOT / path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Training input SHA-256 mismatch for {path}")
    return raw


def _steps(rows, count):
    steps = [[] for _ in range(count)]
    for index, (step, layer, ids) in enumerate(rows):
        if step >= count or (step, layer - 1) != divmod(index, 26):
            raise ValueError("Unexpected training step or layer order")
        if (len(ids) != 6 or len(set(ids)) != 6
                or any(type(i) is not int or not 0 <= i < 64 for i in ids)):
            raise ValueError("Expected six distinct Kimi expert IDs")
        steps[step].append(ids)
    if any(len(s) != 26 for s in steps):
        raise ValueError("Incomplete training trace")
    return steps


def _ranked(trial, name):
    # The same route was recorded twice. Require agreement and use it once.
    repeats = []
    for rep in (1, 2):
        key = f"guest-{name}-r{rep}-ranked"
        row, = (r for r in trial["observations"] if r["id"] == key)
        if row["issues"] or row["io_issues"] or not row["matches_reference_ids"]:
            raise ValueError(f"Unverified training run {key}")
        attempt, = trial["raw_attempts"][key]
        log = attempt["guest"]["engine_raw"]["stderr"]
        rows = ((int(t) - 1, int(layer), list(map(int, ids.split(","))))
                for t, layer, ids in ROUTE.findall(log))
        steps = _steps(rows, row["output_tokens"])
        if sha256(bytes(i for s in steps for ids in s for i in ids)).hexdigest() != row["route_sha256"]:
            raise ValueError(f"Route digest mismatch for {key}")
        repeats.append(steps)
    if repeats[0] != repeats[1]:
        raise ValueError(f"Routes differ across repeats for {name}")
    return repeats[0]


def training():
    """Return (name, steps[decode index][layer - 1][router rank]) for five prompts."""
    source = json.loads(_read("results/kimi-retention-plan.json", RETENTION_SHA))["origin"]
    trial = json.loads(_read("results/kimi-ranked-trial.json", RANKED_SHA))
    if trial["plan"]["model"]["sha256"] != source["model"]["sha256"]:
        raise ValueError("Training runs used different GGUF weights")
    traces = []
    for name in ("coding", "cooking", "editing"):
        path = f"results/routes/{name}.jsonl"
        raw = _read(path, source["files"][path]["sha256"])
        rows = ((r["token_index"], r["layer"], r["experts"])
                for r in map(json.loads, raw.splitlines()) if r["phase"] == "decode")
        traces.append((name, _steps(rows, 96)))
    for name in ("staff_board", "garden_notice"):
        traces.append((name, _ranked(trial, name)))
    return traces
