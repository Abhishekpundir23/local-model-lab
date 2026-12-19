#!/usr/bin/env python3
"""Audit and score the preregistered Kimi prompt-lookup decoding experiment."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path
import re
from statistics import median

from prefill_batch_summary import as_float, number, read_attempt, reduction, sha, valid_ids

PLAN = Path(__file__).resolve().parents[2] / "results/kimi-ngram-plan.json"


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def conjunction(values):
    """A measured failure falsifies the claim even if a different endpoint is missing."""
    values = list(values)
    if False in values:
        return False
    return True if values and all(v is True for v in values) else None


def csv_fields(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def execution(cell):
    # A one-pass guest can use ordinary mmap as well as buffered streaming.
    streamed = cell["kind"] == "guest" and cell["mode"] not in ("mmap64", "mmap512")
    return streamed, cell["mode"] == "ngram", cell.get("ubatch", 64)


def verify_command(argv, cell, plan):
    """Reconstruct the native command, permitting only the registered options."""
    streamed, lookup, width = execution(cell)
    flags = {"--progress", "--chatml"}
    values = {"-n": "64", "-p": plan["prompts"][cell["prompt"]]["message"], "-c": "512",
              "--ubatch": str(width), "-t": "1", "--temp": "0"}
    if streamed:
        flags.update(("--moe-stream", "--no-odirect"))
        dense = "mmap" if cell["mode"] == "mapped" else "anon"
        values.update({"--cache-mb": "0", "--dense-weights": dense, "--io-threads": "4"})
    if lookup:
        flags.add("--ngram")
        values.update({"--draft": "3", "--ngram-min-match": "3"})
    if cell["mode"] == "layer2":
        flags.add("--layer2-cache")
    if cell["mode"] != "plain" and plan["settings"].get("resume_kv"):
        # File identity, source receipt and path are checked in audit_prompt_state.
        name = "--kv-save" if cell["mode"] == "save" else "--kv-load"
        values[name] = argv[argv.index(name) + 1]
    if cell["mode"] in ("inplace", "ranked", "direct", "jepa"):
        flags.add("--layer2-inplace")
        if plan["settings"].get("ranked"):
            flags.add("--layer2-trace")
        if cell["mode"] != "inplace":
            flags.add("--layer2-" + cell["mode"])
    args = iter(argv[1:])
    for arg in args:
        if arg in flags:
            flags.remove(arg)
        elif arg in values:
            demand(next(args, None) == values.pop(arg), f"Unexpected native argument for {arg}")
        elif arg == "-m":
            demand(Path(next(args)).name == plan["model"]["filename"], "Wrong GGUF filename")
        elif arg == "--csv":
            demand(bool(next(args)), "Missing native metrics path")
        else:
            raise ValueError(f"Unexpected native option {arg}")
    demand(not flags and not values and argv.count("-m") == argv.count("--csv") == 1, "Incomplete engine command")


def audit_dense_mode(cell, exported, stderr):
    """Distinguish ordinary mmap from mapping only the streamer's non-expert weights."""
    streamed, _, _ = execution(cell)
    policy = "mmap" if cell["mode"] == "mapped" else "anon"
    demand("(mmap = true, direct_io = false)" in stderr, "Initial model mapping not confirmed")
    if streamed:
        demand(exported.count("--dense-weights") == 1
               and exported[exported.index("--dense-weights") + 1] == policy, "Wrong observer policy")
    else:
        demand("--dense-weights" not in exported, "Unexpected dense option on ordinary mmap")
    rebound = "bmoe: dense-weights=anon — 959 MiB in 352 anon buffers"
    if streamed and policy == "anon":
        demand(stderr.splitlines().count(rebound) == 1, "Anonymous copy did not activate")
    else:
        demand("bmoe: dense-weights=anon" not in stderr, "Unexpected anonymous dense copy")
    # Ordinary mmap reports the inactive default in the CSV.
    return {"dense_weights": policy, "predict_spec_max": "2" if streamed else "0"}


def audit_prompt_state(row, cell, receipt, guest):
    """Check full rendered input separately from the native CSV's evaluated suffix."""
    m, log = guest["measurement"], guest["engine_raw"]["stderr"]
    ids = m["input_ids"]
    n, used, evaluated = m["prompt_tokens"], m["reused_tokens"], m["evaluated_tokens"]
    demand(valid_ids(ids) and n == len(ids) == used + evaluated and n + 64 + 8 <= 512
           and evaluated > 0 and used >= 0, "Invalid full input or reused token count")
    text = f"bmoe: kv_input full_tokens={n} reused_tokens={used} ids=" + ",".join(map(str, ids))
    demand([s for s in log.splitlines() if s.startswith("bmoe: kv_input")] == [text],
           "Native input trace differs from measurement")
    row.update(input_ids=ids, reused_tokens=used, evaluated_tokens=evaluated)
    lines = [s for s in log.splitlines() if s.startswith("bmoe: kv_file")]
    action = "load" if cell["mode"] in ("load", "mapped", "mmap512") else cell["mode"]
    if action == "plain":
        demand(not lines and not used and "kv_file" not in m, "Unexpected snapshot in control")
        return
    kv = m["kv_file"]
    path = Path(kv["path"])
    def value(args, key):
        demand(args.count(key) == 1, f"Missing or duplicated {key}")
        return args[args.index(key) + 1]
    expected = (f"bmoe: kv_file action={action} stored_tokens={kv['stored_tokens']} reused_tokens={used} "
                f"evaluated_tokens={evaluated} file_bytes={kv['file_bytes']}")
    demand(lines == [expected] and kv["action"] == action and kv["file_bytes"] > 12 + 4*kv["stored_tokens"]
           and kv["reused_tokens"] == used and kv["evaluated_tokens"] == evaluated
           and re.fullmatch("[0-9a-f]{64}", kv["sha256"]) and min(kv["seal_s"], kv["verify_s"]) >= 0
           and all(value(args, "--kv-" + action) == str(path) for args in (guest["command"], m["engine_argv"])),
           "Snapshot telemetry, path or receipt mismatch")
    if action == "save":
        demand(path == Path("/out/prompt.kv") and not used and kv["stored_tokens"] == n and not kv["verify_s"],
               "Saved snapshot differs from input")
    else:
        source = Path(value(receipt["command"], "--saved-result"))
        demand(action == "load" and receipt["host_kv_fadvise"]["ok"] and source.is_relative_to("/host")
               and source.name == "guest.json" and source.parent.parent.name == cell["source"]
               and re.fullmatch(r"attempt-\d+", source.parent.name) and path == source.with_name("prompt.kv")
               and value(guest["command"], "--kv-sha256") == kv["sha256"] and not kv["seal_s"]
               and kv["verify_s"] <= m["wall_to_first_token_event_s"] + .00011, "Wrong snapshot source or clock")


def reconstruct(raw, m, cap):
    body, divider, final = raw["stdout"].partition("=== answer ===\n")
    demand(divider and "\n=== perf ===\n" in final, "Missing original answer/performance output")
    events = [json.loads(line.removeprefix("BMOE_PROGRESS ")) for line in body.splitlines()
              if line.startswith("BMOE_PROGRESS ")]
    ids = [e["token_id"] for e in events]
    demand(valid_ids(ids) and ids == m["output_token_ids"] and len(ids) <= cap, "Native token-ID mismatch")
    shown, visible = "", []
    for i, e in enumerate(events, 1):
        demand(e["step"] == i and e["steps"] == cap, "Nonsequential native output or wrong budget")
        new = e["delta_text"] if e.get("reset") else shown + e["delta_text"]
        if new != shown and new.strip():
            visible.append(i - 1)
        shown = new
    demand(shown == m["visible_answer"] == final.partition("\n=== perf ===\n")[0], "Rendered answer mismatch")
    return ids, shown, visible


def observe_clocks(m, ids, visible):
    times = m["token_arrivals_s"]
    demand(len(times) == len(ids) and all(number(t) for t in times) and times == sorted(times),
           "Invalid per-token arrival clock")
    demand(visible and m["first_visible_event_number"] == visible[0] + 1, "First visible event mismatch")
    first, last = times[visible[0]], times[visible[-1]]
    for field, expected in (("wall_to_first_token_event_s", times[0]), ("wall_to_first_visible_text_s", first),
                            ("wall_to_last_visible_text_update_s", last)):
        demand(number(m[field]) and abs(m[field] - expected) <= .00011, f"{field} differs from per-event clock")
    demand(number(m["wall_process_s"]) and times[-1] <= m["wall_process_s"] + .00011,
           "Output event arrived after process exit")
    return {"first_event_s": times[0], "first_visible_s": first, "last_visible_s": last,
            "process_exit_s": m["wall_process_s"]}


def native_counters(raw, m, lines, summary, n, streamed, lookup):
    rows = list(csv.DictReader(line for line in lines if line and not line.startswith("#")))
    demand(len(rows) == n and int(summary["tokens"]) == n, "CSV count differs from emitted IDs")
    reads = [int(r["read_bytes"]) for r in rows]
    sizes = [int(r["mtp_batch"]) for r in rows]
    demand(all(int(r["step"]) == i and int(r["steps"]) == 64 for i, r in enumerate(rows, 1)),
           "CSV steps are out of order or have the wrong budget")
    demand(all(b >= 0 for b in reads), "Negative reader count")
    groups = []
    index = 0
    while index < n:
        width = sizes[index]
        demand(1 <= width <= (4 if lookup else 1) and index + width <= n
               and sizes[index:index + width] == [width] * width,
               "CSV rows do not form complete verification groups")
        demand(all(b == 0 for b in reads[index + 1:index + width]), "Multiple charges within one group")
        demand((reads[index] > 0) == streamed, "Unexpected count at start of a group")
        groups.append({"output_start": index + 1, "emitted": width, "aligned_reader_bytes": reads[index]})
        index += width
    total = sum(reads)
    demand(abs(float(summary["read_MiB"]) - total / 2**20) <= .051
           and m["expert_read_mib_decode"] == float(summary["read_MiB"]), "Decode byte totals disagree")
    p = re.findall(r"^bmoe: expert prefill read_bytes=(\d+)\s*$", raw["stderr"], re.M)
    prefill = int(p[0]) if len(p) == 1 else None
    if streamed:
        demand(prefill and prefill == m["expert_prefill_read_bytes"], "Prompt reader counter mismatch")
        demand(reads == m["expert_read_bytes_by_output_token"], "Exported per-token charges differ from CSV")
    else:
        demand(m.get("expert_prefill_read_bytes") is None and total == 0, "Unexpected native routed reader count")
    drafted, accepted, passes, drafted_steps = (
        int(summary[k]) for k in ("mtp_drafted", "mtp_accepted", "mtp_decodes", "drafted_steps"))
    demand(passes == len(groups) and 0 <= drafted_steps <= passes and drafted_steps <= drafted <= drafted_steps * 3,
           "Inconsistent draft width, coverage or verification passes")
    # The target can accept one terminal EOG token without emitting it.
    demand(0 <= accepted <= drafted and accepted - (n - passes) in (0, 1), "Invalid accepted token count")
    speculation = {"source": "ngram" if lookup else "off", "draft_max": 3 if lookup else 0,
                   "min_match": 3 if lookup else 0, "drafted_tokens": drafted, "accepted_tokens": accepted,
                   "verify_decodes": passes, "drafted_steps": drafted_steps}
    demand(m["speculation"] == speculation, "Observer speculation counters differ from CSV")
    if lookup:
        match = re.search(r"^ngram: (\d+)/(\d+) drafts accepted .*?\((\d+) decodes for (\d+) tokens\)$",
                          raw["stdout"], re.M)
        covered = re.search(r"^ngram: drafted on (\d+) of (\d+) steps", raw["stdout"], re.M)
        demand(match and tuple(map(int, match.groups())) == (accepted, drafted, passes, n)
               and covered and tuple(map(int, covered.groups())) == (drafted_steps, passes),
               "Native summary and CSV disagree on draft counters")
    else:
        demand(drafted == accepted == drafted_steps == 0, "Plain arm proposed or accepted a draft")
    return {"prefill_bytes": prefill if streamed else None, "decode_bytes": total if streamed else None,
            "decode_bytes_per_emitted_id": total / n if streamed else None, "verify_decodes": passes,
            "drafted_steps": drafted_steps, "drafted_tokens": drafted, "accepted_tokens": accepted,
            "unaccepted_draft_tokens": drafted - accepted,
            "inferred_accepted_eog": accepted - (n - passes), "groups": groups}


def audit_cell(cell, attempts, plan, identity):
    row = {**cell, "issues": [], "timing_issues": [], "io_issues": [], "attempts": len(attempts)}
    terminal = [a for a in attempts if "receipt" in a]
    if len(terminal) != 1:
        row["issues"].append(f"Expected one terminal receipt, found {len(terminal)}")
        return row
    a = terminal[0]
    r, g = a["receipt"], a.get("guest", {})
    row.update(receipt_status=r.get("status"), host_start=r.get("host_before", {}).get("utc"),
               host_end=r.get("host_after", {}).get("utc"), host_child_usage=r.get("host_child_usage_delta"),
               failure=g.get("error") or r.get("error"))
    streamed, lookup, width = execution(cell)
    try:
        hashes = {k: a["sha256"].get(k) for k in ("boot.log", "guest.json")}
        demand(None not in hashes.values() and r["attempt"] == a["name"] and r["artifacts_sha256"] == hashes,
               "Receipt or artifact hash mismatch")
        demand(r["identity"] == identity and g["plan_sha256"] == identity["plan_sha256"]
               and r["cell"] == g["cell"] == cell and r["kind"] == g["kind"] == cell["kind"],
               "Mismatched input identity")
        demand(r["status"] == "complete" and r["boot_exit"] == g["measurement_exit"] == 0 and not g.get("error"),
               "Measurement did not finish")
        demand(r["host_model_fadvise"]["ok"] is True, "Host model-cache advisory failed")
        if cell["kind"] == "guest":
            snapshots = [g["guest_before"], g["guest_after"]]
            for snap in snapshots:
                mem = snap["memory_kib"]
                demand(snap["logical_cpus"] == 1 and snap["kernel"] == "6.12.113" and not snap["swap_devices"]
                       and mem["SwapTotal"] == 0 and 7 * 2**20 < mem["MemTotal"] <= 8 * 2**20, "Unexpected UML guest")
            row["guest_boot_id"] = snapshots[0]["kernel_boot_id"]
            demand(row["guest_boot_id"] and row["guest_boot_id"] == snapshots[1]["kernel_boot_id"]
                   and re.search(r"^Kernel command line: .*?\bmem=8192M\b", a["boot_log"], re.M)
                   and re.search(r"^GUEST_PROCESS_EXIT=0\b", a["boot_log"], re.M), "Missing guest boot/exit evidence")
        m, raw = g["measurement"], g["engine_raw"]
        argv = m["engine_argv"]
        shell = r["command"]
        exported = g["command"]
        launcher = shell[shell.index("run-cell") + 1:]
        def option(args, key):
            return args[args.index(key) + 1]
        demand(option(launcher, "--cell") == cell["id"] and option(launcher, "--plan-sha256") == identity["plan_sha256"]
               and option(launcher, "--engine") == argv[0] and option(launcher, "--model") == option(argv, "-m")
               and argv[0] in exported and option(argv, "-m") in exported,
               "Engine or input differs between launcher and native command")
        verify_command(argv, cell, plan)
        expected = plan["prompts"][cell["prompt"]]
        demand(m["message"] == expected["message"] and m["model"] == plan["model"]["filename"]
               and m["mode"] == ("stream" if streamed else "resident") and m["n_predict"] == 64,
               "Model, question or compute mode differs from registration")
        lines = raw["csv"].splitlines()
        cfg = csv_fields(" ".join(l for l in lines if l.startswith("# ") and not l.startswith("# summary ")))
        trailers = [l for l in lines if l.startswith("# summary ")]
        demand(len(trailers) == 1, "Missing or ambiguous native summary")
        summary = csv_fields(trailers[0])
        wanted = {"arch": "deepseek2", "n_expert": "64", "n_expert_used": "6", "n_ctx": "512", "n_ubatch": str(width),
                  "threads": "1", "temp": "0", "chatml": "1", "cache_mb": "0", "drop_cold_frac": "0",
                  "moe_stream": str(int(streamed)), "spec": "ngram" if lookup else "off",
                  "spec_draft_max": "3" if lookup else "0", "ngram_min_match": "3" if lookup else "0",
                  "io_threads": "4" if streamed else "0", "overlap": "0", "prefetch": "0", "route_ahead": "0",
                  "o_direct": "0", "dense_weights": "anon"}
        if plan["settings"].get("dense_trial"):
            wanted.update(audit_dense_mode(cell, exported, raw["stderr"]))
        limits = {k: int(v) for k,v in re.findall(r"^llama_context: (n_batch|n_ubatch)\s*=\s*(\d+)\s*$",
                                                  raw["stderr"], re.M)}
        demand(all(cfg.get(k) == v for k,v in wanted.items()) and int(summary["experts_dropped"]) == 0
               and limits == m["runtime_batch_limits"] == {"n_batch": 512, "n_ubatch": width}
               and m["ubatch"] == width and m["threads"] == 1 and m["context_tokens"] == 512,
               "Raw engine settings or routing do not match the plan")
        if cell["kind"] == "guest":
            varied = {"spec", "spec_draft_max", "ngram_min_match"}
            if plan["settings"].get("onepass"):
                varied.update(("n_ubatch", "moe_stream", "io_threads", "predict_spec_max"))
            if plan["settings"].get("dense_trial"):
                varied.update(("dense_weights", "moe_stream", "io_threads", "predict_spec_max"))
            row["fixed_guest_settings"] = {k: v for k, v in cfg.items() if k not in varied}
            demand(m["max_observed_process_swap_kib_at_token_event"] == m["host_swap_devices"] == 0,
                   "Unexpected guest swap")
        if streamed:
            demand(re.search(r"expert streaming ON\s+n_expert=64 o_direct=0 io_threads=4 cache=0 MiB", raw["stderr"])
                   and m["expert_cache_mib"] == 0 and m["expert_opened_direct_io"] is False,
                   "Unexpected guest reader mode")
        else:
            demand("expert streaming ON" not in raw["stderr"], "Unexpected streaming in ordinary mmap")
        ids, answer, visible = reconstruct(raw, m, 64)
        if plan["settings"].get("resume_kv"):
            audit_prompt_state(row, cell, r, g)
        demand(0 < int(summary["n_prompt"]) == row.get("evaluated_tokens", m["prompt_tokens"]) <= 512 - 64,
               "Rendered prompt length mismatch")
        row.update(prompt_tokens=m["prompt_tokens"], output_ids=ids, output_tokens=len(ids), answer=answer,
                   exact_gold=answer.strip() == expected["expected"], nonempty=bool(answer.strip()), natural_stop=len(ids) < 64,
                   load_s=m["load_s"], prefill_s=m["prefill_s"], decode_tokens_per_s=m["engine_decode_tok_s"],
                   peak_rss_kib=m["peak_process_rss_kib"], process_swap_kib=m["max_observed_process_swap_kib_at_token_event"],
                   process_input_blocks_512b=m["filesystem_input_blocks_512b"])
        demand(number(row["peak_rss_kib"]) and row["peak_rss_kib"] > 0, "Missing process peak RSS")
    except (KeyError, IndexError, ValueError, TypeError, StopIteration) as exc:
        row["issues"].append(str(exc))
        return row
    try:
        row.update(observe_clocks(m, ids, visible))
    except (KeyError, TypeError, ValueError) as exc:
        row["timing_issues"].append(str(exc))
    try:
        row.update(native_counters(raw, m, lines, summary, len(ids), streamed, lookup))
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        row["io_issues"].append(str(exc))
    return row


def pair_reduction(plain, lookup):
    def per_id(r):
        if r["issues"] or r["io_issues"]:
            return None
        return Fraction(r["decode_bytes"], r["output_tokens"])
    return reduction(per_id(plain), per_id(lookup))


def summarize(rows, candidate="ngram", threshold=15, extra_fields=()):
    ref, = (r for r in rows if r["kind"] == "native")
    guests = [r for r in rows if r["kind"] == "guest"]
    for g in guests:
        g["matches_reference_ids"] = g["output_ids"] == ref["output_ids"] if not g["issues"] and not ref["issues"] else None
    pairs, changes = [], []
    for rep in (1, 2):
        p, n = [next(r for r in guests if r["mode"] == mode and r["repeat"] == rep) for mode in ("plain", candidate)]
        delta = pair_reduction(p, n)
        changes.append(delta)
        pairs.append({"repeat": rep, "plain_id": p["id"], candidate + "_id": n["id"], "decode_reduction_percent": as_float(delta)})
    med = median(changes) if None not in changes else None
    arms = {}
    for mode in ["plain", *sorted({r["mode"] for r in guests} - {"plain"})]:
        samples = [r for r in guests if r["mode"] == mode]
        arm = {"run_ids": [r["id"] for r in samples]}
        for field in ("output_tokens","decode_bytes_per_emitted_id","decode_bytes","prefill_bytes","drafted_tokens",
                      "accepted_tokens","unaccepted_draft_tokens","drafted_steps","verify_decodes","first_event_s","first_visible_s","last_visible_s",
                      "process_exit_s","load_s","prefill_s","peak_rss_kib","decode_tokens_per_s") + extra_fields:
            values = [r.get(field) for r in samples]
            arm["median_" + field] = median(values) if all(not r["issues"] for r in samples) and all(number(v) for v in values) else None
        arms[mode] = arm
    return {"pairs": pairs, "median_paired_decode_reduction_percent": as_float(med),
            f"at_least_{threshold}_percent": med >= threshold if med is not None else None,
            f"below_{threshold}_percent": med < threshold if med is not None else None, "arms": arms,
            "all_guest_ids_match_reference": conjunction(r["matches_reference_ids"] for r in guests),
            "all_exact_gold": conjunction(r.get("exact_gold") if not r["issues"] else None for r in rows),
            "all_ended_below_cap": conjunction(r.get("natural_stop") if not r["issues"] else None for r in rows)}


def read_study(plan_path, plan_digest, raw_dir):
    """Audit the shared controls, engine events and guest receipts for paired decode trials."""
    payload = plan_path.read_bytes()
    demand(sha(payload) == plan_digest, "Frozen plan digest mismatch")
    plan = json.loads(payload)
    manifest = json.loads((raw_dir / "manifest.json").read_bytes())
    ident = manifest["identity"]
    order = plan["order"]
    demand(ident["plan_sha256"] == plan_digest and manifest["order"] == order and
           all(ident[k+"_sha256"] == plan[k]["sha256"] for k in ("engine","model")), "Unexpected manifest/identity")
    demand(not ({p.name for p in raw_dir.iterdir() if p.is_dir()} - {c["id"] for c in order}), "Unregistered cell directory")
    records, rows = {}, []
    previous = datetime.fromisoformat(plan["frozen_utc"])
    for cell in order:
        attempts = [read_attempt(p) for p in sorted((raw_dir / cell["id"]).glob("attempt-*")) if p.is_dir()]
        records[cell["id"]] = attempts
        row = audit_cell(cell, attempts, plan, ident)
        rows.append(row)
        if row.get("host_start"):
            start, end = (datetime.fromisoformat(row[key]) for key in ("host_start", "host_end"))
            if start < previous or end < start:
                row["issues"].append("Receipt clocks conflict with the frozen run order")
            previous = max(previous, end)
    boots = Counter(r.get("guest_boot_id") for r in rows if r["kind"] == "guest")
    for r in rows:
        if r.get("guest_boot_id") and boots[r["guest_boot_id"]] != 1:
            r["issues"].append("Guest boot reused")
    settings_seen = {json.dumps(r["fixed_guest_settings"], sort_keys=True) for r in rows
                     if r["kind"] == "guest" and not r["issues"]}
    for r in rows:
        if len(settings_seen) > 1 and r.get("fixed_guest_settings"):
            r["issues"].append("Effective guest settings vary outside the registered treatment")
        r.pop("fixed_guest_settings", None)
    for name in plan["prompts"]:
        subset = [r for r in rows if r["prompt"] == name]
        if len({r["prompt_tokens"] for r in subset if not r["issues"]}) > 1:
            for r in subset:
                r["issues"].append("Rendered input length differs between runs of the same prompt")
    return plan, manifest, rows, records


def analyze(plan_path, plan_digest, raw_dir):
    plan, manifest, rows, records = read_study(plan_path, plan_digest, raw_dir)
    by_prompt = {name: summarize([r for r in rows if r["prompt"] == name]) for name in plan["prompts"]}
    quote, structured = by_prompt["signed_notice"], by_prompt["branch_rota"]
    q, s = [d["median_paired_decode_reduction_percent"] for d in (quote, structured)]
    parity = conjunction(d["all_guest_ids_match_reference"] for d in by_prompt.values())
    endpoints = {"all_eight_guest_ids_match_native": parity, "quote_at_least_15_percent": quote["at_least_15_percent"],
                 "primary": conjunction([quote["at_least_15_percent"], parity]), "structured_below_15_percent": structured["below_15_percent"],
                 "quote_minus_structured_percentage_points": None if q is None or s is None else q - s}
    return {"schema_version": 1, "plan_sha256": plan_digest, "plan": plan, "manifest": manifest,
            "observations": rows, "by_prompt": by_prompt, "registered": endpoints, "raw_attempts": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--plan-sha256", default="5e4e3a47b55a387f998795741b52e7d6b06c4a702d5e75645b16010105fadc63")
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = analyze(args.plan, args.plan_sha256, args.raw_dir)
    with args.out.open("x", encoding="utf-8") as target:
        json.dump(report, target, ensure_ascii=False, indent=2, allow_nan=False)
        target.write("\n")
    print(json.dumps(report["registered"], indent=2))


if __name__ == "__main__":
    main()
