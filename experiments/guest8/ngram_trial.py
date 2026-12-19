#!/usr/bin/env python3
"""Run paired Kimi prompt and decoding trials with native references and fresh guests."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

import length_trial as common

HERE = Path(__file__).resolve().parent
SCRIPT = Path(__file__).resolve()
DEFAULT_PLAN = HERE.parents[1] / "results/kimi-ngram-plan.json"


def check_resume_design(plan):
    """Bind each restart to one earlier save in the same document."""
    docs, cells = plan["documents"], plan["order"]
    dense = plan["settings"].get("dense_trial") is True
    initial_modes = ("save",) if dense else ("plain", "save")
    return_modes = ("load", "mapped", "mmap512") if dense else ("plain", "load")
    expected, sources = set(), {}
    for pair in docs.values():
        prior, reopen = pair["prior"], pair["reopen"]
        expected.update((p, "native", "plain", 0) for p in (prior, reopen))
        expected.update((prior, "guest", mode, 1) for mode in initial_modes)
        expected.update((reopen, "guest", mode, rep) for mode in return_modes for rep in (1, 2))
        sources[reopen] = prior
    if (len(docs) != 2 or len(cells) != len(expected) or len(expected) != (18 if dense else 16)
            or set(plan["prompts"]) != {x[0] for x in expected}
            or len({c["id"] for c in cells}) != len(cells)
            or {(c["prompt"], c["kind"], c["mode"], c["repeat"]) for c in cells} != expected):
        raise ValueError("invalid restart study design")
    saves = {}
    for c in cells:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", c["id"]) or c["ubatch"] != 512:
            raise ValueError("invalid cell or width")
        if c["mode"] == "save":
            saves[c["prompt"]] = c["id"]
        if c["mode"] in ("load", "mapped", "mmap512"):
            if not c.get("source") or c["source"] != saves.get(sources[c["prompt"]]):
                raise ValueError("snapshot must come from this document's prior request")
        elif "source" in c:
            raise ValueError("unexpected snapshot source")


def load_plan(args):
    if common.digest(args.plan) != args.plan_sha256:
        raise ValueError("plan bytes differ from preregistration")
    plan = json.loads(args.plan.read_text())
    settings = {"context": 512, "generate": 64, "threads": 1, "ubatch": 64,
                "io_threads": 4, "cache_mib": 0}
    inplace = plan["settings"].get("inplace") is True
    onepass = plan["settings"].get("onepass") is True
    ranked = plan["settings"].get("ranked") is True
    predictive = plan["settings"].get("predictive") is True
    if predictive:
        if not ranked or onepass or plan["settings"].get("resume_kv"):
            raise ValueError("prediction requires the one-pass ranked cache protocol without KV state")
        settings.update(guest_ram_mib=8192, guest_vcpus=1, swap_devices=0)
    if plan["settings"].get("resume_kv") is True:
        settings.update(ubatch=512, io_threads=4, guest_ram_mib=8192, guest_vcpus=1, swap_devices=0)
        if (any(plan["settings"].get(k) != v for k, v in settings.items()) or
                {"draft", "layer_slots", "inplace", "ranked", "onepass"} & plan["settings"].keys()):
            raise ValueError("unexpected restart settings")
        check_resume_design(plan)
        return plan
    references = ("plain",)
    if onepass:
        del settings["ubatch"]
        settings["ubatches"] = [64, 512]
        references = ("mmap64", "mmap512")
        modes = ("stream64", "stream512", "mmap512")
        if {"draft", "layer_slots", "inplace", "ranked"} & plan["settings"].keys():
            raise ValueError("one-pass prefill excludes prompt lookup and layer caching")
    elif "layer_slots" in plan["settings"] or inplace or ranked:
        if {"draft", "ngram_min_match", "ngram_max_match"} & plan["settings"].keys():
            raise ValueError("the layer cache study excludes prompt lookup")
        settings["layer_slots"] = 2
        if ranked:
            settings.update(ubatch=512, layer_payload_limit_mib=320, prompt_lookup=False,
                            inplace=True, pool_slots=56, pool_bytes=353239040)
            modes = ("ranked", "direct", "jepa") if predictive else ("plain", "inplace", "ranked")
        else:
            modes = ("plain", "layer2", "inplace") if inplace else ("plain", "layer2")
    else:
        settings.update(draft=3, ngram_min_match=3)
        modes = ("plain", "ngram")
    if any(plan["settings"].get(k) != v for k, v in settings.items()):
        raise ValueError("unexpected frozen settings")
    cells = plan["order"]
    expected = {(prompt, "native", mode, 0) for prompt in plan["prompts"] for mode in references}
    repeats = (1,) if predictive else (1, 2)
    expected.update((prompt, "guest", mode, rep) for prompt in plan["prompts"]
                    for mode in modes for rep in repeats)
    if (len(plan["prompts"]) != (3 if predictive else 2) or len(cells) != len(expected) or len({c["id"] for c in cells}) != len(cells)
            or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", c["id"]) for c in cells)
            or {(c["prompt"], c["kind"], c["mode"], c["repeat"]) for c in cells} != expected):
        raise ValueError("unrecognized study design")
    for c in cells:
        if onepass:
            if c.get("ubatch") != (512 if c["mode"].endswith("512") else 64):
                raise ValueError("mode and microbatch disagree")
        elif ranked:
            if c.get("ubatch") != settings["ubatch"]:
                raise ValueError("ranking study requires the same width in all cells")
        elif "ubatch" in c:
            raise ValueError("unexpected microbatch override")
    return plan


def is_streamed(cell):
    return cell["kind"] == "guest" and cell["mode"] != "mmap512"


def measure_command(args, plan, cell, raw, local_hash=None):
    cfg = plan["settings"]
    cmd = [sys.executable, "-B", str(common.MEASURE), str(args.engine), str(args.model),
           "stream" if is_streamed(cell) else "resident", plan["prompts"][cell["prompt"]]["message"],
           "--generate", str(cfg["generate"]), "--threads", str(cfg["threads"]),
           "--ubatch", str(cell["ubatch"] if "ubatch" in cell else cfg["ubatch"]),
           "--raw-dir", str(raw)]
    if is_streamed(cell):
        cmd += ["--buffered", "--cache-mib", str(cfg["cache_mib"])]
        if cfg.get("dense_trial"):
            cmd += ["--dense-weights", "mmap" if cell["mode"] == "mapped" else "anon"]
    if cell["mode"] == "ngram":
        cmd += ["--ngram-draft", str(cfg["draft"])]
    elif cell["mode"] == "save":
        cmd += ["--kv-save", str(args.result.with_suffix(".kv")) if args.on_this_host else "/out/prompt.kv"]
    elif "source" in cell:
        if not args.saved_result:
            raise ValueError("load requires a trusted earlier --saved-result")
        prior = json.loads(args.saved_result.read_bytes())
        saved = next(c for c in plan["order"] if c["id"] == cell["source"])
        if (prior["cell"] != saved or prior["plan_sha256"] != args.plan_sha256 or prior.get("error")
                or prior["measurement_exit"] or prior.get("local_engine_sha256") != local_hash):
            raise ValueError("earlier save differs in prompt, plan, status or local build")
        kv = prior["measurement"]["kv_file"]
        if kv["action"] != "save" or not re.fullmatch("[0-9a-f]{64}", kv["sha256"]):
            raise ValueError("missing private snapshot digest")
        path = args.saved_result.with_suffix(".kv") if args.on_this_host else args.saved_result.with_name("prompt.kv")
        cmd += ["--kv-load", str(path), "--kv-sha256", kv["sha256"]]
    elif cell["mode"] == "layer2":
        cmd.append("--layer2-cache")
    elif cell["mode"] in ("inplace", "ranked", "direct", "jepa"):
        cmd.append("--layer2-inplace")
        if cfg.get("ranked"):
            cmd.append("--layer2-trace")
        if cell["mode"] != "inplace":
            cmd.append("--layer2-" + cell["mode"])
    return cmd


def run_cell(args):
    plan = load_plan(args)
    cell = next(c for c in plan["order"] if c["id"] == args.cell)
    streamed = is_streamed(cell)
    before = common.snapshot()
    item = {"cell": cell, "kind": "local" if args.on_this_host else cell["kind"],
            "plan_sha256": args.plan_sha256, "guest_before": before, "measurement_exit": 1}
    try:
        if args.on_this_host:
            item["local_engine_sha256"] = common.digest(args.engine)
            item["model_verification"] = common.model_identity(args.model, plan["model"], True)
            with args.model.open("rb") as model:
                os.posix_fadvise(model.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            item["local_model_fadvise_ok"] = True
        elif cell["kind"] == "guest" and (before["logical_cpus"] != 1 or before["kernel"] != "6.12.113"
                           or not 7 * 2**20 < before["memory_kib"]["MemTotal"] <= 8 * 2**20
                           or before["memory_kib"]["SwapTotal"] != 0 or before["swap_devices"]):
            raise ValueError("unexpected guest CPU, kernel, memory or swap")
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            cmd = measure_command(args, plan, cell, raw, item.get("local_engine_sha256"))
            item["command"] = cmd
            result = subprocess.run(cmd, capture_output=True, text=True)
            item["measurement_exit"] = result.returncode
            item["measurement_stderr"] = result.stderr
            item["engine_raw"] = {p.suffix[1:]: p.read_text() for p in raw.glob("engine.*")}
            if result.returncode:
                item["measurement_stdout"] = result.stdout
                raise ValueError(f"measure_stream exit {result.returncode}")
            m = json.loads(result.stdout)
        item["measurement"] = m
        speculation = m["speculation"]
        is_ngram = cell["mode"] == "ngram"
        inplace = cell["mode"] in ("inplace", "ranked", "direct", "jepa")
        trace = None
        if inplace and plan["settings"].get("ranked"):
            policy = {"inplace": "first_two", "ranked": "current_only"}.get(cell["mode"], cell["mode"])
            trace = {"policy": policy,
                     "rows": 26 * len(m["output_token_ids"])}
        if (m["runtime_batch_limits"] != {"n_batch": 512, "n_ubatch": cell.get("ubatch", 64)}
                or m["mode"] != ("stream" if streamed else "resident")
                or m["prompt_tokens"] + m["n_predict"] > 512 or m["experts_dropped"] != 0
                or speculation["source"] != ("ngram" if is_ngram else "off")
                or speculation["draft_max"] != (3 if is_ngram else 0)
                or speculation["min_match"] != (3 if is_ngram else 0)
                or ("layer2_cache" in m) != (cell["mode"] == "layer2")
                or ("inplace_cache" in m) != inplace or m.get("retention_trace") != trace
                or set(item["engine_raw"]) != {"stdout", "stderr", "csv"}):
            raise ValueError("native settings or artifacts differ from plan")
        if streamed and (m["expert_opened_direct_io"] is not False or m["expert_cache_mib"] != 0
                         or not isinstance(m["expert_prefill_read_bytes"], int)
                         or len(m["expert_read_bytes_by_output_token"]) != len(m["output_token_ids"])):
            raise ValueError("unexpected expert-reader configuration or missing counters")
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        item["error"] = str(exc)
    item["guest_after"] = common.snapshot()
    common.save(args.result, item)
    return int("error" in item)


def host_command(args, cell, target, saved_dir=None):
    guest = cell["kind"] == "guest"

    def visible(path):
        return str(Path("/host") / path.relative_to(args.share)) if guest else str(path)

    cmd = ["/usr/bin/python3" if guest else sys.executable, "-B", visible(SCRIPT), "run-cell",
           "--plan", visible(args.plan), "--plan-sha256", args.plan_sha256, "--engine", visible(args.engine),
           "--model", visible(args.model), "--cell", cell["id"],
           "--result", "/out/guest.json" if guest else str(target/"guest.json")]
    if "source" in cell:
        source = saved_dir or args.output_dir/cell["source"]/"attempt-01"  # dry run
        cmd += ["--saved-result", visible(source/"guest.json")]
    if guest:
        return [sys.executable, "-B", str(HERE/"guest8.py"), "run", "--build", str(args.build),
                "--share", str(args.share), "--output-dir", str(target), "--", *cmd]
    return cmd


def attempt(args, cell, target, identity, lock):
    cmd = host_command(args, cell, target)
    receipt = {"cell": cell, "kind": cell["kind"], "identity": identity, "attempt": target.name,
               "host_before": common.snapshot(), "command": cmd, "host_io_scope":
               "Host child-process tree including guest boot and shutdown; lower caches are uncontrolled."}
    initial = common.host_usage()
    start = time.perf_counter()
    try:
        if "source" in cell:
            source = args.output_dir/cell["source"]
            saved = next(c for c in json.loads(args.plan.read_bytes())["order"] if c["id"] == cell["source"])
            prior = common.existing_result(sorted(source.glob("attempt-*")), saved, identity)
            if not prior or prior["status"] != "complete":
                raise ValueError("cannot restore without a successful prior save")
            folder = source/prior["attempt"]
            cmd = host_command(args, cell, target, folder)
            receipt["command"] = cmd
            with (folder/"prompt.kv").open("rb") as fp:
                os.posix_fadvise(fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            receipt["host_kv_fadvise"] = {"ok": True}
        with args.model.open("rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        receipt["host_model_fadvise"] = {"ok": True}
        with (target/"boot.log").open("xb") as log:
            with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True, pass_fds=(lock.fileno(),)) as proc:
                try:
                    receipt["boot_exit"] = proc.wait(timeout=args.timeout)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    raise
        exported = json.loads((target/"guest.json").read_text())
        if (receipt["boot_exit"] or exported.get("error") or exported["measurement_exit"]
                or exported["cell"] != cell or exported["kind"] != cell["kind"]
                or exported["plan_sha256"] != args.plan_sha256):
            raise ValueError(f"unsuccessful or mismatched cell: {exported.get('error', receipt['boot_exit'])}")
        receipt["status"] = "complete"
    except (OSError, KeyError, ValueError, subprocess.TimeoutExpired) as exc:
        receipt.update(status="failed", error=str(exc))
    receipt["host_after"] = common.snapshot()
    receipt["host_boot_and_cell_wall_s"] = time.perf_counter() - start
    receipt["host_child_usage_delta"] = {k: v-initial[k] for k,v in common.host_usage().items()}
    receipt["artifacts_sha256"] = {p.name: common.digest(p) for p in (target/"boot.log", target/"guest.json") if p.is_file()}
    common.save(target/"receipt.json", receipt)
    return receipt


def run_host(args):
    plan = load_plan(args)
    for key in ("share", "plan", "engine", "model", "build"):
        setattr(args, key, getattr(args, key).resolve(strict=True))
    args.output_dir = args.output_dir.resolve()
    if not args.output_dir.relative_to(args.share).parts or args.timeout <= 0:
        raise ValueError("expected positive timeout and output beneath the share")
    for path in (args.plan, args.engine, args.model, SCRIPT, common.MEASURE):
        path.relative_to(args.share)
    assets = {"engine": args.engine, "runner": SCRIPT, "measure": common.MEASURE, "helpers": HERE/"length_trial.py",
              "boot_wrapper": HERE/"guest8.py", "kernel": args.build/"kernel/usr/bin/linux.uml",
              "initramfs": args.build/"base.cpio"}
    identity = {k+"_sha256": common.digest(p) for k,p in assets.items()}
    identity.update(plan_sha256=args.plan_sha256, model_sha256=plan["model"]["sha256"])
    if identity["engine_sha256"] != plan["engine"]["sha256"]:
        raise ValueError("engine SHA-256 mismatch")
    verified = common.model_identity(args.model, plan["model"], not args.dry_run)
    cells = plan["order"]
    if args.dry_run:
        for cell in cells:
            print(json.dumps(host_command(args, cell, args.output_dir/cell["id"]/"attempt-01")))
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output_dir/"manifest.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if not args.resume or previous["identity"] != identity or previous["order"] != cells:
                raise ValueError("resume requires the same plan, code, model and engine")
        else:
            if any(p.name != ".lock" for p in args.output_dir.iterdir()):
                raise ValueError("new runs require an empty output directory")
            common.save(manifest, {"utc": common.utc(), "identity": identity, "model_verification": verified, "order": cells})
        failed = False
        for cell in cells:
            base = args.output_dir/cell["id"]
            base.mkdir(exist_ok=True)
            previous = sorted(base.glob("attempt-*"))
            receipt = common.existing_result(previous, cell, identity)
            if not receipt:
                target = base/f"attempt-{len(previous)+1:02d}"
                target.mkdir()
                print(common.utc(), cell["id"], "starting", flush=True)
                receipt = attempt(args, cell, target, identity, lock)
            print(common.utc(), cell["id"], receipt["status"], receipt.get("error", ""), flush=True)
            failed |= receipt["status"] != "complete"
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    host, cell = sub.add_parser("run-host"), sub.add_parser("run-cell")
    for cmd in (host, cell):
        cmd.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
        cmd.add_argument("--plan-sha256", required=True)
        cmd.add_argument("--engine", type=Path, required=True)
        cmd.add_argument("--model", type=Path, required=True)
    for key in ("share", "build", "output-dir"):
        host.add_argument("--"+key, type=Path, required=True)
    host.add_argument("--dry-run", action="store_true")
    host.add_argument("--resume", action="store_true")
    host.add_argument("--timeout", type=int, default=1200)
    cell.add_argument("--cell", required=True)
    cell.add_argument("--result", type=Path, required=True)
    cell.add_argument("--saved-result", type=Path, help="trusted prior save receipt for this restart")
    cell.add_argument("--on-this-host", action="store_true", help="measure locally outside the registered guest design")
    args = parser.parse_args()
    try:
        return run_host(args) if args.action == "run-host" else run_cell(args)
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
