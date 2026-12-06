#!/usr/bin/env python3
"""Compare two Kimi prefill microbatch sizes using four native references and eight fresh UML guests."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import length_trial as common

HERE = Path(__file__).resolve().parent
SCRIPT = Path(__file__).resolve()
PLAN = HERE.parent.parent / "results/kimi-prefill-batch-plan.json"
FROZEN_SHA256 = "f9da18d71aae450e8db0403e2585d14522bab16b2794eb33bd7d2d8e4f393755"


def load_plan(path):
    if common.digest(path) != FROZEN_SHA256:
        raise ValueError("plan differs from its frozen SHA-256")
    plan = json.loads(path.read_text())
    cfg = plan["settings"]
    if [cfg[k] for k in ("context", "generate", "threads", "io_threads", "cache_mib", "ubatches")] != [512, 40, 1, 4, 0, [16, 64]]:
        raise ValueError("unexpected frozen settings")
    groups = []
    ids = set()
    for kind, repeats in (("native", [0]), ("guest", [1, 2])):
        cells = plan[kind + "_order"]
        expected = {(p, b, r) for p in plan["prompts"] for b in cfg["ubatches"] for r in repeats}
        if len(plan["prompts"]) != 2 or len(cells) != len(expected) or {
                (c["prompt"], c["ubatch"], c["repeat"]) for c in cells} != expected:
            raise ValueError("incomplete or duplicate plan cells")
        for c in cells:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", c["id"]) or c["id"] in ids:
                raise ValueError("invalid or duplicate cell id")
            ids.add(c["id"])
            groups.append((kind, c))
    return plan, groups


def measure_command(args, plan, kind, c):
    cmd = [sys.executable, str(common.MEASURE), str(args.engine), str(args.model),
           "stream" if kind == "guest" else "resident", plan["prompts"][c["prompt"]]["message"],
           "--generate", str(plan["settings"]["generate"]), "--threads", "1", "--ubatch", str(c["ubatch"])]
    if kind == "guest":
        cmd += ["--buffered-experts", "--cache-mib", "0"]
    return cmd


def measure_cell(args):
    plan, groups = load_plan(args.plan)
    kind, cell = next((kind, c) for kind, c in groups if c["id"] == args.cell)
    before = common.snapshot()
    cmd = measure_command(args, plan, kind, cell)
    item = {"kind": kind, "cell": cell, "plan_sha256": FROZEN_SHA256, "guest_before": before, "command": cmd}
    try:
        if kind == "guest" and (before["kernel"] != "6.12.113" or before["logical_cpus"] != 1 or
                not 7 * 1024**2 < before["memory_kib"]["MemTotal"] <= 8 * 1024**2 or before["memory_kib"]["SwapTotal"]):
            raise ValueError("unexpected guest kernel, CPU, RAM or swap")
        result = subprocess.run(cmd, capture_output=True, text=True)
        item.update(measurement_exit=result.returncode, measurement_stderr=result.stderr)
        if result.returncode:
            raise ValueError(f"measure_stream exited {result.returncode}")
        m = json.loads(result.stdout)
        item["measurement"] = m
        if (not m["output_token_ids"] or m["experts_dropped"] or m["threads"] != 1
                or m["prompt_tokens"] + m["n_predict"] > 512 or m["ubatch"] != cell["ubatch"]):
            raise ValueError("measurement/configuration mismatch")
        if m["runtime_batch_limits"] != {"n_batch": 512, "n_ubatch": cell["ubatch"]}:
            raise ValueError("llama_context reported unexpected actual batch limits")
        config = dict(w.split("=", 1) for line in m["engine_config"] for w in line.split() if "=" in w)
        streamed = kind == "guest"
        if any(config.get(k) != v for k, v in {"threads": "1", "n_ctx": "512", "n_ubatch": str(cell["ubatch"]),
                "n_expert_used": "6", "temp": "0", "moe_stream": str(int(streamed)), "chatml": "1"}.items()):
            raise ValueError("engine-reported settings differ from plan")
        if streamed and (m["expert_opened_direct_io"] is not False or m["expert_cache_mib"] != 0 or
                config.get("io_threads") != "4" or config.get("dense_weights") != "anon"):
            raise ValueError("guest streaming path differs from plan")
        if streamed:
            reads = m["expert_read_bytes_by_output_token"]
            if (type(m["expert_prefill_read_bytes"]) is not int or m["expert_prefill_read_bytes"] <= 0 or
                    len(reads) != len(m["output_token_ids"]) or any(type(n) is not int or n < 0 for n in reads) or
                    abs(sum(reads) / 2**20 - m["expert_read_mib_decode"]) > 0.051):
                raise ValueError("prefill or decode expert byte counters missing or inconsistent")
    except (ValueError, OSError, KeyError) as exc:
        item["error"] = str(exc)
    item["guest_after"] = common.snapshot()
    common.save(args.result, item)
    return int("error" in item)


def cell_command(args, kind, c, attempt):
    if kind == "native":
        return [sys.executable, str(SCRIPT), "run-cell", "--plan", str(args.plan), "--engine", str(args.engine),
                "--model", str(args.model), "--cell", c["id"], "--result", str(attempt / "guest.json")]
    def visible(path):
        return str(Path("/host") / path.relative_to(args.share))
    return [sys.executable, str(HERE / "guest8.py"), "run", "--build", str(args.build), "--share", str(args.share),
            "--output-dir", str(attempt), "--", "/usr/bin/python3", visible(SCRIPT), "run-cell",
            "--plan", visible(args.plan), "--model", visible(args.model), "--engine", visible(args.engine),
            "--cell", c["id"], "--result", "/out/guest.json"]


def attempt_cell(args, kind, c, directory, identity, lock_fd):
    cmd = cell_command(args, kind, c, directory)
    info = {"kind": kind, "cell": c, "identity": identity, "attempt": directory.name, "host_before": common.snapshot(),
            "command": cmd, "host_io_scope": "Child-process tree including the wrapper and any guest boot. "
            "The model-file advisory cannot guarantee eviction from lower storage caches."}
    usage = common.host_usage()
    start = time.perf_counter()
    try:
        try:
            with args.model.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            info["host_model_fadvise"] = {"ok": True, "error": None}
        except OSError as exc:
            info["host_model_fadvise"] = {"ok": False, "error": str(exc)}
            raise
        with (directory / "boot.log").open("xb") as log:
            with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  pass_fds=(lock_fd,), start_new_session=True) as proc:
                try:
                    info["boot_exit"] = proc.wait(timeout=args.timeout)
                except (KeyboardInterrupt, subprocess.TimeoutExpired):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    raise
        item = json.loads((directory / "guest.json").read_text())
        if info["boot_exit"] or item.get("error") or item["cell"] != c or item["kind"] != kind or item["plan_sha256"] != FROZEN_SHA256:
            raise ValueError(f"cell exit {info['boot_exit']}: {item.get('error', 'unexpected identity')}")
        info["status"] = "complete"
    except (ValueError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
        info.update(status="failed", error=str(exc))
    info["host_after"] = common.snapshot()
    info["host_boot_and_cell_wall_s"] = time.perf_counter() - start
    info["host_child_usage_delta"] = {k: v - usage[k] for k, v in common.host_usage().items()}
    info["artifacts_sha256"] = {p.name: common.digest(p) for p in (directory/"guest.json", directory/"boot.log") if p.exists()}
    common.save(directory / "receipt.json", info)
    return info


def run_host(args):
    plan, groups = load_plan(args.plan)
    for key in ("share", "plan", "build", "engine", "model"):
        setattr(args, key, getattr(args, key).resolve(strict=True))
    args.output_dir = args.output_dir.resolve()
    if not args.output_dir.relative_to(args.share).parts or args.timeout <= 0:
        raise ValueError("output must be a subdirectory of --share and timeout must be positive")
    for path in (SCRIPT, args.engine, args.model, args.plan):
        path.relative_to(args.share)
    assets = {"engine": args.engine, "measure": common.MEASURE, "runner": SCRIPT,
              "helpers": HERE/"length_trial.py", "boot_wrapper": HERE/"guest8.py",
              "kernel": args.build/"kernel/usr/bin/linux.uml", "initramfs": args.build/"base.cpio"}
    identity = {k+"_sha256": common.digest(path) for k,path in assets.items()}
    if identity["engine_sha256"] != plan["engine"]["sha256"]:
        raise ValueError("engine SHA-256 mismatch")
    verified = common.model_identity(args.model, plan["model"], not args.dry_run)
    identity.update(plan_sha256=FROZEN_SHA256, model_sha256=plan["model"]["sha256"])
    if args.dry_run:
        print("Twelve planned launch commands; model:", verified)
        for kind,cell in groups:
            print(json.dumps(cell_command(args,kind,cell,args.output_dir/cell["id"]/"attempt-01")))
        return 0
    args.output_dir.mkdir(exist_ok=True, parents=True)
    with (args.output_dir/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output_dir/"manifest.json"
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())["identity"] != identity:
                raise ValueError("existing trial; --resume requires identical program, model and plan hashes")
        else:
            if any(p.name != ".lock" for p in args.output_dir.iterdir()):
                raise ValueError("existing files in new trial directory")
            common.save(manifest, {"utc": common.utc(), "identity": identity, "model_verification": verified,
                "native_order": plan["native_order"], "guest_order": plan["guest_order"], "order": [c for _,c in groups]})
        failures = 0
        for kind, cell in groups:
            folder = args.output_dir / cell["id"]
            folder.mkdir(exist_ok=True)
            attempts = sorted(folder.glob("attempt-*"))
            receipt = common.existing_result(attempts, cell, identity)
            if not receipt:
                directory = folder / f"attempt-{len(attempts)+1:02d}"
                directory.mkdir()
                print(common.utc(), kind, cell["id"], directory.name, flush=True)
                receipt = attempt_cell(args, kind, cell, directory, identity, lock.fileno())
            print(cell["id"], receipt["status"], receipt.get("error",""), flush=True)
            failures += receipt["status"] != "complete"
    return int(bool(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    host = cmd.add_parser("run-host")
    guest = cmd.add_parser("run-cell")
    for s in (host,guest):
        s.add_argument("--plan", type=Path, default=PLAN)
        s.add_argument("--model", type=Path, required=True)
        s.add_argument("--engine", type=Path, required=True)
    host.add_argument("--share", type=Path, required=True)
    host.add_argument("--build", type=Path, required=True)
    host.add_argument("--output-dir", type=Path, required=True)
    host.add_argument("--timeout", type=int, default=1200)
    host.add_argument("--dry-run", action="store_true")
    host.add_argument("--resume", action="store_true")
    guest.add_argument("--cell", required=True)
    guest.add_argument("--result", type=Path, required=True)
    args = p.parse_args()
    try:
        return run_host(args) if args.action == "run-host" else measure_cell(args)
    except (OSError, KeyError, ValueError, StopIteration) as exc:
        p.exit(2, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
