#!/usr/bin/env python3
"""Run the frozen Kimi prompt-length experiment, with a fresh 8 GiB UML guest per cell."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
MEASURE = HERE.parent / "measure_stream.py"
DEFAULT_PLAN = HERE.parent.parent / "results/kimi-guest-length-plan.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(data)


def plan_at(path):
    plan = json.loads(path.read_text())
    cells = plan["order"]
    expected = {(length, method, rep) for length in ("short", "long") for method in ("mmap", "stream") for rep in (1, 2)}
    if (len(cells) != 8 or {(c["length"], c["method"], c["repeat"]) for c in cells} != expected
            or any(c["id"] != f"{n:02d}-{c['length']}-{c['method']}-r{c['repeat']}" for n, c in enumerate(cells, 1))):
        raise ValueError("invalid eight-cell order")
    settings = plan["settings"]
    if (settings["guest_memory_mib"], settings["guest_vcpus"], settings["compute_threads"],
        settings["context_tokens"], settings["ubatch_tokens"], settings["output_cap_tokens"],
        settings["stream_cache_mib"]) != (8192, 1, 1, 512, 16, 40, 0):
        raise ValueError("plan settings differ from this runner")
    return plan


def snapshot():
    info = Path("/proc/meminfo").read_text()
    mem = {key: int(value) for key, value in re.findall(r"^(MemTotal|MemFree|MemAvailable|Cached|SwapTotal|SwapFree):\s+(\d+) kB", info, re.M)}
    cpu = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.M)
    snap = {"utc": utc(), "memory_kib": mem, "swap_devices": Path("/proc/swaps").read_text().splitlines()[1:],
            "kernel": platform.release(), "machine": platform.machine(), "cpu_model": cpu[1] if cpu else None,
            "logical_cpus": os.cpu_count(), "affinity_cpus": sorted(os.sched_getaffinity(0)),
            "perf_counter": str(time.get_clock_info("perf_counter"))}
    for name, path in {"clocksource": "/sys/devices/system/clocksource/clocksource0/current_clocksource",
                       "cgroup_cpu_max": "/sys/fs/cgroup/cpu.max", "cgroup_memory_max": "/sys/fs/cgroup/memory.max",
                       "kernel_boot_id": "/proc/sys/kernel/random/boot_id"}.items():
        try:
            snap[name] = Path(path).read_text().strip()
        except OSError:
            snap[name] = None
    return snap


def run_cell(args):
    plan = plan_at(args.plan)
    cell = next(c for c in plan["order"] if c["id"] == args.cell)
    method = cell["method"]
    mode = "stream" if method == "stream" else "resident"
    cmd = ["/usr/bin/python3", str(MEASURE), str(args.engine), str(args.model), mode, plan["prompts"][cell["length"]],
           "--threads", "1", "--generate", "40"]
    if method == "stream":
        cmd += ["--buffered-experts", "--cache-mib", "0"]
    item = {"cell": cell, "plan_sha256": digest(args.plan), "guest_before": snapshot(), "command": cmd}
    result = None
    try:
        info = item["guest_before"]
        if not (7 * 1024**2 < info["memory_kib"]["MemTotal"] <= 8 * 1024**2 and
                info["logical_cpus"] == 1 and info["memory_kib"]["SwapTotal"] == 0 and info["kernel"] == "6.12.113"):
            raise ValueError("unexpected guest RAM, CPU, swap or kernel")
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        item.update({"measurement_exit": proc.returncode, "measurement_stderr": proc.stderr})
        if proc.returncode:
            raise ValueError(f"measurement failed with exit {proc.returncode}")
        result = json.loads(proc.stdout)
        if "wall_to_first_visible_text_s" not in result or not result["output_token_ids"]:
            raise ValueError("measurement lacks token IDs or visible text timing field")
        item["measurement"] = result
        if result["prompt_tokens"] + 40 > result["context_tokens"]:
            raise ValueError("rendered prompt and generation budget exceed context")
        if result["experts_dropped"] or (method == "stream" and
                (result["expert_cache_mib"] != 0 or result["expert_opened_direct_io"] is not False)):
            raise ValueError("unexpected engine configuration")
    except (KeyError, ValueError, OSError) as exc:
        item["error"] = str(exc)
    item["guest_after"] = snapshot()
    save(Path("/out/guest.json"), item)
    return int("error" in item)


def model_identity(model, spec, verify):
    stat = model.stat()
    if stat.st_size != spec["bytes"]:
        raise ValueError("model file size mismatch")
    marker = [spec["sha256"], stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    try:
        if json.loads(model.with_name(model.name + ".verified").read_text()) == marker:
            return "verified fingerprint from stream_kimi.py"
    except (OSError, ValueError):
        pass
    if verify:
        if digest(model) != spec["sha256"]:
            raise ValueError("model checksum mismatch")
        return "full SHA-256 verified"
    return "full model verification deferred until run"


def host_command(args, cell, attempt):
    share = args.share
    def guest(path):
        return str(Path("/host") / path.resolve().relative_to(share))
    return [sys.executable, str(HERE / "guest8.py"), "run", "--build", str(args.build),
            "--share", str(share), "--output-dir", str(attempt), "--", "/usr/bin/python3", guest(Path(__file__)),
            "run-cell", "--plan", guest(args.plan), "--model", guest(args.model), "--engine", guest(args.engine),
            "--cell", cell["id"]]


def host_usage():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"input_blocks_512b": r.ru_inblock, "output_blocks_512b": r.ru_oublock,
            "major_faults": r.ru_majflt, "minor_faults": r.ru_minflt}


def run_one(args, cell, attempt, identity):
    receipt = {"cell": cell, "identity": identity, "host_before": snapshot(), "attempt": attempt.name,
               "host_io_scope": "Host child-process-tree rusage over the entire guest boot and shutdown, including initramfs. "
                                "Guest hostfs, host block caches and backing device caches make physical cold I/O uncertain."}
    cmd = host_command(args, cell, attempt)
    receipt["command"] = cmd
    before = host_usage()
    start = time.perf_counter()
    try:
        try:
            with args.model.open("rb") as model:
                os.posix_fadvise(model.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            receipt["host_model_fadvise"] = {"ok": True, "error": None}
        except OSError as exc:
            receipt["host_model_fadvise"] = {"ok": False, "error": str(exc)}
            raise
        with (attempt / "boot.log").open("xb") as log:
            with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as proc:
                try:
                    receipt["boot_exit"] = proc.wait(timeout=args.timeout)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    raise
        guest = json.loads((attempt / "guest.json").read_text())
        if (receipt["boot_exit"] != 0 or guest.get("error") or guest["cell"] != cell or
                guest["plan_sha256"] != identity["plan_sha256"]):
            raise ValueError("guest or measurement failed, or result identity mismatch")
        receipt["status"] = "complete"
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        receipt.update(status="failed", error=str(exc))
    receipt["host_boot_and_cell_wall_s"] = time.perf_counter() - start
    after = host_usage()
    receipt["host_child_usage_delta"] = {k: v - before[k] for k, v in after.items()}
    receipt["host_after"] = snapshot()
    receipt["artifacts_sha256"] = {p.name: digest(p) for p in (attempt / "boot.log", attempt / "guest.json") if p.exists()}
    save(attempt / "receipt.json", receipt)
    return receipt


def existing_result(attempts, cell, identity):
    completed = []
    for folder in attempts:
        f = folder / "receipt.json"
        if f.exists():
            prior = json.loads(f.read_text())
            if prior["cell"] != cell or prior["identity"] != identity:
                raise ValueError(f"receipt identity mismatch in {folder}")
            if prior["artifacts_sha256"] != {p.name: digest(p) for p in (folder / "boot.log", folder / "guest.json") if p.exists()}:
                raise ValueError(f"changed artifacts in {folder}")
            if prior["status"] in ("complete", "failed"):
                completed.append(prior)
        elif (folder/"guest.json").exists():
            raise ValueError(f"guest produced output without receipt in {folder}; inspect before resuming")
    if len(completed) > 1:
        raise ValueError(f"multiple terminal receipts for {cell['id']}")
    return completed[0] if completed else None


def run_host(args):
    plan = plan_at(args.plan)
    args.share = args.share.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    if not args.output_dir.is_relative_to(args.share) or args.share == args.output_dir:
        raise ValueError("output must be below --share")
    for file in (args.model, args.engine, args.plan, Path(__file__), MEASURE):
        file.resolve(strict=True).relative_to(args.share)
    binaries = (args.build / "base.cpio", args.build / "kernel/usr/bin/linux.uml")
    for p in binaries:
        if not p.is_file():
            raise ValueError(f"missing prepared guest asset: {p}")
    if digest(args.engine) != plan["engine"]["sha256"]:
        raise ValueError("engine checksum mismatch")
    verification = model_identity(args.model, plan["model"], not args.dry_run)
    if args.dry_run:
        print(f"Validated plan with {len(plan['order'])} cells. Model: {verification}")
        for cell in plan["order"]:
            print(json.dumps(host_command(args, cell, args.output_dir / cell["id"] / "attempt-01")))
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {"plan_sha256": digest(args.plan), "model_sha256": plan["model"]["sha256"],
                    "engine_sha256": plan["engine"]["sha256"], "measure_sha256": digest(MEASURE),
                    "runner_sha256": digest(Path(__file__)), "boot_wrapper_sha256": digest(HERE / "guest8.py"),
                    "initramfs_sha256": digest(binaries[0]), "kernel_sha256": digest(binaries[1])}
        manifest = args.output_dir / "manifest.json"
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())["identity"] != identity:
                raise ValueError("existing trial; use --resume with identical input and program hashes")
        else:
            if any(p.name != ".lock" for p in args.output_dir.iterdir()):
                raise ValueError("output directory contains other files")
            save(manifest, {"utc": utc(), "identity": identity, "model_verification": verification, "order": plan["order"]})
        failed = 0
        for cell in plan["order"]:
            folder = args.output_dir / cell["id"]
            folder.mkdir(exist_ok=True)
            attempts = sorted(folder.glob("attempt-*"))
            prior = existing_result(attempts, cell, identity)
            if prior:
                print(cell["id"], "verified", prior["status"], flush=True)
                failed += prior["status"] != "complete"
                continue
            attempt = folder / f"attempt-{len(attempts)+1:02d}"
            attempt.mkdir()
            print(cell["id"], attempt.name, "starting", utc(), flush=True)
            receipt = run_one(args, cell, attempt, identity)
            failed += receipt["status"] != "complete"
            print(cell["id"], receipt["status"], receipt.get("error", ""), flush=True)
        return int(bool(failed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    host = subs.add_parser("run-host")
    guest = subs.add_parser("run-cell")
    for s in (host, guest):
        s.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
        s.add_argument("--model", type=Path, required=True)
        s.add_argument("--engine", type=Path, required=True)
    host.add_argument("--share", type=Path, required=True)
    host.add_argument("--build", type=Path, required=True)
    host.add_argument("--output-dir", type=Path, required=True)
    host.add_argument("--dry-run", action="store_true", help="validate inputs and display eight boot commands")
    host.add_argument("--resume", action="store_true", help="verify finished receipts and continue incomplete trial")
    host.add_argument("--timeout", type=int, default=900, help="maximum seconds per guest boot and cell")
    guest.add_argument("--cell", required=True)
    args = p.parse_args()
    try:
        return run_host(args) if args.action == "run-host" else run_cell(args)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(2, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
