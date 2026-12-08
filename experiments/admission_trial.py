#!/usr/bin/env python3
"""Run a frozen sequence of native Kimi cache-admission comparisons on Linux."""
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

import cache_policy_trial
from cache_policy_trial import write_json as save
from guest8 import length_trial
from guest8.length_trial import digest, host_usage, model_identity, snapshot, utc

HERE = Path(__file__).resolve().parent
MEASURE = HERE / "measure_stream.py"
MODEL_SHA = "74e9aa21a6a6e90d6ff56b7ec311f830a0b6cf88ff7dababacc8f34c867bde1e"


def command(cell, plan, engine, model, folder):
    cfg = plan["settings"]
    cmd = [sys.executable, str(MEASURE), str(engine), str(model), cell["mode"],
           plan["prompts"][cell["prompt"]]["message"], "--ubatch", str(cfg["ubatch"]),
           "--generate", str(cfg["generate"]), "--threads", str(cfg["threads"]),
           "--drop-file-cache", "--raw-dir", str(folder)]
    if cell["mode"] == "stream":
        cmd.extend(["--cache-mib", str(cfg["cache_mib"]), "--cache-policy", cell["policy"]])
    return cmd


def measure(folder, cell, cmd, identity, timeout, lock_fd):
    logfiles = ("measurement.json", "stderr.log", "engine.stdout", "engine.stderr", "engine.csv")
    receipt = {"cell": cell, "command": cmd, "status": "started", "identity": identity,
               "host_before": snapshot(), "cache_advice": {"requested": True, "ok": None,
               "scope": "POSIX_FADV_DONTNEED on GGUF in measure_stream.py, immediately before model process; lower caches uncontrolled"}}
    save(folder / "start.json", receipt)
    usage = host_usage()
    start = time.monotonic()
    env = {k: v for k, v in os.environ.items() if not k.startswith("BMOE_")}
    try:
        with (folder / logfiles[0]).open("xb") as out, (folder / logfiles[1]).open("xb") as err:
            proc = subprocess.Popen(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL, env=env,
                                    pass_fds=(lock_fd,), start_new_session=True)
            try:
                rc = proc.wait(timeout=timeout)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
        receipt["exit_status"] = rc
        if rc:
            raise ValueError(f"measure_stream exited {rc}")
        m = json.loads((folder / logfiles[0]).read_text())
        if not m["requested_drop_model_file_cache"] or m["mode"] != cell["mode"] or m["experts_dropped"] != 0:
            raise ValueError("measurement mode, file advice or expert coverage mismatch")
        receipt["cache_advice"]["ok"] = True
        receipt["status"] = "complete"
    except KeyboardInterrupt:
        receipt.update(status="interrupted", error="interrupted by user or terminal")
        raise
    except (OSError, KeyError, ValueError, subprocess.TimeoutExpired) as exc:
        receipt.update(status="failed", error=str(exc))
    finally:
        receipt["host_after"] = snapshot()
        receipt["wrapper_wall_s"] = time.monotonic() - start
        receipt["host_child_usage_delta"] = {k: v - usage[k] for k, v in host_usage().items()}
        receipt["artifacts_sha256"] = {name: digest(folder / name) for name in logfiles if (folder / name).exists()}
        save(folder / "receipt.json", receipt)
    return receipt


def run(args):
    plan_sha = digest(args.plan)
    if plan_sha != args.plan_sha256:
        raise ValueError("plan differs from preregistered SHA-256")
    plan = json.loads(args.plan.read_text())
    cells = plan["order"]
    if plan["settings"]["expert_io"] != "direct" or plan["settings"]["context"] != 512:
        raise ValueError("this runner exercises direct expert reads and a 512-token context")
    if (len(cells) != 10 or len({c["id"] for c in cells}) != len(cells) or
            any(not re.fullmatch(r"[A-Za-z0-9_-]+", c["id"]) for c in cells)):
        raise ValueError("plan must have 10 unique safe cell IDs")
    engine, model = (p.resolve(strict=True) for p in (args.engine, args.model))
    directory = args.raw_dir.resolve()
    commands = [command(c, plan, engine, model, directory / c["id"] / "attempt-01") for c in cells]
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return 0
    plan_engine_sha = plan["engine"]["sha256"]
    verified = model_identity(model, plan["model"], True)
    ident = {"engine_sha256": digest(engine), "model_sha256": plan["model"]["sha256"], "plan_sha256": plan_sha,
             "io_helper_sha256": digest(Path(length_trial.__file__)), "json_helper_sha256": digest(Path(cache_policy_trial.__file__)),
             "runner_sha256": digest(Path(__file__)), "measure_sha256": digest(MEASURE)}
    if ident["engine_sha256"] != plan_engine_sha or ident["model_sha256"] != MODEL_SHA:
        raise ValueError("engine or model differs from the frozen plan")
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = directory / "manifest.json"
        if manifest.exists():
            prior = json.loads(manifest.read_text())
            if prior["identity"] != ident or prior["order"] != cells:
                raise ValueError("resume requires the same plan, inputs, runner and measurement script")
        else:
            if any(p.name != ".lock" for p in directory.iterdir()):
                raise ValueError("new run requires an empty output directory")
            save(manifest, {"utc": utc(), "plan": plan, "identity": ident, "order": cells,
                            "commands": commands, "hardware": snapshot(), "model_verification": verified})
        failures = 0
        for index, cell in enumerate(cells):
            cell_dir = directory / cell["id"]
            attempts = sorted(cell_dir.glob("attempt-*"))
            folder = attempts[-1] if attempts else cell_dir / "attempt-01"
            if args.retry_interrupted == cell["id"]:
                if not attempts or any((directory / later["id"]).exists() for later in cells[index+1:]):
                    raise ValueError("retry requires an interrupted cell with no later attempts")
                previous = folder / "receipt.json"
                if previous.is_file() and json.loads(previous.read_text())["status"] != "interrupted":
                    raise ValueError("only an externally interrupted attempt can be retried")
                export = folder / "measurement.json"
                if export.exists() and export.stat().st_size:
                    raise ValueError("a measurement export exists; inspect the saved attempt before retry")
                folder = cell_dir / f"attempt-{len(attempts)+1:02d}"
            cmd = command(cell, plan, engine, model, folder)
            if folder.exists():
                receipt_path = folder / "receipt.json"
                if not receipt_path.exists():
                    raise ValueError(f"interrupted cell {cell['id']}; raw files retained and will not be overwritten")
                r = json.loads(receipt_path.read_text())
                if r["cell"] != cell or r["identity"] != ident or r["command"] != cmd:
                    raise ValueError("stored attempt does not match registered command")
                if any(digest(folder / name) != h for name, h in r["artifacts_sha256"].items()):
                    raise ValueError("stored attempt changed")
            else:
                folder.mkdir(parents=True)
                print(utc(), cell["id"], "starting", flush=True)
                r = measure(folder, cell, cmd, ident, args.timeout, lock.fileno())
            print(utc(), cell["id"], r["status"], r.get("error", ""), flush=True)
            failures += r["status"] != "complete"
    return int(bool(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "engine", "model", "raw-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--timeout", type=int, default=1200)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--retry-interrupted", metavar="CELL_ID",
                   help="retain the interrupted attempt and retry it in order after an external interruption")
    args = p.parse_args()
    if args.timeout <= 0:
        p.error("timeout must be positive")
    try:
        return run(args)
    except (ValueError, KeyError, OSError) as exc:
        p.exit(2, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
