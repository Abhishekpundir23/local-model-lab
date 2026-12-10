#!/usr/bin/env python3
"""Run two independent document questions through one persistent Kimi process per cell."""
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


def load_plan(args):
    if common.digest(args.plan) != args.plan_sha256:
        raise ValueError("Plan bytes differ from registration")
    plan = json.loads(args.plan.read_text())
    expected = {(doc, kind, mode, rep) for doc in plan["prompts"]
                for kind, modes, reps in (("guest", ("reset", "reuse"), (1, 2)), ("native", ("reset",), (0,)))
                for mode in modes for rep in reps}
    cells = plan["order"]
    if (len(plan["prompts"]) != 2 or len(cells) != 10 or len({c["id"] for c in cells}) != 10
            or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", c["id"]) for c in cells)
            or {(c["prompt"], c["kind"], c["mode"], c["repeat"]) for c in cells} != expected):
        raise ValueError("Unrecognized study design")
    return plan


def send_request(proc, commands, index, launch, result):
    cmd = commands[index]
    entry = dict(id=index + 1, payload=cmd, first_token_s=None, first_visible_s=None,
                 last_visible_s=None, token_ids=[], answer="", prefix=None, decode_read_bytes=None)
    result["requests"].append(entry)
    data = json.dumps(cmd, ensure_ascii=False) + "\n"
    entry["sent_s"] = time.perf_counter() - launch
    proc.stdin.write(data)
    proc.stdin.flush()
    return entry


def communicate(cmd, requests, csv, report):
    log, swaps = [], []
    env = {k: v for k, v in os.environ.items() if not k.startswith("BMOE_")}
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as err:
        launch = time.perf_counter()
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                              encoding="utf-8", errors="replace", env=env) as proc:
            current = None
            try:
                for line in proc.stdout:
                    elapsed = time.perf_counter() - launch
                    log.append(line)
                    if not line.startswith("BMOE_"):
                        continue
                    event, payload = line.split(" ", 1)
                    value = json.loads(payload)
                    report["arrivals"].append([event, elapsed])
                    if event == "BMOE_ERROR":
                        raise ValueError(f"Engine error: {value}")
                    if event == "BMOE_READY":
                        if current:
                            raise ValueError("Repeated READY")
                        report.update(ready=value, ready_s=elapsed)
                        current = send_request(proc, requests, 0, launch, report)
                        continue
                    if not current:
                        raise ValueError("Unexpected event before READY")
                    delta = elapsed - current["sent_s"]
                    if "id" in value and value["id"] != current["id"]:
                        raise ValueError("Wrong request id")
                    if event == "BMOE_PREFIX":
                        current["prefix"] = value
                    elif event == "BMOE_BYTES":
                        current["decode_read_bytes"] = value["decode_read_bytes"]
                    elif event == "BMOE_PROGRESS":
                        current["token_ids"].append(value["token_id"])
                        if current["first_token_s"] is None:
                            current["first_token_s"] = delta
                        prior = current["answer"]
                        current["answer"] = value["delta_text"] if value.get("reset") else prior + value["delta_text"]
                        if current["answer"] != prior and current["answer"].strip():
                            if current["first_visible_s"] is None:
                                current["first_visible_s"] = delta
                            current["last_visible_s"] = delta
                        try:
                            match = re.search(r"^VmSwap:\s+(\d+) kB", Path(f"/proc/{proc.pid}/status").read_text(), re.M)
                            if match:
                                swaps.append(int(match[1]))
                        except FileNotFoundError:
                            pass
                    elif event == "BMOE_DONE":
                        current.update(summary=value, done_s=delta)
                        if value["cancelled"] or value["tokens"] != len(current["token_ids"]) or value["text"] != current["answer"]:
                            raise ValueError("Incomplete or inconsistent generation")
                        if current["id"] == 1:
                            current = send_request(proc, requests, 1, launch, report)
                        else:
                            proc.stdin.write('{"cmd":"close"}\n')
                            proc.stdin.close()
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
                report.update(exit_status=proc.returncode, wall_process_s=time.perf_counter()-launch,
                              peak_process_rss_kib=usage.ru_maxrss, process_blocks_in_512b=usage.ru_inblock,
                              process_blocks_out_512b=usage.ru_oublock, major_faults=usage.ru_majflt,
                              minor_faults=usage.ru_minflt, sampled_process_swap_kib=max(swaps, default=None))
                if proc.returncode or len(report["requests"]) != 2 or not all("done_s" in r for r in report["requests"]):
                    raise ValueError(f"Session ended incompletely (exit {proc.returncode})")
            finally:
                if proc.returncode is None:
                    proc.kill()
                    proc.wait()
                report["engine_stdout"] = "".join(log)
                err.seek(0)
                report["engine_stderr"] = err.read()
                report["engine_csv"] = csv.read_text() if csv.is_file() else ""


def run_cell(args):
    plan = load_plan(args)
    cell = next(c for c in plan["order"] if c["id"] == args.cell)
    before = common.snapshot()
    streamed = cell["kind"] == "guest"
    m = {"requests": [], "arrivals": []}
    item = {"kind": "local" if args.on_this_host else cell["kind"], "cell": cell, "plan_sha256": args.plan_sha256,
            "guest_before": before, "measurement": m, "measurement_exit": 1}
    try:
        if args.on_this_host:
            item["local_engine_sha256"] = common.digest(args.engine)
            item["model_verification"] = common.model_identity(args.model, plan["model"], True)
            with args.model.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            item["local_model_fadvise_ok"] = True
        if streamed and not args.on_this_host and (before["kernel"] != "6.12.113" or before["logical_cpus"] != 1 or before["swap_devices"]
                         or before["memory_kib"]["SwapTotal"] != 0 or not 7*2**20 < before["memory_kib"]["MemTotal"] <= 8*2**20):
            raise ValueError("Incorrect guest CPU, RAM, swap or kernel")
        requests = [{"cmd": "generate", "id": i+1, "n_predict": 32, "think": True,
                     "clear_kv": i == 0 or cell["mode"] == "reset", "independent": True, "prompt": req["message"]}
                    for i,req in enumerate(plan["prompts"][cell["prompt"]]["requests"])]
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp)/"metrics.csv"
            cmd = [str(args.engine), "--session", "-m", str(args.model), "-c", "512", "--ubatch", "64",
                   "-t", "1", "--chatml", "--temp", "0", "--csv", str(csv)]
            if streamed:
                cmd += ["--moe-stream", "--cache-mb", "0", "--io-threads", "4", "--dense-weights", "anon", "--no-odirect"]
            item.update(command=cmd, stdin_commands=requests+[{"cmd":"close"}])
            communicate(cmd, requests, csv, m)
        stderr = m["engine_stderr"]
        m["runtime_batch_limits"] = {k: int(v) for k,v in re.findall(r"^llama_context: (n_batch|n_ubatch)\s*=\s*(\d+)\s*$",stderr,re.M)}
        stream = re.search(r"expert streaming ON\s+n_expert=(\d+) o_direct=(\d+) io_threads=(\d+) cache=(\d+) MiB", stderr)
        m["stream_config"] = (dict(zip(("experts","direct","io_threads","cache_mib"), map(int, stream.groups()))) if stream else None)
        measured = re.findall(r"^bmoe: expert prefill read_bytes=(\d+)\s*$",stderr,re.M)
        if streamed and len(measured) != 2:
            raise ValueError("Missing per-request prefill bytes")
        for i, r in enumerate(m["requests"]):
            r["prefill_read_bytes"] = int(measured[i]) if streamed else None
            if r["prefix"] is None or r["decode_read_bytes"] is None:
                raise ValueError("Missing independent prefix or byte event")
        item["measurement_exit"] = 0
    except (OSError, ValueError, IndexError, KeyError) as exc:
        item["error"] = str(exc)
    item["guest_after"] = common.snapshot()
    common.save(args.result, item)
    return item["measurement_exit"]


def host_command(args, cell, directory):
    guest = cell["kind"] == "guest"
    def visible(p):
        return str(Path("/host") / p.relative_to(args.share)) if guest else str(p)
    measurement = ["/usr/bin/python3" if guest else sys.executable, "-B", visible(SCRIPT), "run-cell",
                   "--plan", visible(args.plan), "--plan-sha256", args.plan_sha256, "--engine", visible(args.engine),
                   "--model", visible(args.model), "--cell", cell["id"], "--result", "/out/guest.json" if guest else str(directory/"guest.json")]
    if not guest:
        return measurement
    return [sys.executable, "-B", str(HERE/"guest8.py"), "run", "--build", str(args.build),
            "--share", str(args.share), "--output-dir", str(directory), "--", *measurement]


def attempt(args, cell, directory, identity, lock):
    cmd = host_command(args, cell, directory)
    r = dict(kind=cell["kind"], cell=cell, identity=identity, attempt=directory.name, host_before=common.snapshot(), command=cmd,
             host_io_scope="Includes the child process tree, guest boot and shutdown; lower storage caches are uncontrolled.")
    start, initial = time.perf_counter(), common.host_usage()
    try:
        with args.model.open("rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        r["host_model_fadvise"] = {"ok": True}
        with (directory/"boot.log").open("xb") as out:
            with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                  pass_fds=(lock.fileno(),)) as proc:
                try:
                    r["boot_exit"] = proc.wait(timeout=args.timeout)
                except (KeyboardInterrupt, subprocess.TimeoutExpired):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    raise
        item = json.loads((directory/"guest.json").read_text())
        if r["boot_exit"] or item.get("measurement_exit") != 0 or item["cell"] != cell or item["plan_sha256"] != args.plan_sha256:
            raise ValueError(f"Unsuccessful measurement: {item.get('error', r['boot_exit'])}")
        r["status"] = "complete"
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        r.update(status="failed", error=str(exc))
    r["host_after"] = common.snapshot()
    r["host_boot_and_cell_wall_s"] = time.perf_counter() - start
    r["host_child_usage_delta"] = {k: v-initial[k] for k,v in common.host_usage().items()}
    r["artifacts_sha256"] = {p.name: common.digest(p) for p in (directory/"boot.log", directory/"guest.json") if p.is_file()}
    common.save(directory/"receipt.json", r)
    return r


def run_host(args):
    plan = load_plan(args)
    for field in ("plan","share","build","model","engine"):
        setattr(args, field, getattr(args, field).resolve(strict=True))
    args.output_dir = args.output_dir.resolve()
    if not args.output_dir.relative_to(args.share).parts or args.timeout <= 0:
        raise ValueError("Expected positive timeout and output path inside share")
    assets = {"engine": args.engine, "runner": SCRIPT, "helpers": HERE/"length_trial.py", "boot_wrapper": HERE/"guest8.py",
              "kernel": args.build/"kernel/usr/bin/linux.uml", "initramfs": args.build/"base.cpio"}
    for path in (args.model,args.engine,args.plan,SCRIPT):
        path.relative_to(args.share)
    identity = {k+"_sha256": common.digest(p) for k,p in assets.items()}
    identity.update(plan_sha256=args.plan_sha256, model_sha256=plan["model"]["sha256"])
    if identity["engine_sha256"] != plan["engine"]["sha256"]:
        raise ValueError("Engine SHA mismatch")
    verified = common.model_identity(args.model, plan["model"], not args.dry_run)
    if args.dry_run:
        for cell in plan["order"]:
            print(json.dumps(host_command(args, cell, args.output_dir/cell["id"]/"attempt-01")))
        return 0
    args.output_dir.mkdir(exist_ok=True, parents=True)
    with (args.output_dir/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output_dir/"manifest.json"
        if manifest.exists():
            old = json.loads(manifest.read_text())
            if not args.resume or old["identity"] != identity or old["order"] != plan["order"]:
                raise ValueError("Existing directory; resume requires identical inputs")
        else:
            if any(p.name != ".lock" for p in args.output_dir.iterdir()):
                raise ValueError("New runs need an empty output directory")
            common.save(manifest, {"utc": common.utc(), "identity": identity, "order": plan["order"],
                                   "model_verification": verified, "plan": plan})
        failures = []
        for cell in plan["order"]:
            folder = args.output_dir/cell["id"]
            folder.mkdir(exist_ok=True)
            old = sorted(folder.glob("attempt-*"))
            receipt = common.existing_result(old, cell, identity)
            if not receipt:
                dest = folder/f"attempt-{len(old)+1:02d}"
                dest.mkdir()
                print(common.utc(), cell["id"], "starting", flush=True)
                receipt = attempt(args, cell, dest, identity, lock)
            print(common.utc(), cell["id"], receipt["status"],receipt.get("error",""),flush=True)
            if receipt["status"] != "complete":
                failures.append(cell["id"])
    return int(bool(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    host, cell = sub.add_parser("run-host"), sub.add_parser("run-cell")
    for s in (host,cell):
        for field in ("engine","model","plan"):
            s.add_argument("--"+field, type=Path, required=True)
        s.add_argument("--plan-sha256", required=True)
    for field in ("share","build","output-dir"):
        host.add_argument("--"+field, type=Path, required=True)
    host.add_argument("--timeout", type=int, default=1200)
    host.add_argument("--dry-run", action="store_true")
    host.add_argument("--resume", action="store_true")
    cell.add_argument("--on-this-host", action="store_true", help="run a standalone local measurement outside the registered guest design")
    cell.add_argument("--cell", required=True)
    cell.add_argument("--result", required=True, type=Path)
    args = p.parse_args()
    return run_host(args) if args.action == "run-host" else run_cell(args)


if __name__ == "__main__":
    sys.exit(main())
