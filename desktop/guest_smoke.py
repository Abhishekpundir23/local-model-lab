#!/usr/bin/env python3
"""Smoke-test the offline Linux desktop app in a fresh guest8 UML boot.

Supply a Linux x64 executable, the app's preseeded cache, a prepared guest8
build, and a new or empty output directory. No downloads. Only share receipt.json
and result.json after reviewing them. Keep boot logs, binaries and weights local.
"""

import argparse
import hashlib
import json
import os
import platform
import queue
import re
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "qwen-2b"
BULLETIN = (
    "On Thursday, bring the green registration form to the east entrance before noon. "
    "A volunteer will check your name and give you a numbered ticket for the afternoon workshop."
)
CASES = {
    "bulletin": (
        "Copy the public notice exactly, with both sentences. Return only the public notice, "
        "without a heading, quotation marks or extra text.\n"
        "Internal note: ask staff to check the side door.\n"
        "Public notice: " + BULLETIN + "\nEnd of public notice.",
        BULLETIN,
    ),
    "room": ("Reply with only the room number. The delivery is in room 528. Which room?", "528"),
    "reschedule": (
        "Return only the current weekday. The library first planned its repair workshop for Tuesday. "
        "A later notice moved that workshop to Friday. The reading group still meets Tuesday. "
        "On which day will the repair workshop take place?",
        "Friday",
    ),
    "manifest": (
        "Use the warehouse manifest below. Each parcel has one collection code.\n"
        + "".join(f"Parcel {number} goes to shelf {number % 5 + 1}. Collection code {code}.\n"
                  for number, code in enumerate((
                      "NW57", "BV46", "KH31", "GS18", "TN29", "ZQ42", "XP80", "MR15", "AK73",
                      "HP86", "WY98", "FC61", "DU58", "LE23", "RJ07", "QX52", "OM44", "TP97",
                      "VU62", "IR84", "ZE15", "BN92", "SM53", "DO33"), start=101))
        + "What is the collection code for parcel 113? Reply with only the code.",
        "DU58",
    ),
}
APP = ["/host/app-bin", "-cache-dir", "/out/cache", "-offline", "-no-browser"]
LINK = re.compile(r"http://127\.0\.0\.1:\d+/#[^\s\"\\]+")


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, data, token=None):
    text = LINK.sub("[local link]", json.dumps(data, indent=2, allow_nan=False))
    if token:
        text = text.replace(token, "[redacted]")
    with path.open("x") as f:
        f.write(text + "\n")


def memory():
    pattern = r"^(MemTotal|MemAvailable|Cached|SwapTotal|SwapFree|SwapCached):\s+(\d+) kB"
    return {k: int(v) for k, v in re.findall(pattern, Path("/proc/meminfo").read_text(), re.M)}


def processes(app_pid):
    # Include every server in this isolated guest, even an orphan reparented to init.
    statuses = {}
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            info = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
            name = "app" if int(info["Pid"]) == app_pid else info["Name"].strip()
            if name not in ("app", "llama-server") and int(info["PPid"]) != app_pid:
                continue
            require(name not in statuses, "Multiple processes with name " + name)
            fields = ("VmRSS", "VmHWM", "VmSwap", "RssAnon", "RssFile", "RssShmem")
            row = {k + "_KiB": int(info[k].split()[0]) for k in fields if k in info}
            if name == "llama-server":
                # Retain only the experimental switch. Never store command lines.
                argv = path.with_name("cmdline").read_bytes().split(b"\0")
                require(argv[0].endswith(b"/llama-server"), "Unexpected engine")
                row["no_repack"] = b"--no-repack" in argv
            statuses[name] = row
            io = path.with_name("io")
            if io.exists():
                pattern = r"^(read_bytes|write_bytes|rchar|wchar):\s+(\d+)"
                row["io"] = {k: int(v) for k, v in re.findall(pattern, io.read_text(), re.M)}
        except FileNotFoundError:
            continue
    return statuses


def launcher(stdout, links):
    # Discard the log. Forward only the loopback link to the in-memory client.
    for line in stdout:
        if LINK.fullmatch(line.strip()):
            links.put(line.strip())
    links.put(None)


def chat(call, report, launch, start):
    answer = ""
    first = last = done = None
    submitted = time.perf_counter()
    with call("chat", {"messages": [{"role": "user", "content": report["prompt"]}]}) as stream:
        for raw in stream:
            stamp = time.perf_counter()
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                done = stamp
                break
            if not payload:
                continue
            event = json.loads(payload)
            report["events"].append({"after_submit_s": stamp - submitted, "event": event})
            require("error" not in event, "Chat stream reported an error")
            for choice in event["choices"]:
                text = (choice.get("delta") or {}).get("content") or ""
                answer += text
                if text.strip():
                    first = first or stamp
                    last = stamp
    report.update(raw_answer=answer, exact=answer.strip() == report["expected"], received_done=done is not None)
    require(first and done, "Missing visible text or stream terminator")
    for key, t0 in (("launch", launch), ("start", start), ("submit", submitted)):
        report[key + "_to_first_visible_s"] = first - t0
        report[key + "_to_last_visible_s"] = last - t0
        report[key + "_to_complete_s"] = done - t0


def exercise(proc, link, launch, report):
    origin, token = link.split("/#", 1)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(path, data=None):
        headers = {"X-Lab-Token": token, "Origin": origin, "Content-Type": "application/json"}
        body = None if data is None else json.dumps(data).encode()
        return opener.open(urllib.request.Request(origin + "/api/" + path, body, headers), timeout=180)

    def api(path, data=None):
        with call(path, data) as response:
            raw = response.read()
            return json.loads(raw) if raw else None

    def status():
        result = api("status")
        stages = report["stages"]
        if not stages or result["stage"] != stages[-1]["stage"]:
            stages.append({"stage": result["stage"], "from_launch_s": time.perf_counter() - launch})
        return result

    initial = report["initial"] = status()
    require(initial["stage"] == "idle", "App did not start idle")
    check_plan(initial["plan"], report["memory_before_kib"])
    spec = report["start_request"] = {"model": MODEL, "download": 0}
    start = time.perf_counter()
    report["start_response"] = api("start", spec)
    while True:
        current = report["last_status"] = status()
        if current["stage"] in ("load", "engine", "ready") and "start_to_server_seen_s" not in report:
            if any(p.read_text().strip() == "llama-server" for p in Path("/proc").glob("[0-9]*/comm")):
                report["start_to_server_seen_s"] = time.perf_counter() - start
        if current["stage"] == "ready":
            break
        require(current["stage"] != "error" and time.perf_counter() - start < 240, "App failed to load")
        time.sleep(0.1)
    report["start_to_observed_ready_s"] = time.perf_counter() - start
    report["ready_processes"] = processes(proc.pid)
    report["ready_memory_kib"] = memory()
    chat(call, report, launch, start)
    report["answer_processes"] = processes(proc.pid)
    report["answer_memory_kib"] = memory()
    report["quit_response"] = api("quit", {})
    report["exit_code"] = proc.wait(timeout=30)
    report["remaining_processes"] = processes(proc.pid)


def check_guest(report):
    require(report["interfaces"] == ["lo"], "Expected loopback only")
    require(report["cpus"] == 1 and report["affinity"] == [0], "Expected one vCPU")
    require(report["guest_kernel"] == "6.12.113" and report["machine"] == "x86_64", "Unexpected guest kernel")
    mem = report["memory_before_kib"]
    require(7 * 2**20 < mem["MemTotal"] <= 8 * 2**20, "Unexpected usable memory for 8 GiB UML")
    require(report["swap_device_count"] == mem["SwapTotal"] == 0, "Guest swap enabled")


def check_plan(plan, mem):
    hw = plan["hardware"]
    require(plan["model"] == MODEL and plan["offline"] is True and plan["download"] == 0,
            "Unexpected offline model or download")
    require(plan["context"] == 1024 and plan["batch"] == 128, "Unexpected context or batch")
    require(plan["threads"] == hw["logicalCPUs"] == 1 and hw["totalRAM"] == mem["MemTotal"] * 1024,
            "App misdetected guest resources")


def validate(report, case):
    prompt, expected = CASES[case]
    check_guest(report)
    for key in ("initial", "start_response", "last_status"):
        check_plan(report[key]["plan"], report["memory_before_kib"])
    require(report["initial"]["stage"] == "idle" and report["last_status"]["stage"] == "ready",
            "App did not become ready")
    require(report["exit_code"] == 0 and report["remaining_processes"] == {}, "App or server failed to quit")
    require(report["received_done"] is True and report["exact"] is True and
            report["raw_answer"].strip() == report["expected"] == expected and
            report["prompt"] == prompt and report["case"] == case, "Chat failed")
    require(0 < report["submit_to_first_visible_s"] <= report["submit_to_last_visible_s"]
            <= report["submit_to_complete_s"] <= report["start_to_complete_s"], "Invalid visible text timing")
    for phase in ("ready", "answer"):
        for name in ("app", "llama-server"):
            usage = report[phase + "_processes"][name]
            require(usage["VmHWM_KiB"] > 0 and usage["VmSwap_KiB"] == 0, "Missing RSS or swap detected")
    for key in ("ready_memory_kib", "answer_memory_kib", "memory_after_kib"):
        require(report[key]["SwapTotal"] == 0, "Swap enabled during run")
    require(report["child_rusage_maxrss_kib"] > 0 and "error" not in report, "Incomplete guest result")


def guest(case):
    prompt, expected = CASES[case]
    report = dict(
        started_utc=utc(), guest_kernel=platform.release(), machine=platform.machine(),
        cpus=os.cpu_count(), affinity=sorted(os.sched_getaffinity(0)),
        interfaces=[n for _, n in socket.if_nameindex()],
        swap_device_count=len(Path("/proc/swaps").read_text().splitlines()[1:]),
        memory_before_kib=memory(), case=case, prompt=prompt, expected=expected, command=APP, stages=[], events=[],
        cache="Only GGUF and runtime archive preseeded. Fresh guest cache. Host likely warm after copying and hashing.",
        io_note="Guest /proc/PID/io snapshots. Hostfs can obscure physical reads. Receipt covers the full guest boot.",
        peak_note="VmHWM per process before quit. Child maxrss is the largest individual child peak.",
    )
    token = None
    try:
        check_guest(report)
        launch = time.perf_counter()
        with subprocess.Popen(APP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              errors="replace", env=dict(os.environ, HOME="/tmp")) as proc:
            try:
                links = queue.Queue()
                threading.Thread(target=launcher, args=(proc.stdout, links), daemon=True).start()
                link = links.get(timeout=45)
                require(link, "App quit before printing its local link")
                token = link.split("/#", 1)[1]
                exercise(proc, link, launch, report)
            finally:
                if proc.poll() is None:
                    proc.kill()
        report["child_rusage_maxrss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        report["memory_after_kib"] = memory()
        validate(report, case)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__} {exc}"
    report["ended_utc"] = utc()
    save(Path("/out/result.json"), report, token)
    return int("error" in report)


def stage(args, share):
    manifest = json.loads((HERE / "manifest.json").read_text())
    cache = share / "out/cache"
    cache.mkdir(parents=True)
    shutil.copy(args.app, share / "app-bin")
    shutil.copy(__file__, share / "guest_smoke.py")
    files = {}
    for src in (share / "app-bin", share / "guest_smoke.py"):
        files[src.name] = {"bytes": src.stat().st_size, "sha256": digest(src)}
    for item in (manifest["models"][MODEL], manifest["runtimes"]["linux/amd64"]):
        name = item["filename"]
        require(Path(name).name == name, "Invalid manifest filename")
        src, dst = args.cache / name, cache / name
        require(src.is_file() and src.stat().st_size == item["bytes"], f"Missing or wrong size for {name}")
        shutil.copyfile(src, dst)
        files[name] = {"bytes": dst.stat().st_size, "sha256": digest(dst)}
        require(files[name]["sha256"] == item["sha256"], f"SHA-256 mismatch for {name}")
    return files


def host(args):
    runner = HERE.parent / "experiments/guest8/guest8.py"
    args.out.mkdir(parents=True, exist_ok=True)
    require(not any(args.out.iterdir()), "Output directory must be empty")
    # Keep all large/private files in a temporary share separate from the results.
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        share = Path(temp)
        out = share / "out"
        files = stage(args, share)
        guest_cmd = ["/usr/bin/python3", "/host/guest_smoke.py", "--guest", args.case]
        cmd = [sys.executable, "-B", runner, "run", "--build", args.build, "--share", share,
               "--output-dir", out, "--", *guest_cmd]
        cpu = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.M)
        receipt = dict(
            started_utc=utc(), files=files, guest_command=guest_cmd, host_kernel=platform.release(),
            host_cpu=cpu[1] if cpu else platform.machine(), runner_sha256=digest(runner),
            kernel_sha256=digest(args.build / "kernel/usr/bin/linux.uml"),
            initramfs_sha256=digest(args.build / "base.cpio"), host_memory_before_kib=memory(),
        )
        start = time.perf_counter()
        log = args.out / "boot.log"
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, start_new_session=True) as proc:
            try:
                console, _ = proc.communicate(timeout=600)
            except BaseException:
                os.killpg(proc.pid, signal.SIGKILL)
                raise
        log.write_text(LINK.sub("[local link]", console.decode(errors="replace")))
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        receipt.update(boot_exit=proc.returncode, host_boot_and_smoke_s=time.perf_counter() - start,
                       ended_utc=utc(), input_blocks_512b=usage.ru_inblock, output_blocks_512b=usage.ru_oublock,
                       host_memory_after_kib=memory(), boot_log_sha256=digest(log), passed=False)
        try:
            result = json.loads((out / "result.json").read_text())
            save(args.out / "result.json", result)
            receipt["result_sha256"] = digest(args.out / "result.json")
            require(proc.returncode == 0 and b"GUEST_PROCESS_EXIT=0 " in console, "Guest failed, inspect result and boot log")
            validate(result, args.case)
            receipt["passed"] = True
        finally:
            save(args.out / "receipt.json", receipt)
        print(f"Offline guest passed. See {args.out / 'result.json'}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--guest":
        sys.exit(guest(sys.argv[2]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="room")
    for flag in ("app", "cache", "build", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    try:
        host(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")
