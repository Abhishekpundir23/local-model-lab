"""Replay the eight frozen desktop REPACK-PLAN.md trials without a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from . import guest_smoke as guest
else:
    import guest_smoke as guest


BASE = "79c30f2d6c82c5b2d607dd3e305012ab447ab725"
ORDER = ("manifest-A", "manifest-B", "bulletin-B", "bulletin-A",
         "manifest-B", "manifest-A", "bulletin-A", "bulletin-B")
APP_SHA = {
    "A": "bd9dd2f823f8cece770d93956cb92f117ac9d1dcc3686f0777297d2e2b2ebc92",
    "B": "f3da1512cfd3c9ebccbbd7a0e08ae880d5a5a55f794745c9dc91abe251df0050",
}
HARNESS_SHA = "9015eb3e17ae639a7cd2c4b45bfd3653979830d1d8e217d78fdab520571f9d7b"
START = ("start_to_first_visible_s", "start_to_complete_s")
TIMES = START + ("submit_to_first_visible_s", "submit_to_complete_s")
MANIFEST = json.loads((Path(__file__).with_name("manifest.json")).read_text())
require = guest.require


def stream(report):
    """Rebuild raw text and both visible boundaries, ignoring role-only events."""
    text, visible, elapsed = [], [], 0
    events = report["events"]
    require(events, "Missing stream")
    for i, row in enumerate(events):
        stamp, event = row["after_submit_s"], row["event"]
        require(elapsed <= stamp <= report["submit_to_complete_s"], "Unordered stream")
        elapsed = stamp
        require(event["system_fingerprint"].startswith("b12939-") and "error" not in event,
                "Unexpected engine or stream error")
        choice, = event["choices"]
        require(choice["index"] == 0, "Unexpected alternative")
        if i < len(events) - 1:
            require(choice["finish_reason"] is None, "Stream continued after finish")
        part = choice["delta"].get("content") or ""
        text.append(part)
        if part.strip():
            visible.append(stamp)
    require(visible and "".join(text) == report["raw_answer"], "Stream does not match raw answer")
    require((visible[0], visible[-1]) == (report["submit_to_first_visible_s"],
                                        report["submit_to_last_visible_s"]), "Visible timing mismatch")
    final = events[-1]["event"]
    timing = final["timings"]
    require(timing["cache_n"] == 0 and timing["prompt_n"] > 0 and timing["predicted_n"] > 0,
            "Invalid token counts or cache reuse")
    return dict(prompt_n=timing["prompt_n"], predicted_n=timing["predicted_n"],
                normal_stop=final["choices"][0]["finish_reason"] == "stop" and report["received_done"] is True)


def observation(report, receipt, case, arm):
    prompt, expected = guest.CASES[case]
    require(report["command"] == guest.APP and report["case"] == case and
            report["prompt"] == prompt and report["expected"] == expected, "Different task")
    guest.check_guest(report)
    for key in ("initial", "start_response", "last_status", "quit_response"):
        guest.check_plan(report[key]["plan"], report["memory_before_kib"])
    require(report["initial"]["stage"] == "idle" and report["last_status"]["stage"] == "ready",
            "Incomplete startup")
    for stage in ("ready", "answer"):
        processes = report[stage + "_processes"]
        require(processes["llama-server"]["no_repack"] is (arm == "B"), "Wrong repack switch")
        for role in ("app", "llama-server"):
            p = processes[role]
            require(p["VmHWM_KiB"] >= p["VmRSS_KiB"] > 0 and p["VmSwap_KiB"] == 0, "Bad RSS or swap")
    for key in ("ready_memory_kib", "answer_memory_kib", "memory_after_kib"):
        require(report[key]["SwapTotal"] == 0, "Guest used swap")

    metrics = {name: report[name] for name in TIMES}
    stages = {}
    for item in report["stages"]:
        stages.setdefault(item["stage"], item["from_launch_s"])
    start = report["launch_to_complete_s"] - report["start_to_complete_s"]
    submit = report["start_to_complete_s"] - report["submit_to_complete_s"]
    load = stages["load"] - start
    seen, ready = report["start_to_server_seen_s"], report["start_to_observed_ready_s"]
    require(0 < load <= seen <= ready <= submit and
            0 < report["submit_to_first_visible_s"] <= report["submit_to_complete_s"] and
            math.isclose(stages["ready"] - start, ready, abs_tol=0.1), "Invalid phase timing")
    for boundary in ("first_visible_s", "last_visible_s"):
        require(math.isclose(report["start_to_" + boundary], submit + report["submit_to_" + boundary]),
                "Inconsistent timing origins")
    server = report["answer_processes"]["llama-server"]
    app = report["answer_processes"]["app"]
    metrics.update(server_peak_kib=server["VmHWM_KiB"], launcher_peak_kib=app["VmHWM_KiB"],
                   start_to_observed_ready_s=ready)
    if case == "bulletin":
        metrics["generation_s"] = report["submit_to_last_visible_s"] - report["submit_to_first_visible_s"]
    exact = report["raw_answer"].strip() == expected
    require(report["exact"] is exact, "Inconsistent exact-match score")
    clean = (receipt["passed"] is True and receipt["boot_exit"] == report["exit_code"] == 0
             and report["remaining_processes"] == {} and "error" not in report)
    return dict(arm=arm, case=case, raw_answer=report["raw_answer"], exact=exact,
                clean_run=clean, **stream(report), metrics=metrics,
                start_to_load_s=load, start_to_server_s=seen,
                load_to_server_s=seen - load, server_to_ready_s=ready - seen,
                server_anon_kib=server.get("RssAnon_KiB"), server_file_kib=server.get("RssFile_KiB"),
                server_io=server.get("io"), launcher_io=app.get("io"),
                host_input_blocks=receipt["input_blocks_512b"], host_output_blocks=receipt["output_blocks_512b"])


def read_series(root):
    builds = json.loads((root / "builds.json").read_bytes())
    require(builds["linux_amd64"] == APP_SHA and tuple(builds["order"]) == ORDER and
            builds["source"] == BASE and
            builds["toolchain"] == "go version go1.27.5 linux/amd64" and
            builds["build"] == ["go", "build", "-trimpath", "-buildvcs=false", "-ldflags=-s -w",
                                "-o", "OUTPUT", "."] and
            builds["candidate_flag"] == "--no-repack", "Unexpected build recipe")
    runs, previous, environment = [], "", None
    for i, label in enumerate(ORDER, 1):
        case, arm = label.split("-")
        path = root / f"{i:02}-{label}"
        receipt = json.loads((path / "receipt.json").read_bytes())
        raw = (path / "result.json").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == receipt["result_sha256"], "Result hash mismatch")
        if (path / "boot.log").exists():
            require(guest.digest(path / "boot.log") == receipt["boot_log_sha256"], "Boot log hash mismatch")
        files = receipt["files"]
        require(files["app-bin"]["sha256"] == APP_SHA[arm] and
                files["guest_smoke.py"]["sha256"] == HARNESS_SHA, "Launcher or harness changed")
        for asset in (MANIFEST["models"][guest.MODEL], MANIFEST["runtimes"]["linux/amd64"]):
            require(files[asset["filename"]] == {k: asset[k] for k in ("bytes", "sha256")},
                    "Model or runtime changed")
        require(receipt["guest_command"] == ["/usr/bin/python3", "/host/guest_smoke.py", "--guest", case],
                "Guest command changed")
        current = tuple(receipt[k] for k in ("host_cpu", "host_kernel", "runner_sha256",
                                              "kernel_sha256", "initramfs_sha256"))
        require(environment in (None, current), "Guest build or host changed")
        require(previous < receipt["started_utc"] < receipt["ended_utc"], "Boot order or overlap")
        environment, previous = current, receipt["ended_utc"]
        runs.append(observation(json.loads(raw), receipt, case, arm))
    return runs


def score(runs):
    require(tuple(r["case"] + "-" + r["arm"] for r in runs) == ORDER, "Incomplete or reordered series")
    pairs = []
    for index in range(0, len(runs), 2):
        a, b = sorted(runs[index:index + 2], key=lambda r: r["arm"])
        match = all(a[k] == b[k] for k in ("raw_answer", "prompt_n", "predicted_n"))
        ratios = {k: b["metrics"][k] / v for k, v in a["metrics"].items() if v > 0}
        for key in ("start_to_load_s", "start_to_server_s", "load_to_server_s", "server_to_ready_s",
                    "server_anon_kib", "server_file_kib"):
            if a.get(key) and b.get(key) is not None:
                ratios[key] = b[key] / a[key]
        pairs.append(dict(slots=[index + 1, index + 2], case=a["case"], matched=match, b_over_a=ratios))
    medians = {}
    for case in ("manifest", "bulletin"):
        first, second = [p["b_over_a"] for p in pairs if p["case"] == case]
        medians[case] = {k: median([first[k], second[k]]) for k in sorted(first.keys() & second.keys())}
    quality = all(r["clean_run"] and r["exact"] and r["normal_stop"] for r in runs)
    generation = all(r["predicted_n"] >= 16 and r["metrics"]["generation_s"] > 0
                     for r in runs if r["case"] == "bulletin")
    equivalent = all(p["matched"] for p in pairs)
    memory = all(m["server_peak_kib"] <= 0.8 for m in medians.values())
    startup = all(m[k] <= 0.9 for m in medians.values() for k in START)
    guard = generation and medians["bulletin"]["generation_s"] <= 1.10 and all(
        m[k] <= 1.10 for m in medians.values() for k in TIMES)
    return dict(runs=runs, pairs=pairs, median_b_over_a=medians,
                all_exact_and_clean=quality, all_pairs_matched=equivalent, generation_checkable=generation,
                memory_target=memory, startup_target=startup, time_guard=guard,
                eligible_for_default=quality and equivalent and guard and (memory or startup))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    try:
        print(json.dumps(score(read_series(parser.parse_args().root)), allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Cannot score series: {exc}\n")
