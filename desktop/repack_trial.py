#!/usr/bin/env python3
"""Recreate the two Linux launchers from the pinned checkout and run eight fresh boots."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import guest_smoke
    from .repack_score import APP_SHA, BASE, HARNESS_SHA, ORDER
else:
    import guest_smoke
    from repack_score import APP_SHA, BASE, HARNESS_SHA, ORDER


def launchers(work):
    src = work / "desktop"
    # Use only the original desktop module's tracked files. No changes to the worktree.
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=guest_smoke.HERE.parent)

    for item in git("ls-tree", "-r", "--name-only", BASE, "desktop").decode().splitlines():
        target = work / item
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(git("show", f"{BASE}:{item}"))

    # Fail before scheduling boots if a later checkout has changed the protocol.
    if (guest_smoke.digest(guest_smoke.HERE / "guest_smoke.py") != HARNESS_SHA or
            (src / "manifest.json").read_bytes() != (guest_smoke.HERE / "manifest.json").read_bytes()):
        raise ValueError("Use guest_smoke.py and manifest.json from the protocol commit 09fcf57.")

    go = dict(os.environ, CGO_ENABLED="0", GOWORK="off", GOFLAGS="", GOOS="linux", GOARCH="amd64")
    version = subprocess.check_output(["go", "version"], cwd=src, env=go, text=True).strip()
    command = ["go", "build", "-trimpath", "-buildvcs=false", "-ldflags=-s -w", "-o"]
    print(version, flush=True)
    builds = {}
    for arm in ("A", "B"):
        if arm == "B":
            engine = src / "engine.go"
            code = engine.read_text()
            needle = '"--offline", "--no-webui"'
            if code.count(needle) != 1:
                raise ValueError("Cannot identify pinned server arguments")
            engine.write_text(code.replace(needle, '"--no-repack", ' + needle))
        exe = work / arm
        subprocess.run([*command, str(exe), "."], check=True, cwd=src, env=go)
        builds[arm] = guest_smoke.digest(exe)
        print(arm, builds[arm], flush=True)
    if builds != APP_SHA:
        raise ValueError("Builds do not match protocol. Use the pinned Go toolchain.")
    return {"source": BASE, "toolchain": version, "linux_amd64": builds, "order": ORDER,
            "build": [*command, "OUTPUT", "."], "candidate_flag": "--no-repack"}


def run(cache, build, out):
    out.mkdir(parents=True, exist_ok=False)
    failed = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        recipe = launchers(work)
        (out / "builds.json").write_text(json.dumps(recipe, indent=2) + "\n")
        for slot, name in enumerate(ORDER, 1):
            task, arm = name.split("-")
            dest = out / f"{slot:02}-{name}"
            cmd = [sys.executable, "-B", guest_smoke.HERE / "guest_smoke.py", "--app", work / arm,
                   "--cache", cache, "--build", build, "--out", dest, "--case", task]
            print(dest.name, flush=True)
            trial = subprocess.run(cmd)
            result = dest / "result.json"
            if not result.exists():
                raise RuntimeError(f"{name} missing guest result. Inspect boot.log.")
            report = json.loads(result.read_text())
            if trial.returncode:
                print(report.get("error", "Guest failed"), flush=True)
                if "start_response" not in report:
                    raise RuntimeError("Guest did not start the test.")
                failed.append(dest.name)
            print({k: report.get(k) for k in ["raw_answer", "start_to_server_seen_s",
                  "start_to_observed_ready_s", "start_to_first_visible_s", "start_to_complete_s",
                  "submit_to_complete_s", "answer_processes"]}, flush=True)
    if failed:
        raise SystemExit("Failed cases retained: " + ", ".join(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "build", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    opts = parser.parse_args()
    run(opts.cache.resolve(), opts.build.resolve(), opts.out.resolve())
