#!/usr/bin/env python3
"""Launch the frozen prefix scheduling crossover. Each cell gets a new guest."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[1] / "results/compute-reuse-plan.json"
SHA = "1b27be3190849a930293d271305aa22b22988c9f752f1eb0657c2a9410a34524"
ORDER = ["01-fifo", "02-grouped", "03-grouped", "04-fifo"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hardware():
    model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    cgroup = Path("/sys/fs/cgroup")
    limits = {k: (cgroup / k).read_text().strip() for k in ("cpu.max", "memory.max", "memory.swap.max")
              if (cgroup / k).is_file()}
    return dict(model=model, kernel=platform.release(), architecture=platform.machine(),
                affinity_cpus=len(os.sched_getaffinity(0)), limits=limits,
                swap_devices=len(Path("/proc/swaps").read_text().splitlines()[1:]))


def launch(args, order=ORDER, runner="work_reuse.py", dependencies=None):
    if digest(args.plan) != args.plan_sha256:
        raise ValueError("Plan digest mismatch")
    plan = json.loads(args.plan.read_bytes())
    if plan["order"] != order:
        raise ValueError("Unexpected trial sequence")
    assets = dict(runner=HERE / runner, engine=args.engine, model=args.model,
                  base=args.build / "base.cpio", kernel=args.build / "kernel/usr/bin/linux.uml")
    if dependencies:
        assets.update({key: HERE / path for key, path in dependencies.items()})
    hashes = {k: digest(path) for k, path in assets.items()}
    if hashes != plan["sha256"]:
        raise ValueError(f"Run requires the preregistered assets. Found {hashes}")

    def guest(path):
        return str(Path("/host") / path.relative_to(args.share))

    args.output_dir.relative_to(args.share)
    for name in order:
        out = args.output_dir / name
        command = [sys.executable, "-B", str(HERE / "guest8.py"), "run", "--share", str(args.share),
                   "--build", str(args.build), "--output-dir", str(out), "--", "/usr/bin/python3",
                   "-B", guest(assets["runner"]), "--plan", guest(args.plan), "--plan-sha256", args.plan_sha256,
                   "--arm", name.split("-")[1], "--engine", guest(args.engine), "--model", guest(args.model),
                   "--out", "/out/result.json"]
        if args.dry_run:
            print(json.dumps(command))
            continue
        out.mkdir(parents=True, exist_ok=False)
        with args.model.open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        print(name, "starting", flush=True)
        receipt = dict(command=command, host=hardware(), sha256=hashes, host_model_fadvise="DONTNEED",
                       start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        start = time.monotonic()
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        with (out / "boot.log").open("xb") as log:
            proc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        receipt.update(exit_code=proc.returncode, host_boot_and_batch_s=time.monotonic()-start,
                       host_input_blocks_512b=after.ru_inblock-before.ru_inblock,
                       host_children_cpu_s=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime)
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        proc.check_returncode()
        result = json.loads((out / "result.json").read_bytes())
        print(name, result["batch_wall_s"], result["batch_cpu_s"], result["order"], flush=True)


def options(plan=PLAN, sha=SHA):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "engine", "model", "share", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=plan)
    parser.add_argument("--plan-sha256", default=sha)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    return args


if __name__ == "__main__":
    launch(options())
