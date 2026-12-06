#!/usr/bin/env python3
"""Run one Kimi-VL-A3B-Instruct text prompt on Linux x86-64 with experts streamed from SSD.

First use builds a native CPU engine with two build jobs and downloads 10.54 GB
of verified weights. Source archives and compiled engine are cached beside the
model used by start.py. Requires Python 3.9+, C/C++17 compilers, CMake 3.21+,
Ninja, patch, and OpenSSL development files for the build.
"""
import argparse
import contextlib
import hashlib
import json
import mmap
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

from start import MODELS, cache_lock, get_file, unpack

KIT = Path(__file__).resolve().parent
BIGMOE = "8c8c8f1840a45a2728ff8e4f81cf4cf7f5d628b6"
LLAMA = "5236140e514d5ceef2b801815b3ba9330f19732e"
ARCHIVES = [
    {"filename": f"bigmoeonedge-{BIGMOE}.tar.gz", "bytes": 3771919,
     "sha256": "59883d8c89f25a896765d65210f7bde4a7197793099294b02f4b40982550130a",
     "url": f"https://codeload.github.com/masterofrisk/bigmoeonedge/tar.gz/{BIGMOE}"},
    {"filename": f"llama.cpp-{LLAMA}.tar.gz", "bytes": 35685352,
     "sha256": "7cf35cccd7fe2328d50342aa052f7706022bfda36a95f8b0c20bfef780f6aaac",
     "url": f"https://codeload.github.com/Helldez/llama.cpp/tar.gz/{LLAMA}"},
]
OPTIONS = ["-DCMAKE_BUILD_TYPE=Release", "-DBMOE_BUILD_TESTS=OFF", "-DGGML_NATIVE=ON",
           "-DGGML_OPENMP=OFF", "-DBUILD_SHARED_LIBS=OFF", "-DGGML_CCACHE=OFF", "-DGGML_LLAMAFILE=OFF"]
PATCHES = [KIT / "experiments" / name for name in ("bigmoe-kimi.patch", "llama-lazy-mmap.patch")]


def build_engine(cache, offline):
    # Native compilation targets the actual CPU. Distinguish caches copied from other hosts.
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    isa = "\n".join(line for line in cpu.splitlines() if line.startswith(("flags", "model name")))
    key = hashlib.sha256((BIGMOE + LLAMA + "\n".join(OPTIONS) + isa).encode())
    for patch in PATCHES:
        key.update(patch.read_bytes())
    work = cache / ("kimi-stream-" + key.hexdigest()[:20])
    binary = work / "build" / "cli" / "bmoe-cli"
    if binary.is_file() and (work / "built.ok").is_file():
        return binary
    missing = [tool for tool in ("cmake", "ninja", "patch") if not shutil.which(tool)]
    if missing:
        raise ValueError(f"Missing build tools: {', '.join(missing)}. Install the prerequisites in --help or supply --engine.")
    if not work.exists():
        archives = [get_file(cache, asset, offline) for asset in ARCHIVES]
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            stage = Path(temp)
            for archive in archives:
                unpack(archive, stage)
            src = stage / f"bigmoeonedge-{BIGMOE}"
            llama = src / "third_party" / "llama.cpp"
            llama.parent.mkdir(exist_ok=True)
            (stage / f"llama.cpp-{LLAMA}").replace(llama)
            for directory, patch in zip((src, llama), PATCHES):
                subprocess.run(["patch", "--batch", "--forward", "-p1", "-i", str(patch)],
                               cwd=directory, check=True, stdout=sys.stderr)
            src.rename(work)
    print("Compiling the streaming engine (two jobs). Interrupted builds can resume.", file=sys.stderr, flush=True)
    subprocess.run(["cmake", "-S", str(work), "-B", str(work / "build"), "-G", "Ninja", *OPTIONS],
                   check=True, stdout=sys.stderr)
    subprocess.run(["cmake", "--build", str(work / "build"), "--target", "bmoe-cli", "-j2"],
                   check=True, stdout=sys.stderr)
    if not os.access(binary, os.X_OK):
        raise ValueError("CMake completed without an executable bmoe-cli")
    (work / "built.ok").touch()
    return binary


def get_weights(cache, offline):
    assets = json.loads((KIT / "sources.json").read_text(encoding="utf-8"))
    asset = next(row for row in assets if row["filename"] == MODELS["kimi-vl"])
    model = cache / asset["filename"]
    marker = cache / (asset["filename"] + ".verified")

    def signature():
        stat = model.stat()
        return [asset["sha256"], stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]

    if model.is_file() and marker.is_file():
        try:
            if json.loads(marker.read_text()) == signature():
                return model
        except (ValueError, OSError):
            pass
    model = get_file(cache, asset, offline)
    marker.write_text(json.dumps(signature()))
    return model


def check_direct(model):
    # The native reader can fall back to buffered I/O on unsupported storage.
    # Check before loading the model so callers can explicitly select that mode.
    try:
        fd = os.open(model, os.O_RDONLY | os.O_DIRECT)
        try:
            with mmap.mmap(-1, 4096) as page:
                if os.preadv(fd, [page], 0) != 4096 or page[:4] != b"GGUF":
                    raise OSError("incorrect aligned model header")
        finally:
            os.close(fd)
    except OSError as exc:
        raise RuntimeError(f"Direct reads failed on {model}: {exc}. Select --buffered to use file caching.") from exc


def answer(engine, model, args):
    if not args.buffered:
        check_direct(model)
    cmd = [str(engine), "-m", str(model), "-p", args.question, "-n", str(args.tokens),
           "-t", str(args.threads), "-c", "512", "--ubatch", str(args.ubatch), "--chatml", "--temp", "0",
           "--moe-stream", "--cache-mb", str(args.cache_mib), "--io-threads", "4",
           "--dense-weights", "anon", "--progress"]
    if args.buffered:
        cmd.append("--no-odirect")
    env = {k: v for k, v in os.environ.items() if not k.startswith("BMOE_")}
    print(f"Generating with Kimi on {args.threads} CPU thread(s), {args.cache_mib} MiB expert cache …",
          file=sys.stderr, flush=True)
    # The patched CLI emits the full corrected answer after its per-token progress
    # records. Accumulate deltas so even an answer containing a CLI separator prints correctly.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as err:
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=err,
                              text=True, encoding="utf-8", errors="replace") as proc:
            output = ""
            interactive = sys.stdout.isatty()
            count = 0
            reading_events = True
            try:
                for line in proc.stdout:
                    if line.rstrip() == "=== answer ===":
                        reading_events = False
                    if reading_events and line.startswith("BMOE_PROGRESS "):
                        event = json.loads(line[len("BMOE_PROGRESS "):])
                        if event.get("reset"):
                            if interactive and output:
                                print("\n[Revised answer]", flush=True)
                            output = ""
                        delta = event["delta_text"]
                        output += delta
                        if interactive and delta:
                            print(delta, end="", flush=True)
                        count += 1
                code = proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.stdout.close()
        err.seek(0)
        logs = err.read()
    if code:
        raise RuntimeError(f"bmoe-cli exited {code}.\n{logs[-2500:]}")
    mode = re.search(r"expert streaming ON\s+n_expert=\d+ o_direct=([01])", logs)
    if not mode or not count:
        raise RuntimeError(f"Patched streaming output was missing.\n{logs[-1500:]}")
    if not args.buffered and mode[1] == "0":
        raise RuntimeError("The engine fell back to buffered reads. Choose --buffered to enable this mode.")
    if interactive:
        print()
    else:
        print(output.rstrip())
    if count == args.tokens:
        print(f"Reached the {args.tokens}-token output limit.", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", help="one short text prompt, in quotes")
    p.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "local-model-lab")
    p.add_argument("--engine", type=Path, help="use an already built, patched bmoe-cli executable")
    p.add_argument("--offline", action="store_true", help="use only cached sources, engine and weights")
    p.add_argument("--cache-mib", type=int, default=2048, help="explicit expert cache in MiB, either 0 or at least 1500 (default 2048)")
    p.add_argument("--buffered", action="store_true", help="use buffered expert reads on this filesystem")
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--tokens", type=int, default=64, help="maximum output tokens (default 64, total context 512)")
    p.add_argument("--ubatch", type=int, default=16,
                   help="maximum prompt tokens computed together (default 16, for example 64)")
    args = p.parse_args()
    if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        p.error("the prototype targets Linux x86-64")
    if args.cache_mib < 0 or args.threads < 1 or not 1 <= args.tokens < 512 or not args.question.strip():
        p.error("question must be nonempty, cache MiB nonnegative, threads positive and tokens between 1 and 511")
    if not 1 <= args.ubatch <= 512:
        p.error("--ubatch must be between 1 and the 512-token context size")
    if 0 < args.cache_mib < 1500:
        p.error("the engine accepts --cache-mib 0 or at least 1500; use 0 to minimize explicit RAM")
    cache = args.cache_dir.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    with cache_lock(cache), contextlib.redirect_stdout(sys.stderr):
        if args.engine:
            engine = args.engine.expanduser().resolve()
            if not engine.is_file() or not os.access(engine, os.X_OK):
                p.error("--engine must point to an executable patched bmoe-cli")
        else:
            engine = build_engine(cache, args.offline)
        model = get_weights(cache, args.offline)
    answer(engine, model, args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, tarfile.TarError, subprocess.SubprocessError) as exc:
        print(f"Kimi streaming failed: {exc}", file=sys.stderr)
        sys.exit(1)
