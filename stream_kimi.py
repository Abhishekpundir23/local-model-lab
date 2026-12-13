#!/usr/bin/env python3
"""Run Kimi-VL-A3B-Instruct text prompts on Linux x86-64 with experts streamed from SSD.

Use --document FILE and repeat --ask-again QUESTION to ask independent questions
about the same short document in one session. Each question has a 512-token context.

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
DOCUMENT_PATCHES = [KIT / "experiments" / name for name in
                    ("kimi-segmented-cache.patch", "kimi-slru8.patch", "kimi-independent-prefix.patch")]
INPLACE_PATCHES = [KIT / "experiments" / name for name in
                   ("kimi-layer2.patch", "llama-expert-slots.patch", "kimi-slots.patch")]


def build_engine(cache, offline, document_mode=False, layer2_inplace=False):
    # Native compilation targets the actual CPU. Distinguish caches copied from other hosts.
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    isa = "\n".join(line for line in cpu.splitlines() if line.startswith(("flags", "model name")))
    key = hashlib.sha256((BIGMOE + LLAMA + "\n".join(OPTIONS) + isa).encode())
    patches = PATCHES + DOCUMENT_PATCHES if document_mode or layer2_inplace else PATCHES
    if layer2_inplace:
        patches += INPLACE_PATCHES
    for patch in patches:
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
            for patch in patches:
                directory = llama if patch.name.startswith("llama-") else src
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


def run_settings(engine, model, args):
    if not args.buffered:
        check_direct(model)
    cmd = [str(engine), "-m", str(model),
           "-t", str(args.threads), "-c", "512", "--ubatch", str(args.ubatch), "--chatml", "--temp", "0",
           "--moe-stream", "--cache-mb", str(args.cache_mib), "--io-threads", "4",
           "--dense-weights", "anon"]
    if args.buffered:
        cmd.append("--no-odirect")
    if args.prompt_lookup:
        cmd.extend(["--ngram", "--draft", "3", "--ngram-min-match", "3"])
    if args.layer2_inplace:
        cmd.append("--layer2-inplace")
    env = {k: v for k, v in os.environ.items() if not k.startswith("BMOE_")}
    cache = "two experts per layer in place" if args.layer2_inplace else f"{args.cache_mib} MiB expert cache"
    print(f"Generating with Kimi on {args.threads} CPU thread(s), {cache} …", file=sys.stderr, flush=True)
    return cmd, env


def check_engine_log(logs, buffered):
    mode = re.search(r"expert streaming ON\s+n_expert=\d+ o_direct=([01])", logs)
    if not mode:
        raise RuntimeError(f"Patched streaming output was missing.\n{logs[-1500:]}")
    if not buffered and mode[1] == "0":
        raise RuntimeError("The engine fell back to buffered reads. Choose --buffered to enable this mode.")


def answer(engine, model, args):
    cmd, env = run_settings(engine, model, args)
    cmd.extend(["-p", args.question, "-n", str(args.tokens), "--progress"])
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
    check_engine_log(logs, args.buffered)
    if not count:
        raise RuntimeError(f"Patched streaming output was missing.\n{logs[-1500:]}")
    if args.layer2_inplace:
        # Each token selects six experts at 26 layers, with three projections per expert.
        lookups = count * 26 * 6
        mode = re.search(r"expert streaming ON\s+n_expert=64 o_direct=0 io_threads=4 cache=0 MiB", logs)
        summary = re.search(r"^bmoe: inplace slots=2 pool_slots=56 pool_bytes=353239040 "
                            rf"lookups={lookups} hits=\d+ reused_bytes=\d+ "
                            rf"mapped_slices={lookups * 3} copied_bytes=0$", logs, re.M)
        if not mode or not summary:
            raise RuntimeError("The engine did not confirm in-place expert reads for every token. "
                               "Omit --engine to build the matching version.")
    if interactive:
        print()
    else:
        print(output.rstrip())
    if count == args.tokens:
        print(f"Reached the {args.tokens}-token output limit.", file=sys.stderr)


def session_events(stream):
    for line in stream:
        if not line.startswith("BMOE_"):
            continue
        kind, _, data = line.partition(" ")
        event = json.loads(data)
        if not isinstance(event, dict):
            raise RuntimeError(f"Invalid {kind} event")
        if kind == "BMOE_ERROR":
            message = str(event.get("msg", "unknown engine error"))
            if "exceeds the session n_ctx" in message:
                raise ValueError("The document, question and reply allowance exceed the 512-token context. "
                                 "Shorten the document or question, or lower --tokens.")
            raise RuntimeError(f"Question {event.get('id', '?')}: {message}")
        if kind != "BMOE_LOAD":
            yield kind, event
    raise RuntimeError("The engine closed its session before the expected reply.")


def document_answer(proc, events, request_id, message, cap):
    request = dict(cmd="generate", id=request_id, n_predict=cap, think=True,
                   independent=True, clear_kv=request_id == 1, prompt=message)
    # The native reader accepts literal UTF-8 and \u00xx escapes for control bytes.
    wire = json.dumps(request, ensure_ascii=False)
    wire = re.sub(r"\\\\|\\[bf]", lambda m: {r"\b": r"\u0008", r"\f": r"\u000c"}.get(m[0], m[0]), wire)
    proc.stdin.write(wire + "\n")
    proc.stdin.flush()
    kind, event = next(events)
    if kind != "BMOE_BEGIN" or event.get("id") != request_id:
        raise RuntimeError(f"Missing start of question {request_id}")
    kind, prefix = next(events)
    if kind != "BMOE_PREFIX":
        raise RuntimeError("This engine lacks independent document-prefix support. "
                           "Omit --engine to build the document-capable version.")
    full, reused, evaluated = (prefix.get(k) for k in ("full_tokens", "reused_tokens", "evaluated_tokens"))
    if (not all(type(n) is int for n in (full, reused, evaluated))
            or not 0 <= reused < full or reused + evaluated != full or (request_id == 1 and reused)):
        raise RuntimeError(f"Invalid prefix counts for question {request_id}")
    print(f"Question {request_id}: reusing {reused} of {full} prompt tokens.", file=sys.stderr, flush=True)
    interactive = sys.stdout.isatty()
    if request_id > 1:
        print(flush=True)
    shown = ""
    for kind, event in events:
        if kind == "BMOE_PROGRESS":
            delta = event.get("delta_text")
            if not isinstance(delta, str):
                raise RuntimeError("Invalid answer progress event")
            if event.get("reset"):
                if interactive and shown:
                    print("\n[Revised answer]", flush=True)
                shown = ""
            shown += delta
            if interactive and delta:
                print(delta, end="", flush=True)
            continue
        if event.get("id") != request_id:
            raise RuntimeError(f"Unexpected {kind} event while answering question {request_id}")
        if kind == "BMOE_BYTES":
            continue
        if kind != "BMOE_DONE" or event.get("cancelled") is not False:
            raise RuntimeError(f"Question {request_id} did not complete")
        final, tokens = event.get("text"), event.get("tokens")
        if not isinstance(final, str) or type(tokens) is not int or not 0 <= tokens <= cap:
            raise RuntimeError("Invalid answer completion event")
        if interactive and shown and shown != final:
            print("\n[Revised answer]")
        print("" if interactive and shown == final else final.rstrip(), flush=True)
        if tokens == cap:
            print(f"Question {request_id} reached the {cap}-token output limit.", file=sys.stderr)
        if not final.strip():
            print(f"Question {request_id} produced no visible answer text.", file=sys.stderr)
        return


def answer_document(engine, model, args, document):
    cmd, env = run_settings(engine, model, args)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as err:
        with subprocess.Popen([*cmd, "--session"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                              env=env, text=True, encoding="utf-8", errors="replace") as proc:
            try:
                events = session_events(proc.stdout)
                kind, ready = next(events)
                if kind != "BMOE_READY" or ready.get("n_ctx") != 512:
                    raise RuntimeError("The engine did not open a 512-token session.")
                # stderr shares a file offset with the child. Inspect its startup log without moving it.
                fd = err.fileno()
                check_engine_log(os.pread(fd, os.fstat(fd).st_size, 0).decode("utf-8", "replace"), args.buffered)
                for index, question in enumerate([args.question, *args.ask_again], 1):
                    document_answer(proc, events, index, document + "\n\n" + question, args.tokens)
                proc.stdin.write('{"cmd":"close"}\n')
                proc.stdin.close()
                if proc.wait(timeout=15):
                    raise RuntimeError(f"bmoe-cli exited {proc.returncode}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", help="one short text prompt, in quotes")
    p.add_argument("--document", type=Path, help="short UTF-8 text file to place before each question")
    p.add_argument("--ask-again", action="append", default=[], metavar="QUESTION",
                   help="another independent question about --document (repeatable)")
    p.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "local-model-lab")
    p.add_argument("--engine", type=Path, help="use an already built, patched bmoe-cli executable")
    p.add_argument("--offline", action="store_true", help="use only cached sources, engine and weights")
    p.add_argument("--cache-mib", type=int, help="explicit expert cache in MiB, 0 or at least 1500 (default 2048, document or in-place 0)")
    p.add_argument("--buffered", action=argparse.BooleanOptionalAction,
                   help="use buffered expert reads (default direct, document or in-place buffered)")
    p.add_argument("--threads", type=int, help="CPU threads (default up to 4, document or in-place 1)")
    p.add_argument("--tokens", type=int, help="maximum output tokens per answer (default 64, document 32)")
    p.add_argument("--ubatch", type=int, help="maximum prompt tokens computed together (default 16, document or in-place 64)")
    p.add_argument("--prompt-lookup", action="store_true",
                   help="use matching text from the prompt or answer so far to propose up to three tokens for Kimi to verify")
    p.add_argument("--layer2-inplace", action="store_true",
                   help="experimental one-shot reuse of two experts per layer in existing buffers "
                        "(one CPU thread, buffered reads, zero separate cache, default --ubatch 64)")
    args = p.parse_args()
    if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        p.error("the prototype targets Linux x86-64")
    doc_mode = args.document is not None
    if args.layer2_inplace:
        if doc_mode or args.ask_again or args.prompt_lookup:
            p.error("--layer2-inplace requires a single prompt without --document, --ask-again or --prompt-lookup")
        if args.threads not in (None, 1) or args.cache_mib not in (None, 0) or args.buffered is False:
            p.error("--layer2-inplace requires --threads 1, --cache-mib 0 and --buffered. "
                    "Omit these options to use those defaults.")
    if args.ask_again and not doc_mode:
        p.error("--ask-again requires --document")
    if not all(q.strip() for q in [args.question, *args.ask_again]):
        p.error("each question must be nonempty")
    low_memory = doc_mode or args.layer2_inplace
    if args.cache_mib is None:
        args.cache_mib = 0 if low_memory else 2048
    if args.ubatch is None:
        args.ubatch = 64 if low_memory else 16
    if args.tokens is None:
        args.tokens = 32 if doc_mode else 64
    if args.threads is None:
        args.threads = 1 if low_memory else min(4, os.cpu_count() or 1)
    if args.buffered is None:
        args.buffered = low_memory
    if args.cache_mib < 0 or args.threads < 1 or not 1 <= args.tokens < 512:
        p.error("cache MiB must be nonnegative, threads positive and tokens between 1 and 511")
    if not 1 <= args.ubatch <= 512:
        p.error("--ubatch must be between 1 and the 512-token context size")
    if args.prompt_lookup and args.ubatch < 4:
        p.error("--prompt-lookup requires --ubatch of at least 4 to verify one token and up to three proposals together")
    if 0 < args.cache_mib < 1500:
        p.error("the engine accepts --cache-mib 0 or at least 1500; use 0 to minimize explicit RAM")
    if doc_mode:
        # The pinned vocabulary's longest token is 512 bytes. Bound the initial read too,
        # so accidentally passing a large file cannot exhaust RAM before tokenization.
        max_bytes = 512 * 512
        with args.document.expanduser().open("rb") as source:
            data = source.read(max_bytes + 1)
        if len(data) > max_bytes:
            p.error("--document exceeds the 512-token context. Select a shorter passage.")
        document = data.decode("utf-8").rstrip("\r\n")
        if not document.strip():
            p.error("--document must contain text")
    cache = args.cache_dir.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    with cache_lock(cache), contextlib.redirect_stdout(sys.stderr):
        if args.engine:
            engine = args.engine.expanduser().resolve()
            if not engine.is_file() or not os.access(engine, os.X_OK):
                p.error("--engine must point to an executable patched bmoe-cli")
        else:
            engine = build_engine(cache, args.offline, doc_mode, args.layer2_inplace)
        model = get_weights(cache, args.offline)
    if doc_mode:
        answer_document(engine, model, args, document)
    else:
        answer(engine, model, args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, tarfile.TarError, subprocess.SubprocessError) as exc:
        print(f"Kimi streaming failed: {exc}", file=sys.stderr)
        sys.exit(1)
