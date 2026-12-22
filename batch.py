#!/usr/bin/env python3
"""Experimental one-user offline batch of independent Qwen3.5 2B questions, Linux x64."""
import argparse
from contextlib import contextmanager, redirect_stdout
import http.client
import json
import os
from pathlib import Path
import pkgutil
import secrets
import socket
import subprocess
import sys
import tempfile

import start
from experiments.guest8.queue_policy import assign
from experiments.guest8.work_reuse import GENERATE, HOST, TOKENIZE, ready

CONTEXT_PER_SLOT = 1024


def read_batch(stream):
    data = stream.read(262145)
    if len(data) > 262144:
        raise ValueError("Keep the input JSON within 256 KiB")
    try:
        items = json.loads(data)
    except (ValueError, RecursionError):
        raise ValueError("Expected UTF-8 JSON") from None
    if not isinstance(items, list) or not 1 <= len(items) <= 16:
        raise ValueError("Send a JSON array of 1 to 16 independent questions")
    prompts = []
    for i, text in enumerate(items, 1):
        if not isinstance(text, str) or not text.strip() or "<|" in text:
            raise ValueError(f"Item {i} needs plain text without template markers")
        prompts.append(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return prompts


def answer(prompts, post, arm, on_reply=None):
    inputs = {}
    for i, prompt in enumerate(prompts):
        tokens = post("/tokenize", dict(TOKENIZE, content=prompt))["tokens"]
        if not tokens or len(tokens) + GENERATE["n_predict"] > CONTEXT_PER_SLOT:
            raise ValueError(f"Shorten item {i + 1} to leave room for the answer")
        inputs[i] = tokens
    # Tokenize and validate every prompt before emitting even the first reply.
    replies = [None] * len(prompts)
    for i, slot in assign(inputs, arm):
        payload = dict(GENERATE, prompt=inputs[i], stream=False)
        if arm == "ahead":
            payload["id_slot"] = slot
        response = post("/completion", payload)
        if arm == "ahead" and (type(response.get("id_slot")) is not int or response["id_slot"] != slot):
            raise RuntimeError(f"Local engine did not confirm the requested slot for item {i + 1}")
        if response["truncated"]:
            raise ValueError(f"Item {i + 1} exceeded the model context")
        replies[i] = dict(answer=response["content"], stop=response["stop_type"],
                          evaluated=response["timings"]["prompt_n"], reused=response["timings"]["cache_n"])
        if on_reply is not None:
            on_reply(replies[i])
    return replies


def request(port, key, path, payload):
    conn = http.client.HTTPConnection(HOST, port, timeout=300)
    try:
        conn.request("POST", path, json.dumps(payload),
                     {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local engine returned HTTP {response.status}")
        return json.load(response)
    finally:
        conn.close()


@contextmanager
def engine(cache, *, two_slots=False):
    if not sys.platform.startswith("linux") or os.uname().machine != "x86_64":
        raise RuntimeError("This batch preview requires Linux x64")
    # Use the bundled manifest both from a checkout and inside the optional zipapp.
    sources = json.loads(pkgutil.get_data("start", "sources.json"))
    model = next(a for a in sources if a["filename"] == start.MODELS["qwen-2b"])
    if not cache.is_dir():
        raise ValueError("Set up Qwen3.5 2B and the runtime in the lab cache first")
    with start.cache_lock(cache), tempfile.TemporaryDirectory(dir=cache) as session:
        root = Path(session)
        with redirect_stdout(sys.stderr):
            weights = start.get_file(cache, model, offline=True)
            archive = start.get_file(cache, start.runtime_asset(), offline=True)
        start.unpack(archive, root)
        server = start.find_server(root)
        secret = secrets.token_urlsafe(32)
        keyfile = root / "key"
        keyfile.write_text(secret + "\n")
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            port = sock.getsockname()[1]
        slots = 2 if two_slots else 1
        args = [str(server), "-m", str(weights), "--host", HOST, "--port", str(port),
                "--api-key-file", str(keyfile), "--offline", "--no-webui", "--device", "none",
                "-ngl", "0", "--no-repack", "--threads", "1", "--threads-batch", "1",
                "--parallel", str(slots), "-c", str(CONTEXT_PER_SLOT * slots),
                "-b", "128", "-ub", "128", "--cache-ram", "0",
                "--cache-prompt", "--ctx-checkpoints", "4", "--checkpoint-min-step", "128",
                "--reasoning", "off", "--temp", "0", "--seed", "42", "--warmup"]
        env = dict(LD_LIBRARY_PATH=str(server.parent), HOME=session, LC_ALL="C.UTF-8")
        proc = subprocess.Popen(args, env=env, cwd=root, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            ready(proc, port)
            def post(path, payload):
                if proc.poll() is not None:
                    raise RuntimeError("The local model stopped")
                return request(port, secret, path, payload)
            yield post
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/local-model-lab")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--group", dest="arm", action="store_const", const="grouped",
                        help="group prompts by matching tokens before answering")
    policy.add_argument("--two-slots", dest="arm", action="store_const", const="ahead",
                        help="keep two prompt histories in RAM and answer in input order")
    parser.set_defaults(arm="fifo")
    parser.add_argument("--json-lines", action="store_true",
                        help="print each completed answer immediately in input order, one JSON object per line")
    args = parser.parse_args()
    if args.json_lines and args.arm == "grouped":
        parser.error("--json-lines requires input order. Omit --group or use --two-slots.")

    def emit(reply):
        print(json.dumps(reply, ensure_ascii=True), flush=True)

    try:
        prompts = read_batch(sys.stdin.buffer)
        with engine(args.cache.expanduser().resolve(), two_slots=args.arm == "ahead") as post:
            replies = answer(prompts, post, args.arm, emit if args.json_lines else None)
        if not args.json_lines:
            emit(replies)
    except (OSError, RuntimeError, ValueError, http.client.HTTPException, KeyError) as exc:
        parser.exit(1, f"Batch failed. {exc}\n")


if __name__ == "__main__":
    main()
