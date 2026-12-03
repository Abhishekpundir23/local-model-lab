#!/usr/bin/env python3
"""Run a pinned local chat model. Requires Python 3.9+ and no Python packages."""
import argparse
import contextlib
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile

TAG = "b12939"
MODELS = {
    "qwen-2b": "Qwen3.5-2B-Q4_K_M.gguf",
    "qwen-4b": "Qwen3.5-4B-Q4_K_M.gguf",
    "megabeam": "MegaBeam-Mistral-7B-512k-Q4_K_M.gguf",
    "kimi-vl": "Kimi-VL-A3B-Instruct.Q4_K_M.gguf",
}
# Official GitHub release assets and SHA-256 digests, as published in the release API.
RUNTIMES = {
    ("Linux", "x64"): ("ubuntu-x64.tar.gz", 23748482, "eebe8be35ecdb31d4c34ee1c80bcc3e8b197c5373874a37818e170d60679cdd6"),
    ("Windows", "x64"): ("win-cpu-x64.zip", 25586205, "68a6b1fa1c3ed2ee6e0944fb2b377b6f751c6f6942d45d12ba186773332978be"),
    ("Darwin", "x64"): ("macos-x64.tar.gz", 12777238, "d498bccf0c597adfda09a1c32b546c52ec5015dda067ccbf867169d206b60c63"),
    ("Darwin", "arm64"): ("macos-arm64.tar.gz", 17064534, "040040768b96fb282c6529b8df45d4b09e63bfb94e895d550c2ef1bf3143a917"),
}
CHUNK = 1024 * 1024


@contextlib.contextmanager
def cache_lock(directory):
    # Keep one writer per cache; the OS releases the lock even on an interrupted download.
    with (directory / ".setup.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another launcher is setting up this cache. Retry when its chat opens.") from exc
        yield


def verify(path, asset):
    if path.stat().st_size != asset["bytes"]:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest() == asset["sha256"]


def get_file(cache, asset, offline):
    target = cache / asset["filename"]
    if target.exists():
        print(f"Verifying {target.name} …", flush=True)
        if not verify(target, asset):
            raise ValueError(f"Size or SHA-256 mismatch: {target}. Move the file aside and retry.")
        return target
    if offline:
        raise ValueError(f"Offline mode needs {target}. Run once online or copy the matching file into the cache.")
    partial = target.with_suffix(target.suffix + ".part")
    size = asset["bytes"]
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError(f"Oversized partial download: {partial}. Move it aside and retry.")
    if shutil.disk_usage(cache).free < size - offset:
        raise ValueError(f"Need {size - offset:,} more free bytes in {cache} for {target.name}.")
    if offset < size:
        print(f"Downloading {target.name} ({size:,} bytes, {offset:,} already cached) …", flush=True)
        request = urllib.request.Request(asset["url"], headers={"Range": f"bytes={offset}-"} if offset else {})
        with urllib.request.urlopen(request, timeout=120) as reply:
            if reply.status == 206:
                content_range = reply.headers.get("Content-Range", "")
                if content_range != f"bytes {offset}-{size - 1}/{size}":
                    raise ValueError(f"Unexpected download range for {target.name}: {content_range}")
            elif reply.status == 200:
                offset = 0
            else:
                raise ValueError(f"Unexpected HTTP {reply.status} for {target.name}")
            with partial.open("ab" if offset else "wb") as f:
                received = offset
                for data in iter(lambda: reply.read(CHUNK), b""):
                    received += len(data)
                    if received > size:
                        raise ValueError(f"Server sent more than {size:,} bytes for {target.name}")
                    f.write(data)
    if not verify(partial, asset):
        if partial.stat().st_size < size:
            raise ValueError(f"Download interrupted. Run again to resume {partial}.")
        partial.unlink()
        raise ValueError(f"SHA-256 mismatch. Discarded the download of {target.name}.")
    partial.replace(target)
    return target


def safe_member(root, name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe archive path: {name!r}")
    return root.joinpath(*p.parts)


def unpack(archive, root):
    # All output goes to a new private staging directory. Create safe library aliases
    # only after writing every ordinary file, so extraction never traverses a symlink.
    links = []
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                path = safe_member(root, m.filename)
                if m.is_dir():
                    continue
                if stat.S_ISLNK(m.external_attr >> 16):
                    raise ValueError(f"Unexpected ZIP symlink: {m.filename}")
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as src, path.open("xb") as out:
                    shutil.copyfileobj(src, out)
    else:
        with tarfile.open(archive, "r:gz") as t:
            for m in t:
                path = safe_member(root, m.name)
                if m.isdir():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                if m.issym():
                    if safe_member(path.parent, m.linkname).parent != path.parent or m.linkname in ("", "."):
                        raise ValueError(f"Unsafe library alias: {m.linkname}")
                    links.append((path, m.linkname))
                elif m.isfile():
                    with t.extractfile(m) as src, path.open("xb") as out:
                        shutil.copyfileobj(src, out)
                    path.chmod(0o755 if m.mode & 0o111 else 0o644)
                else:
                    raise ValueError(f"Unexpected TAR member: {m.name}")
    for path, target in links:
        path.symlink_to(target)


def runtime_asset():
    arch = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(arch, arch)
    key = (platform.system(), arch)
    if key not in RUNTIMES:
        raise ValueError(f"No bundled runtime for {key}. Supply a compatible llama-server using --server PATH.")
    suffix, size, sha = RUNTIMES[key]
    name = f"llama-{TAG}-bin-{suffix}"
    return {"filename": name, "bytes": size, "sha256": sha,
            "url": f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{name}"}


def find_server(root):
    name = "llama-server.exe" if os.name == "nt" else "llama-server"
    matches = list(root.rglob(name))
    if len(matches) != 1 or not matches[0].is_file():
        raise ValueError(f"Expected exactly one {name} in {root}.")
    return matches[0]


def install_runtime(cache, asset, offline):
    directory = cache / ("runtime-" + asset["sha256"][:16])
    if not directory.exists():
        archive = get_file(cache, asset, offline)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp) / "runtime"
            stage.mkdir()
            unpack(archive, stage)
            find_server(stage)
            stage.rename(directory)
    return find_server(directory)


def launch(server, model, args):
    addr = ("127.0.0.1", args.port)
    with socket.socket() as probe:
        try:
            probe.bind(addr)
        except OSError as exc:
            raise ValueError(f"Cannot use localhost port {args.port}. Choose another with --port.") from exc
    url = f"http://127.0.0.1:{args.port}"
    command = [str(server), "-m", str(model), "--host", addr[0], "--port", str(addr[1]),
               "--threads", str(args.threads), "--threads-batch", str(args.threads),
               "--ctx-size", "2048", "--parallel", "1", "--device", "none", "-ngl", "0",
               "--offline", "--jinja", "--reasoning", "off", "--chat-template-kwargs",
               '{"enable_thinking":false}', "--cors-origins", "localhost", "--temp", "0", "--seed", "42"]
    if args.model == "kimi-vl":
        command.append("--no-repack")
    print(f"Loading {model.name} on {args.threads} CPU thread(s) …", flush=True)
    local_http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with subprocess.Popen(command) as proc:
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited with status {proc.returncode}. See its message above.")
                try:
                    with local_http.open(url + "/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (OSError, ValueError):
                    pass
                time.sleep(0.3)
            else:
                raise RuntimeError("llama-server did not become ready within 5 minutes.")
            print(f"Chat is ready at {url}/ . Press Ctrl+C here to stop.", flush=True)
            if not args.no_browser:
                webbrowser.open(url + "/")
            if proc.wait() != 0:
                raise RuntimeError(f"llama-server exited with status {proc.returncode}.")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", choices=MODELS, default="qwen-2b", help="pinned text model")
    p.add_argument("--cache-dir", "--cache", type=Path, default=Path.home() / ".cache" / "local-model-lab",
                   help="directory for weights and runtime files")
    p.add_argument("--server", help="optional path or command for an existing compatible llama-server")
    p.add_argument("--offline", action="store_true", help="require all files to be available locally")
    p.add_argument("--no-browser", action="store_true", help="print the URL without opening it")
    p.add_argument("--port", type=int, default=8765, help="localhost port")
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1), help="CPU threads")
    args = p.parse_args()
    if not 0 < args.port < 65536 or args.threads < 1:
        p.error("port must be 1–65535 and threads must be positive")
    assets = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf-8"))
    model = next(a for a in assets if a["filename"] == MODELS[args.model])
    cache = args.cache_dir.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if args.server:
        executable = shutil.which(str(Path(args.server).expanduser()))
        if not executable:
            raise ValueError(f"Could not find executable {args.server!r}.")
        server = Path(executable).resolve()
    with cache_lock(cache):
        if not args.server:
            runtime = runtime_asset()
            print(f"Runtime archive: {runtime['bytes']:,} bytes. Model file: {model['bytes']:,} bytes.", flush=True)
            server = install_runtime(cache, runtime, args.offline)
        else:
            print(f"Model file: {model['bytes']:,} bytes.", flush=True)
        weights = get_file(cache, model, args.offline)
    launch(server, weights, args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, http.client.HTTPException, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(f"Local chat could not start: {exc}", file=sys.stderr)
        sys.exit(1)
