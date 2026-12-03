#!/usr/bin/env python3
"""Prepare or run an unprivileged, one-vCPU, 8192 MiB User-Mode Linux guest."""
import argparse
import hashlib
import json
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import uuid
from pathlib import Path

PACKAGE = "user-mode-linux_6.12um1+b22_amd64.deb"
BASE = "https://deb.debian.org/debian/pool/main/u/user-mode-linux/"
SHA256 = "6930e97133531bab93f83b6d691a94f5872505d8f5d88c1f3f1296da0820a3a0"


class Archive:
    """Minimal Linux newc cpio writer. Regular files use one link each."""
    def __init__(self, stream):
        self.stream = stream
        self.inode = 0

    def add(self, name, mode, data=b"", major=0, minor=0):
        self.inode += 1
        name = name.encode() + b"\x00"
        fields = (self.inode, mode, 0, 0, 1, 0, len(data), 0, 0, major, minor, len(name), 0)
        self.stream.write(b"070701" + b"".join(f"{n:08x}".encode() for n in fields) + name)
        self.stream.write(b"\x00" * (-self.stream.tell() % 4))
        self.stream.write(data)
        self.stream.write(b"\x00" * (-self.stream.tell() % 4))


def prepare(args):
    build = args.build.resolve()
    build.mkdir(parents=True, exist_ok=True)
    server = args.llama_dir.resolve() / "llama-server"
    if not server.is_file():
        raise ValueError(f"no llama-server in {server.parent}")
    deb = build / PACKAGE
    if not deb.exists():
        urllib.request.urlretrieve(BASE + PACKAGE, deb)
    if hashlib.sha256(deb.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Debian package checksum mismatch: {deb}")
    subprocess.run(["dpkg-deb", "-x", deb, build / "kernel"], check=True)
    source = Path(__file__).with_name("init.c").resolve()
    subprocess.run(["gcc", "-Wall", "-Wextra", "-static", "-Os", "-s", source, "-o", build / "init"], check=True)
    python = Path("/usr/bin/python3")
    stdlib = Path("/usr/lib/python3.13")
    if not stdlib.is_dir() or python.resolve().name != "python3.13":
        raise ValueError("this recipe requires Debian 13 amd64 with system Python 3.13")
    files = {"init": build / "init", "usr/bin/python3": python}
    for path in stdlib.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            files[str(path).lstrip("/")] = path
    binaries = [python, server, *server.parent.glob("libggml-cpu-*.so"), *stdlib.glob("lib-dynload/*.so")]
    for binary in binaries:
        output = subprocess.check_output(["ldd", binary], text=True)
        if "not found" in output:
            raise ValueError(f"missing shared library for {binary}: {output}")
        for path in re.findall(r"\s(/\S+) \(0x", output):
            dep = Path(path)
            if not dep.is_relative_to(server.parent):
                files[path.lstrip("/")] = dep
    directories = {"dev", "proc", "sys", "tmp", "host", "out", "etc"}
    for name in files:
        directories.update(str(p) for p in Path(name).parents if str(p) != ".")
    with (build / "base.cpio").open("wb") as stream:
        ar = Archive(stream)
        for name in sorted(directories):
            ar.add(name, stat.S_IFDIR | 0o755)
        ar.add("dev/console", stat.S_IFCHR | 0o600, major=5, minor=1)
        ar.add("dev/null", stat.S_IFCHR | 0o666, major=1, minor=3)
        for name, path in sorted(files.items()):
            ar.add(name, stat.S_IFREG | 0o755, path.read_bytes())
        ar.add("guest8-exec.py", stat.S_IFREG | 0o644,
               b"import json, os\nwith open('/guest8-args') as f: args=json.load(f)\nos.execv(args[0],args)\n")
        ar.add("TRAILER!!!", 0)
    print("Prepared", build)


def run(args):
    build = args.build.resolve()
    share = args.share.resolve(strict=True)
    if not share.is_dir() or any(c.isspace() or c in ',\x00"' for c in str(share)):
        raise ValueError("Use a share directory without whitespace, quotes or commas for the UML kernel command line")
    out = args.output_dir.resolve()
    rel = out.relative_to(share)
    if not rel.parts or "\n" in str(rel):
        raise ValueError("Place the guest output in a subdirectory of --share")
    out.mkdir(exist_ok=True, parents=True)
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("Supply a guest executable and arguments after --")
    # Use a temporary initramfs so concurrent runs can use their own argv and output mount.
    with tempfile.TemporaryDirectory(prefix="guest8-") as work:
        scratch = Path(work)
        image = scratch / "guest.cpio"
        shutil.copyfile(build / "base.cpio", image)
        with image.open("ab") as stream:
            ar = Archive(stream)
            ar.add("guest8-args", stat.S_IFREG | 0o644, json.dumps(command).encode())
            ar.add("guest8-output", stat.S_IFREG | 0o644, ("/" + str(rel)).encode())
            ar.add("TRAILER!!!", 0)
        kernel = build / "kernel/usr/bin/linux.uml"
        cmd = [kernel, "mem=8192M", "umid=" + uuid.uuid4().hex[:10], f"uml_dir={scratch}",
               f"initrd={image}", f"hostfs={share}", "con=null", "con0=fd:0,fd:1", "ssl=null"]
        status = None
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
                match = re.search(rb"^GUEST_PROCESS_EXIT=(\d+)", line)
                if match:
                    status = int(match[1])
        if status is None or proc.returncode:
            raise RuntimeError(f"Guest failed to report normal shutdown (kernel exit {proc.returncode})")
        return status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    prep = subs.add_parser("prepare", help="download pinned UML kernel and build the initramfs")
    prep.add_argument("--build", required=True, type=Path)
    prep.add_argument("--llama-dir", required=True, type=Path, help="unpacked CPU runtime directory")
    boot = subs.add_parser("run", help="boot guest and execute a supplied program")
    boot.add_argument("--build", required=True, type=Path)
    boot.add_argument("--share", required=True, type=Path, help="host directory mounted read-only at /host")
    boot.add_argument("--output-dir", required=True, type=Path, help="host subdirectory writable at /out")
    boot.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    try:
        return prepare(args) if args.action == "prepare" else run(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
