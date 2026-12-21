"""Build a Mac check kit from the two original 0.1.3 ZIPs and current checker source."""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import struct
import subprocess
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "Local Model Lab Mac Check/"
COMMAND = "Run Mac Check.command"


def add(z, name, data, mode=0o644):
    entry = zipfile.ZipInfo(BASE + name)
    entry.create_system = 3
    entry.external_attr = (stat.S_IFREG | mode) << 16
    z.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)


def build(packages, output):
    sums = (ROOT / "results/desktop-0.1.3/SHA256SUMS").read_text()
    expected = {name: digest for digest, name in (line.split() for line in sums.splitlines())}
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        path = Path(stage) / "kit.zip"
        with zipfile.ZipFile(path, "x") as kit:
            add(kit, COMMAND, (HERE / COMMAND).read_bytes(), 0o755)
            add(kit, "README.txt", (HERE / "README.md").read_bytes())
            for arch, target, cpu in (("arm64", "arm64", 0x0100000C), ("amd64", "x64", 0x01000007)):
                original = packages / f"Local-Model-Lab-mac-{target}.zip"
                if hashlib.sha256(original.read_bytes()).hexdigest() != expected[original.name]:
                    raise ValueError(f"Unexpected release archive {original.name}")
                with zipfile.ZipFile(original) as archive:
                    for member in archive.infolist():
                        add(kit, arch + "/" + member.filename, archive.read(member),
                            stat.S_IMODE(member.external_attr >> 16))
                checker = Path(stage) / "check"
                env = dict(os.environ, CGO_ENABLED="0", GOOS="darwin", GOARCH=arch,
                           GOWORK="off", GOPROXY="off", GOFLAGS="")
                subprocess.run(["go", "build", "-trimpath", "-buildvcs=false", "-ldflags=-s -w",
                                "-o", str(checker), "."], cwd=HERE, env=env, check=True)
                data = checker.read_bytes()
                if struct.unpack_from("<II", data) != (0xFEEDFACF, cpu):
                    raise ValueError(f"Wrong checker architecture for {arch}")
                add(kit, arch + "/check", data, 0o755)
        with zipfile.ZipFile(path) as check:
            if check.testzip() is not None:
                raise ValueError("Corrupt output")
        if output.exists():
            raise FileExistsError(output)
        path.rename(output)
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.packages.resolve(), args.output.resolve())
