"""Build four desktop ZIPs and SHA256SUMS with Python 3.9+ and Go on PATH."""

import argparse
import hashlib
import os
from pathlib import Path
import plistlib
import stat
import subprocess
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
APP = "Local Model Lab"
MAC_BIN = f"{APP}.app/Contents/MacOS/local-model-lab"
TARGETS = [
    ("mac-arm64", "darwin", "arm64", MAC_BIN, f"{APP}.app on Apple silicon"),
    ("mac-x64", "darwin", "amd64", MAC_BIN, f"{APP}.app on an Intel Mac"),
    ("windows-x64", "windows", "amd64", f"{APP}.exe", f"{APP}.exe"),
    ("linux-x64", "linux", "amd64", "local-model-lab", "./local-model-lab in a terminal"),
]
PLIST = plistlib.dumps({
    "CFBundleName": APP,
    "CFBundleExecutable": "local-model-lab",
    "CFBundleIdentifier": "io.github.abhishekpundir23.local-model-lab",
    "CFBundlePackageType": "APPL",
    "CFBundleVersion": "3",
    "CFBundleShortVersionString": "0.1.2",
    "LSUIElement": True,
})
README = """Local Model Lab 0.1.2

This unsigned preview may be blocked by your operating system. Only open
software you trust. Source and build instructions are available at
https://github.com/Abhishekpundir23/local-model-lab/tree/main/desktop

1. Extract the ZIP and open {launch}.
2. In your browser, review the recommendation and click to start. The
   first download includes llama.cpp and Qwen3.5 2B or 4B (Q4_K_M).
   The runtime and model have their own licenses.
3. Chat locally. Check important answers. Use Quit to stop the app.

The files stay in ~/.cache/local-model-lab under your home directory
for offline reuse. Optional command-line flags for {binary} include
-plan to inspect the recommendation, -offline to use only saved files,
-cache-dir PATH to change the cache and -no-browser to skip opening a tab.
"""


def add(archive, name, data, mode=0o644):
    # Fixed timestamp, entry order and Unix permissions on every build host.
    entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    entry.create_system = 3
    entry.external_attr = (stat.S_IFREG | mode) << 16
    archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CGO_ENABLED="0", GOWORK="off", GOFLAGS="")
    goroot = subprocess.check_output(["go", "env", "GOROOT"], cwd=HERE, env=env, text=True)
    go_license = (Path(goroot.strip()) / "LICENSE").read_bytes()
    license_text = (HERE.parent / "LICENSE").read_bytes()
    checksums = []
    for label, system, arch, binary, launch in TARGETS:
        path = output / f"Local-Model-Lab-{label}.zip"
        print(f"Building {path}", flush=True)
        flags = "-s -w" + (" -H=windowsgui" if system == "windows" else "")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / Path(binary).name
            subprocess.run(
                ["go", "build", "-trimpath", "-buildvcs=false", f"-ldflags={flags}",
                 "-o", str(exe), "."],
                cwd=HERE, env=dict(env, GOOS=system, GOARCH=arch), check=True,
            )
            with zipfile.ZipFile(path, "w") as archive:
                add(archive, binary, exe.read_bytes(), 0o755)
                if system == "darwin":
                    add(archive, f"{APP}.app/Contents/Info.plist", PLIST)
                add(archive, "README.txt", README.format(binary=binary, launch=launch))
                add(archive, "LICENSE", license_text)
                add(archive, "GO-LICENSE", go_license)
        checksums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    (output / "SHA256SUMS").write_bytes("".join(checksums).encode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for ZIPs and checksums")
    build(parser.parse_args().output)
