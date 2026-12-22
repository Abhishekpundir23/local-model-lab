#!/usr/bin/env python3
"""Bundle the offline batch command for Linux x64 using an explicit file list."""
import argparse
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
FILES = ("LICENSE", "batch.py", "start.py", "sources.json",
         "experiments/guest8/queue_policy.py", "experiments/guest8/work_reuse.py")


def build(output):
    members = {"__main__.py": b"from batch import main\nmain()\n",
               "experiments/__init__.py": b"", "experiments/guest8/__init__.py": b""}
    members.update({name: (ROOT / name).read_bytes() for name in FILES})
    # Store without compression so checksums are independent of the zlib version.
    with zipfile.ZipFile(output, "x") as archive:
        for name, data in sorted(members.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    return hashlib.sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build(args.output), args.output.name)
