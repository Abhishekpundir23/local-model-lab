# Test with a Linux kernel managing 8 GiB of guest RAM

This optional recipe boots User-Mode Linux with `mem=8192M`, one virtual CPU and zero swap. It runs the same local inference benchmark and writes the JSON report back to the host. The guest includes a minimal Python runtime. Its kernel reports approximately 7.84 GiB of usable total memory after boot-time reservations. A home desktop also spends memory on its display server and other applications. Throughput here depends on the host CPU, host filesystem and UML overhead.

## Requirements

Use an x86-64 Debian 13 host with its system Python 3.13, the standard library and dynamic extensions, GCC, static glibc (`libc6-dev`), `dpkg-deb`, `ldd` and an unpacked Linux x64 CPU release of llama.cpp with its shared libraries. The test used llama.cpp build 12939. The host must allow ptrace syscall emulation and executable mappings on tmpfs. UML uses the host's RAM on demand. Running a model needs enough free host memory to back the guest pages, plus host filesystem caching. Preparing the guest downloads about 35 MB. The unpacked package and initramfs use several hundred MB of disk.

## Run the benchmark

These commands assume the host directory you share contains this project at its root, with the llama.cpp release in `llama/` and the GGUF in `models/`. Adjust those two paths for your layout. Place the build directory on any filesystem with enough space. The output directory must be a subdirectory of the share. UML requires the shared directory path to contain no spaces, quotes or commas.

```sh
python3 experiments/guest8/guest8.py prepare --build ./guest-build --llama-dir ./llama
python3 experiments/guest8/guest8.py run --build ./guest-build --share . --output-dir ./guest-results \
  -- /host/llama/llama-server --version
python3 experiments/guest8/guest8.py run --build ./guest-build --share . --output-dir ./guest-results \
  -- /usr/bin/python3 /host/bench.py --server /host/llama/llama-server \
  --model /host/models/Qwen3.5-2B-Q4_K_M.gguf --threads 1 --context 2048 \
  --runs 1 --out /out/qwen-2b-guest.json > guest-boot.log
```

The host receives `guest-results/qwen-2b-guest.json`. To repeat the run, use a fresh JSON filename. The host wrapper propagates the guest command's exit status and records the memory counters, kernel version and process exit in the console log. The read-only `/host` mount contains the shared directory. Only the selected output subdirectory mounts read-write at `/out`.

The guest uses hostfs for model files. On the tested kernel, a 4 KiB aligned direct-read probe failed at `open(O_RDONLY | O_DIRECT)` with `EINVAL`. Use buffered file access and record the loader's actual I/O path from the server log. Normal opening of the GGUF, guest loopback, Python, runtime loading and JSON export were checked.

## Kernel provenance

The installer verifies the AMD64 package SHA-256 before extraction. The kernel reports `6.12.113`. Debian lists the UML packaging source as `6.12um1` and the Linux kernel source as `6.12.113-1`. Source archive digests below come from Debian's signed source manifests. The setup uses the built Debian kernel. [UML binary and packaging source](https://deb.debian.org/debian/pool/main/u/user-mode-linux/) · [UML packaging manifest](https://deb.debian.org/debian/pool/main/u/user-mode-linux/user-mode-linux_6.12um1.dsc) · [Linux source manifest](https://deb.debian.org/debian/pool/main/l/linux/linux_6.12.113-1.dsc)

| File | SHA-256 |
|---|---|
| user-mode-linux_6.12um1+b22_amd64.deb | `6930e97133531bab93f83b6d691a94f5872505d8f5d88c1f3f1296da0820a3a0` |
| user-mode-linux_6.12um1.tar.xz | `82c36c8062908b0a266c385bed167b6c09f38828fafc8241685831f4e3d70c22` |
| linux_6.12.113.orig.tar.xz | `2efc477744741f5d580a199ee79c251abb01f899759c621d1af0c3d361380821` |
| linux_6.12.113-1.debian.tar.xz | `e2d62aaf6d3771dce7116feea9c419b47d6bbf8cb957153896fbbc276f2a54f9` |
