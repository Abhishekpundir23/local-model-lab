# Stream Kimi text inference on a CPU

This CPU experiment keeps a bounded cache of Kimi-VL-A3B-Instruct's routed feed-forward weights in RAM and reads missing experts from its 10.6 GB GGUF. It uses all six experts selected by each of 26 routed layers. Shared experts and other dense weights stay available on every step. The tuned path produced the same 129 greedy token IDs as the resident reference across three prompts. These tests cover text and use the same quantized checkpoint on both paths. Image input would require its separate vision component.

## Try it on Linux x86-64

From the extracted kit, enter one short question in quotes. First launch requires Python 3.9+, C and C++17 compilers, CMake 3.21+, Ninja, GNU patch and OpenSSL development headers. On Ubuntu 24.04 these build packages are `build-essential cmake ninja-build patch libssl-dev`. The launcher caches two verified source archives (39.5 MB), compiles two jobs at a time, and verifies the 10.54 GB text model. Allow at least 11.5 GB of free disk space for first setup. A model already downloaded by `start.py --model kimi-vl` in the same cache is reused.

```sh
python3 stream_kimi.py 'A shop sells four notebooks at 35 rupees each. What is the total? Give only the number.'
```

The default is one 512-token conversation, a 64-token output cap, up to four CPU threads and a 2,048 MiB expert cache. Answers appear as they are generated in a terminal. Redirecting stdout saves the complete answer. On a slow storage device, allow time for initialization and the first word. Reuse the installation offline or select the configuration exercised in the eight-GiB guest:

```sh
python3 stream_kimi.py --offline --cache-mib 0 --buffered 'Write one sentence explaining what a public library does.'
```

For document questions, `--ubatch 64` lets the engine process up to 64 prompt tokens together. The default is 16. This setting controls how often the streamer reloads an expert while reading the input. Generation still processes one token at a time. [Document comparison in an 8 GiB guest](guest8/PREFILL-BATCH.md)

`--buffered` lets the OS cache expert reads on filesystems without direct I/O. A nonzero explicit cache must be at least 1,500 MiB. Choose a drive using `--cache-dir PATH`, change the output cap with `--tokens N`, or reuse a compatible locally patched binary with `--engine /path/to/bmoe-cli`. By default, sources, the native binary and weights live in `~/.cache/local-model-lab`. The first verification reads the full weight file. The launcher checks its inode, byte count, modification time and change time on subsequent launches and verifies an altered file again. [Launcher](../stream_kimi.py)

## What we measured

The host had a 16 GiB cgroup, four CPU cores' worth of quota, four compute threads, no active swap device, and no GPU. Each case started a new process, reserved a 512-token context, used a 16-token microbatch and requested file-cache eviction on the target GGUF before timing. The reference also used the modified loader. The streaming process used direct reads from the GGUF, four I/O workers, a 2,048 MiB expert cache and anonymous memory for dense weights. The hardware and storage in this cloud workspace differ from a home PC's. [Machine details, prompts, token IDs, answers and measurement settings](../results/kimi-expert-stream.json)

| Prompt | Output tokens | Reference / stream peak RSS, GiB | Reference / stream first token, s | Reference / stream total wall, s | Reference / stream decode, tok/s |
|---|---:|---:|---:|---:|---:|
| Four notebooks at 35 rupees each | 1 | 7.35 / 4.14 | 3.55 / 7.52 | 3.64 / 7.68 | — |
| Power outage at the library | 64 | 8.14 / 4.13 | 4.26 / 9.12 | 8.32 / 24.01 | 16.01 / 4.28 |
| Troubleshoot an old laptop | 64 | 8.15 / 4.15 | 3.89 / 7.14 | 7.67 / 19.29 | 17.10 / 5.26 |

Both longer responses hit the 64-token generation limit. The timings cover the indicated prefixes. The notebook answer was the complete response `140`. Peak RSS comes from Linux `wait4` and includes initialization. The first-token timer runs from starting the process to receiving its first generation event. Total wall time runs through process exit. Decode speed uses the engine's generation timing. Each cell has one observation.

Library generation issued 22,758 MiB of expert reads, about 356 MiB per output token. Laptop troubleshooting issued 21,390 MiB, about 334 MiB/token. The streamer's output confirmed direct I/O for the expert reader on this filesystem. Direct I/O can still benefit from hardware or virtualized storage caches. Process RSS excludes the OS's unmapped file cache. Transfers initiated by the guest and the data actually read from physical media can differ.

The loader mattered even for a one-token answer. With the upstream eager Linux mmap policy, the same arithmetic request and 2 GiB cache peaked at 12.15 GiB RSS. The variant below disables whole-model prefetch, which otherwise requests Linux `MAP_POPULATE` and `MADV_WILLNEED` before expert streaming begins. The same request then peaked at 4.14 GiB. Both patches are specific to the revisions listed below. [Upstream loader](https://github.com/Helldez/llama.cpp/blob/5236140e514d5ceef2b801815b3ba9330f19732e/src/llama-model.cpp) · [Linux mmap implementation](https://github.com/Helldez/llama.cpp/blob/5236140e514d5ceef2b801815b3ba9330f19732e/src/llama-mmap.cpp) · [Upstream streaming and cache implementation](https://github.com/masterofrisk/bigmoeonedge/tree/8c8c8f1840a45a2728ff8e4f81cf4cf7f5d628b6/core/src/moe)

## Eight GiB guest test

In a separate test, a Linux 6.12.113 User-Mode Linux guest booted with 8 GiB RAM, one virtual CPU, and zero swap. It completed two prompts with the lazy loader, zero explicit expert cache, four I/O workers, 512-token context and buffered expert reads. Zero explicit cache still allows Linux to keep file pages in memory. The process peaked at 2.65 GiB RSS in each run. The guest kernel also manages a file cache within its 8 GiB allocation, and hostfs can serve reads from the host's cache.

| Guest prompt | Output tokens | First token, s | Total wall, s | Decode, tok/s | Expert reads during generation |
|---|---:|---:|---:|---:|---:|
| Extract Tuesday pickup instructions | 13 | 34.89 | 39.21 | 3.07 | 11,074 MiB |
| Write a library power outage notice | 64 | 20.47 | 39.51 | 3.40 | 54,516 MiB |

The pickup response finished with the requested information, “On Tuesday, pick up at Room B at 3 pm.” All 64 token IDs in the library response matched the host's ordinary resident reference, in the same order. That response reached the configured output limit mid-sentence. These guest measurements came from sequential cases with uncontrolled host storage caches. They establish the ability to perform the inference under a guest memory budget. Actual low-end PC performance depends on its CPU and storage. [Pickup measurement](../results/kimi-guest8-notice.json) · [Library measurement](../results/kimi-guest8-library.json) · [Host reference IDs](../results/kimi-expert-stream.json)

The guest's hostfs rejected direct I/O with `EINVAL`. A trial using a 2 GiB explicit expert cache also stopped with a host-side UML mapping error around 4.1 GiB of guest process RSS. The UML diagnostic listed host memory pressure and the mapping-count limit as possible causes. The host recorded no OOM kill and its mapping-count limit was 65,530. The specific cause remains unresolved. The successful guest measurements above use buffered reads and no explicit cache. [Guest setup and direct I/O check](guest8/README.md)

## Reproduce on Linux x86-64

Use a C++17 compiler, Git, CMake 3.21 or newer, Ninja, Python 3 and OpenSSL development files. Start in the root of this kit. Set `MODEL` to the local text GGUF. The measured artifact has SHA-256 `74e9aa21a6a6e90d6ff56b7ec311f830a0b6cf88ff7dababacc8f34c867bde1e`. The model can be downloaded once and reused offline. [Pinned GGUF](https://huggingface.co/mradermacher/Kimi-VL-A3B-Instruct-GGUF/blob/52ec8280832d20673c0f6de9e040fce5eaa9c005/Kimi-VL-A3B-Instruct.Q4_K_M.gguf) · [Moonshot's model card](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct)

```sh
KIT="$PWD"
git init bigmoe-kimi
cd bigmoe-kimi
git remote add origin https://github.com/masterofrisk/bigmoeonedge.git
git fetch --depth 1 origin 8c8c8f1840a45a2728ff8e4f81cf4cf7f5d628b6
git checkout --detach FETCH_HEAD
git submodule update --init --depth 1 third_party/llama.cpp
test "$(git -C third_party/llama.cpp rev-parse HEAD)" = 5236140e514d5ceef2b801815b3ba9330f19732e

git apply "$KIT/experiments/bigmoe-kimi.patch"
git -C third_party/llama.cpp apply "$KIT/experiments/llama-lazy-mmap.patch"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBMOE_BUILD_TESTS=OFF \
    -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CCACHE=OFF -DGGML_LLAMAFILE=OFF
cmake --build build --target bmoe-cli -j2
```

Build on the machine that will run inference because the CPU kernels are compiled for its supported instruction set. The first patch registers the `deepseek2` split-projection layout used in this Kimi file and reports generated token IDs. The separate patch to the llama.cpp dependency uses demand paging for the experimental binary. Other models using the same architecture label require their own validation.

For interactive output from the tested mode, run the following command from the build checkout. The CLI supports Windows in upstream releases. These patches and commands were tested on Linux.

```sh
build/cli/bmoe-cli -m "$MODEL" --chatml -t 4 -c 512 --ubatch 16 -n 64 \
    --temp 0 --moe-stream --cache-mb 2048 --io-threads 4 --dense-weights anon \
    -p 'Write a short notice that the library closes early today.'
```

To record the measurements and check exact output IDs on another prompt, run both modes on a machine that can complete the reference. Run just the stream command to try the smaller configuration.

```sh
prompt='A shop sells four notebooks at 35 rupees each. What is the total? Give only the number.'
for mode in resident stream; do
    python3 "$KIT/experiments/measure_stream.py" build/cli/bmoe-cli "$MODEL" \
        "$mode" "$prompt" --generate 64 --drop-file-cache > "$mode.json" || exit 1
done
python3 - <<'PY'
import json
from pathlib import Path
ids = [json.loads(Path(f"{mode}.json").read_text())["output_token_ids"]
       for mode in ("resident", "stream")]
if ids[0] != ids[1]:
    raise SystemExit("Token sequences differ")
print(f"{len(ids[0])} matching token IDs")
PY
```

To reproduce the guest library run, complete the [guest preparation steps](guest8/README.md) and run the command below from the kit root. It assumes the checkout above is at `bigmoe-kimi/`, the model is under `models/`, and the guest has the standard host C++ runtime libraries. The guest writes its report into the shared output directory.

```sh
python3 experiments/guest8/guest8.py run --build ./guest-build --share . --output-dir ./guest-results \
    -- /usr/bin/python3 /host/experiments/measure_stream.py \
    /host/bigmoe-kimi/build/cli/bmoe-cli /host/models/Kimi-VL-A3B-Instruct.Q4_K_M.gguf \
    stream 'A town library has lost power for the afternoon. Write a short, useful notice for visitors. Include what they can still do, how to return books, and when to check for updates.' \
    --threads 1 --generate 64 --cache-mib 0 --buffered --out /out/kimi-library.json
```

On a filesystem that rejects direct reads, `--buffered` on the measurement runner or `--no-odirect` on the CLI selects buffered expert reads. The dense loader independently tries direct I/O and falls back if the filesystem refuses it. File-backed cache usage and timing require fresh measurement in this mode.


### Matched ordinary mmap in the 8 GiB guest

In a separate boot we repeated the two guest prompts with the same patched loader and its ordinary mmap compute path. Both the 13-token answer and the 64-token prefix matched the streamer token for token. The ordinary path peaked at 7.69 GiB and 7.68 GiB RSS respectively. For the notice and library workloads, it took 45.81 s and 35.84 s total, versus 39.21 s and 39.51 s for explicit streaming. Library decode reached 4.83 tok/s through mmap and 3.40 tok/s through the streamer. The streamer reduced process memory, and the faster full response depended on the prompt. Each figure is one observation. The “resident” mode field is the runner's name for regular mmap inference. The guest can evict its clean mapped pages. [Lookup JSON](../results/kimi-guest8-mmap-notice.json) · [Library JSON](../results/kimi-guest8-mmap-library.json)

The included patches modify BigMoeOnEdge's architecture registry and token reporting, and its pinned llama.cpp dependency's memory-map initialization. Upstream license texts accompany the patches. [BigMoeOnEdge license](licenses/BigMoeOnEdge-LICENSE.txt) · [llama.cpp license](licenses/llama.cpp-LICENSE.txt)
