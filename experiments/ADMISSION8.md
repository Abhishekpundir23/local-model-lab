# When should Kimi keep a newly read expert?

Kimi's live CPU streamer read **43.0% fewer expert bytes per generated token** on a seed-packet question and **48.2% fewer** on a bicycle repair ticket. Keeping an expert only after it had appeared recently brought the complete text onto the screen about 6.5 seconds sooner on each task. All eight streamed outputs matched the ordinary mmap reference token for token. [Preregistered plan and expected answers](../results/kimi-admission-live-plan.json) · [Raw commands, CSV counters, full text and timings](../results/kimi-admission-live-trial.json)

| Task | Cache admission | Prefill expert reads (GiB) | Decode expert reads (MiB/token) | First visible text (s) | Complete visible answer (s) | Process exit (s) | Decode (tokens/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Seed packet | Every miss | 56.31 | 668.08 | 27.84 | 33.64 | 33.80 | 3.15 |
| Seed packet | Seen within eight tokens | 38.22 | 380.54 | 23.11 | 27.14 | 27.31 | 4.47 |
| Repair ticket | Every miss | 54.11 | 638.88 | 26.83 | 30.96 | 31.19 | 3.38 |
| Repair ticket | Seen within eight tokens | 36.38 | 330.79 | 21.69 | 24.41 | 24.56 | 5.11 |

Each row gives the median of two fresh processes. Both repetitions of each pair gave the same read counts, and the candidate finished sooner in all four pairs. The 94-token seed prompt emitted 19 tokens and the 92-token repair prompt emitted 15. All ten runs stopped naturally with the exact required answer.

```text
Variety: Sugar Ann peas | Depth: 2 cm | Spacing: 8 cm
Part: rear wheel | Bin: blue bin | Tag: R-17
```

**When the weights fit in RAM, ordinary mmap was faster here.** Its single run per task displayed the full answers in 8.89 and 7.99 seconds and peaked at 8.80 and 8.73 GiB process RSS. Both streaming arms peaked near 3.93 GiB with zero swap. The candidate staged up to 36.09 MiB of temporary expert payload in addition to the 2 GiB retained cache. The run did not establish consumer storage speeds or the time to answer on a physical 8 GiB PC.

## How the cache decides

A single token in Kimi-VL-A3B-Instruct selects six experts in each of 26 routed layers. When a weight is missing from RAM, the streamer must fetch it for the current computation. Keeping every fetched weight can evict an expert that the model will need again soon. This test compares two ways to spend the same 2 GiB of expert-cache space.

* **Segmented LRU** puts every newly read expert in a probationary list. A hit moves it into a protected list with room for up to 80% of the cache.
* **Eight-token admission** uses the same two lists. A miss only earns a place in the cache if that layer selected the same expert during the preceding eight forward tokens. The engine still reads all weights needed for the current token. It releases a bypassed expert's temporary pages when its layer has finished using them.

The earlier replay on two 96-step route traces predicted 30.5% fewer decode bytes for editing and 25.2% for coding. It used recorded routes from stock llama.cpp and counted encoded weights. This live experiment uses the patched BigMoeOnEdge executable, counts bytes in its aligned direct-I/O reader and tests two new prompts. The engine pins weights through their layer computation, and its graph can skip the last layer's expert routing for prompt positions whose logits are unused. [Archived replay with offline reproducer](../results/kimi-admission8-replay-dec07.json)

## Measurement

Both streamed arms use four CPU compute threads, four reader threads, greedy decoding, a 512-token context and a 40-token answer cap. Prompt tokens are processed one at a time so the eight-token window has a precise meaning through the transition into generation. Each run starts a fresh process and requests eviction of the model from the OS file cache. Lower storage caches can persist. The CPU is an AMD EPYC 9V74 in a cloud environment limited to 16 GiB of RAM and four CPU cores' worth of quota. The host has zero configured swap devices.

The primary test compares aligned expert bytes per emitted generation step within each pair of repetitions. It requires a median reduction of at least 5% on each task and identical ordered output token IDs to the same-weight ordinary mmap reference. First visible time runs from process launch to the first non-whitespace answer text. Last visible time marks the final text update. Process-exit time also includes shutdown. These are distinct from the runtime's internal decode rate. Physical SSD traffic is unobserved.

## Reproduce on Linux x86-64

Prepare the pinned BigMoeOnEdge source and llama.cpp fork with the two [baseline Kimi patches](KIMI-STREAM.md#reproduce-on-linux-x86-64). Set `KIT` to the absolute lab checkout and `MODEL` to the verified Kimi-VL-A3B-Instruct Q4_K_M GGUF. In the prepared BigMoeOnEdge source directory, apply both cache patches and build the executable.

```sh
git apply "$KIT/experiments/kimi-segmented-cache.patch"
git apply "$KIT/experiments/kimi-slru8.patch"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBMOE_BUILD_TESTS=ON \
  -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=OFF \
  -DGGML_CCACHE=OFF -DGGML_LLAMAFILE=OFF
cmake --build build --target bmoe-cli bmoe_segmented_cache_test -j2
ctest --test-dir build -R '^segmented_cache$' --output-on-failure
ENGINE="$PWD/build/cli/bmoe-cli"
```

For a direct comparison on a different machine with that build, run the following once per prompt in a fresh directory. Substitute `wheel_ticket` for `seed_packet` to select the other document. The two JSON files retain the answers, IDs, counters and timings. The reference command uses ordinary memory mapping and needs enough RAM for its working set. Use both policy orders across repeated runs as specified in the plan.

```sh
CASE=seed_packet
PROMPT=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompts"][sys.argv[2]]["message"])' "$KIT/results/kimi-admission-live-plan.json" "$CASE")
for policy in slru slru8; do
  python3 "$KIT/experiments/measure_stream.py" "$ENGINE" "$MODEL" stream "$PROMPT" \
    --threads 4 --ubatch 1 --cache-mib 2048 --cache-policy "$policy" \
    --generate 40 --drop-file-cache --out "$CASE-$policy.json"
done
python3 "$KIT/experiments/measure_stream.py" "$ENGINE" "$MODEL" resident "$PROMPT" \
  --threads 4 --ubatch 1 --generate 40 --drop-file-cache --out "$CASE-mmap.json"
```

The original run used the following commands in the lab checkout. Set `RUN_DIR` to a fresh output directory. The runner checks the exact executable SHA-256 and plan. The commands above accept separately compiled executables.

```sh
python3 -B experiments/admission_trial.py --plan results/kimi-admission-live-plan.json \
  --plan-sha256 6f6554b683f84c722bfd13b809f00ce9874feb11d50d2279a5a98a30ea501af2 \
  --engine "$ENGINE" --model "$MODEL" --raw-dir "$RUN_DIR"
python3 -B experiments/admission_summary.py --plan results/kimi-admission-live-plan.json \
  --raw-dir "$RUN_DIR" --out ./my-admission-trial.json
```
