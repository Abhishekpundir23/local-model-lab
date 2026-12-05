# Can a reuse prediction cut Kimi expert reads at 2 GiB?

**Yes for three of the four held-out prompts under our 5% threshold.** At the same 2 GiB expert-cache budget, SRRIP saved 49.9 MiB of expert reads per output token on the water-meter task, 25.5 MiB on the theatre booking, 22.6 MiB on the scorecard and 2.4 MiB on the seed label. All 16 streamed answers matched their ordinary resident references token for token. Both streamers peaked at about 4.15 GiB of process RSS. [All 20 runs, exact bytes per token, answers and timings](../results/kimi-srrip-trial.json)

| Held-out task | Decode reads in MiB/token, LRU → SRRIP | Fewer bytes | First visible text in seconds, LRU → SRRIP | Complete answer in seconds, LRU → SRRIP | Paired wall-time saving |
|---|---:|---:|---:|---:|---:|
| Water-meter log | 410.0 → 360.1 | 12.2% | 13.85 → 13.11 | 19.22 → 18.23 | 5.1% |
| Theatre booking | 333.5 → 308.1 | 7.6% | 13.74 → 13.05 | 18.89 → 18.00 | 4.5% |
| Final scorecard | 358.0 → 335.5 | 6.3% | 12.82 → 13.25 | 17.65 → 17.83 | −0.9% |
| Seed-packet label | 371.7 → 369.3 | 0.7% | 14.74 → 13.68 | 20.68 → 19.30 | 6.5% |

Times in seconds are medians of two fresh processes. For each prompt and policy, the exact byte totals repeated across both runs. All four answers stopped naturally after 23–26 tokens. Three met the strict single-line rubric. On the fourth the model wrote “Dwarf Beans” for the requested “dwarf bean” and gave the correct depth and spacing. The alternate policy preserved that wording as well.

The timing test also passed on three prompts, with a different exception. On the scorecard the model read 6.3% fewer expert bytes during generation but finished slightly later. On the seed label a 0.7% change in generation reads accompanied the largest wall-time saving. Prefill alone requested 22.9–26.2 GiB of expert data across the SRRIP runs. A short answer spends much of its time before the first word, and two timing repetitions cannot isolate the cause of a wall-time change.

**Implication for a low-end PC.** Even after the savings, the engine still requested 308–369 MiB of expert reads per generated token on these prompts. At three tokens per second, the combined reader and storage path would have to deliver roughly 924–1,108 MiB/s during generation. This estimate concerns bytes returned to the engine. A consumer SSD's physical reads and cache behavior require measurement on that machine. The open question is whether a laptop at this cache size can turn those saved bytes into shorter waits on longer conversations.

## How the policies differ

Kimi-VL-A3B-Instruct selects six experts in each of 26 routed layers. With a 2 GiB expert cache, a missing expert has to be fetched before the CPU can use its weights. Ordinary LRU evicts the eligible expert used least recently. Static re-reference interval prediction (SRRIP) gives a newly fetched expert less protection than one requested again.

We adapted hit-priority SRRIP to the engine's global, byte-limited cache. A new demand gets priority value 2, a repeat demand gets 0, and 3 is eligible for eviction. If no eligible entry is at 3, the policy ages unpinned entries until one reaches 3. The least recently used entry breaks ties. Entries needed by the active computation stay pinned. Repeated routed IDs within a prompt microbatch can promote an expert. The implementation stores the four possible values in one byte per expert slot. It uses only requests already observed. The model's routing decisions and weight precision are the same in both arms. [Original RRIP paper](https://doi.org/10.1145/1815961.1815971) · [Engine patch](kimi-srrip.patch)

## What counted as a win

Before running the model, we fixed four new prompts, their answer rubrics, the run order, and two tests. The primary test required at least 5% fewer decode expert bytes per emitted token on at least three prompts, plus exact output-token parity for every stream. The secondary test required a shorter complete-answer time on at least three prompts, again with token parity. Each prompt had an ordinary resident mmap reference and two matched LRU/SRRIP pairs in opposite orders. All 20 requests started new processes. Per-prompt percentages use the median of the two within-pair percentage changes. [Frozen prompts and plan](../results/kimi-srrip-plan.json)

The host was a Linux x86-64 cloud machine with an AMD EPYC 9V74, four cores of CPU quota, a 16 GiB memory limit and no swap. Both stream arms used four compute threads, four expert I/O workers, anonymous dense weights, direct expert reads, a 512-token context, a 16-token microbatch, greedy decoding and a 64-token output limit. We requested eviction of the GGUF from the host file cache before each run. Direct I/O bypasses the host page cache for expert reads. Storage beneath the VM can still cache the data.

For **decode reads**, we sum the exact aligned byte counts for individual emitted tokens in the engine CSV, check the total against its rounded summary, and divide by output-token count. **Prefill reads** come from the same expert reader during prompt evaluation. Both measures exclude dense weights and file metadata. The process-wide filesystem counter covers different work. A physical SSD can service fewer bytes than the engine requests when other caches satisfy reads. **First visible text** is the first non-whitespace answer text from launch. **Complete-answer time** runs through process exit and includes initialization and prompt evaluation. The raw file retains the time of the last visible text update as well.

## Repeat the comparison

Prepare the pinned BigMoeOnEdge and llama.cpp source trees and apply the two baseline Kimi patches described in the [reproduction instructions](KIMI-STREAM.md#reproduce-on-linux-x86-64). Start from that baseline for this experiment. Set `KIT` to the absolute lab checkout and `MODEL` to the verified text GGUF. The following commands build the candidate, run its synthetic cache fixture and then run the full trial.

```sh
git apply "$KIT/experiments/kimi-srrip.patch"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBMOE_BUILD_TESTS=ON \
  -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=OFF \
  -DGGML_CCACHE=OFF -DGGML_LLAMAFILE=OFF
cmake --build build --target bmoe-cli bmoe_srrip_cache_test -j2
ctest --test-dir build -R '^srrip_cache$' --output-on-failure
ENGINE="$PWD/build/cli/bmoe-cli"
cd "$KIT"
python3 experiments/srrip_trial.py --engine "$ENGINE" --model "$MODEL" \
  --workdir ./my-srrip-runs --out ./my-srrip-trial.json
```

For a different Linux host, add `--replication` to record its actual memory, CPU quota and swap configuration. Full replication needs enough memory for the ordinary mmap controls. To measure only the two streaming policies on a smaller machine, run the per-prompt command below once with `lru` and once with `srrip`. Record the difference in host and storage conditions alongside the results.

```sh
python3 experiments/measure_stream.py "$ENGINE" "$MODEL" stream "$PROMPT" \
  --generate 64 --threads 4 --cache-mib 2048 --cache-policy srrip --drop-file-cache
```
