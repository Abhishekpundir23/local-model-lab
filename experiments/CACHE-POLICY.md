# Should Kimi keep frequently reused experts in RAM?

**At a 2 GiB expert cache, ordinary LRU gave the shorter median answer time on all three fresh prompts. At 4 GiB, segmented LRU gave the shorter time on all three.** The 4 GiB setting brought peak process memory to 6.14 GiB. This makes it a candidate for a 16 GB PC. We would keep ordinary LRU when only 2 GiB can be spared for experts. The response times here came from a cloud CPU.

Kimi-VL selects six of 64 experts in each of 26 layers for every generated token. When those weights share a small cache, the engine has to decide which expert to evict. Ordinary least-recently-used eviction (LRU) keeps the most recently requested experts. Our experimental segmented LRU (SLRU) gives experts a place in a protected list on a repeat demand. That list can occupy up to 80% of the explicit cache. Both policies use the full model and exactly the same weights.

## What happened on fresh prompts

All 24 streamed responses matched their same-prompt ordinary reference token for token and stopped naturally. The parcel answer gave the right counter and collection window (18 tokens). The train answer selected Cedar at 09:15 on platform 2 (14 tokens). The kitchen answer claimed there were 35 lunches before serving and 28 afterward (16 tokens). Three trays of five plus four extras gives 19, and serving seven leaves 12. Every configuration preserved the same error. [Plan, prompts and expected text](../results/kimi-cache-policy-plan.json) · [All answers, IDs, measurements and paired changes](../results/kimi-cache-policy-trial.json)

| Expert cache | Task | LRU → SLRU reads, MiB/output token | Change in reads | LRU → SLRU complete answer, s | Paired time change |
|---:|---|---:|---:|---:|---:|
| 2 GiB | Parcel pickup | 342.0 → 543.4 | +58.9% | 16.66 → 16.80 | +1.0% |
| 2 GiB | Kitchen count | 515.6 → 511.9 | −0.7% | 15.41 → 15.91 | +3.2% |
| 2 GiB | Train selection | 422.7 → 590.2 | +39.6% | 13.88 → 14.50 | +4.5% |
| 4 GiB | Parcel pickup | 145.0 → 139.8 | −3.6% | 13.80 → 12.05 | −12.7% |
| 4 GiB | Kitchen count | 182.2 → 185.4 | +1.8% | 12.65 → 10.91 | −13.7% |
| 4 GiB | Train selection | 195.1 → 153.7 | −21.2% | 12.58 → 11.02 | −11.7% |

Each absolute time is the median of two fresh processes. The paired time column takes the median of the two within-pair percentage changes. Read volumes repeated to the precision of the engine's counter. Both parcel and train showed the predicted reversal in reads. Kitchen showed a small reversal in the opposite direction.

**Why measure time to the full answer?** At 4 GiB on the kitchen question, segmented LRU read 1.8% more during generation and decoded slightly more slowly (7.00 versus 7.33 tokens/s). Its median prompt-processing time fell from 7.59 to 5.51 seconds. That saving was large enough for the answer to arrive sooner. Across all three prompts at 4 GiB the median prompt-processing time fell by 1.53–2.08 seconds. These are short answers and two repetitions per condition. Longer conversations and consumer SSDs may change which phase dominates.

Peak process RSS reached 4.14 GiB with a 2 GiB cache and 6.14 GiB with a 4 GiB cache. The ordinary references peaked at 8.32–8.51 GiB. These configurations need additional memory for the OS. An earlier 8 GiB guest completed generation with the explicit cache disabled. A physical 8 GB laptop running a desktop has yet to validate the two nonzero cache settings in this trial. [Prior guest results](KIMI-STREAM.md#eight-gib-guest-test)

## What the recorded routes predicted

We first replayed three existing 96-step traces. Each starts with an empty cache, warms it on the prompt, then counts encoded expert payloads required during generation. The budgets below are for experts alone. The table divides the combined read bytes by all 288 generation steps. [Replay code](policy_replay.py) · [Per-trace and pooled measurements](../results/kimi-policy-replay.json)

| Expert cache | LRU, MiB/step | SLRU, MiB/step | Change in modeled reads |
|---:|---:|---:|---:|
| 1.5 GiB | 424.3 | 720.5 | +69.8% |
| 2 GiB | 349.6 | 422.8 | +21.0% |
| 3 GiB | 218.2 | 206.2 | −5.5% |
| 4 GiB | 130.1 | 119.0 | −8.5% |
| 5 GiB | 70.2 | 62.5 | −10.9% |

A cache can protect an expert used several tokens ago while evicting a newer expert on its first use. The replay suggested testing whether the direction of the change would reverse with more RAM. We froze three new prompts, the expected answers, the run order and the sign test before running the model. [Frozen plan](../results/kimi-cache-policy-plan.json)

## How the live test worked

The Linux x86-64 host exposed an AMD EPYC 9V74, a four-core CPU quota, a 16 GiB memory limit and zero swap devices. Each run started a fresh process with four compute threads and used a 512-token context, 16-token microbatches, greedy decoding and a 48-token output limit. The 24 streamed runs used the same patched executable as the three ordinary mmap references. Each prompt and cache size received both policy orders across two repetitions. The runner verified the full model SHA-256, the engine's selected policy, cache size, direct expert I/O, and zero dropped experts. [Trial runner](cache_policy_trial.py) · [Patch to BigMoeOnEdge](kimi-segmented-cache.patch)

The engine's generation counter includes alignment padding on direct expert reads. It excludes initial model loading and prompt processing. The cache hit rate in the raw data includes the prompt. Process wall time includes startup, prefill, generation and shutdown. Peak resident set size (RSS) includes model pages mapped into the process. The OS and other desktop applications need additional memory. File-cache eviction was requested before every run. The host's virtualized storage can serve reads from a lower-level cache, so these measurements cannot determine physical SSD throughput. Actual laptop response times still need measurement.

After the timed trial, we repeated the 2 GiB parcel control using the previously published engine, without the new patch. It reproduced the candidate binary's ordinary LRU token IDs, generation read volume, hit percentage, evictions and rereads. The extra control is recorded separately from the 27 planned runs. [Original-engine control](../results/kimi-policy-original-control.json)

## Reproduce on Linux x86-64

Start with the pinned BigMoeOnEdge checkout, its pinned llama.cpp submodule and both Kimi patches in the [existing build recipe](KIMI-STREAM.md#reproduce-on-linux-x86-64). Set `KIT` to the absolute lab checkout and `MODEL` to the verified Kimi Q4_K_M file. From the prepared BigMoeOnEdge source directory, apply the additional patch, build both targets and run the cache test.

```sh
git apply "$KIT/experiments/kimi-segmented-cache.patch"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBMOE_BUILD_TESTS=ON \
  -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=OFF \
  -DGGML_CCACHE=OFF -DGGML_LLAMAFILE=OFF
cmake --build build --target bmoe-cli bmoe_segmented_cache_test -j2
ctest --test-dir build -R '^segmented_cache$' --output-on-failure
ENGINE="$PWD/build/cli/bmoe-cli"
```

Use a host that can run the ordinary reference as well as the streaming configurations. Run sequentially for comparable timing. The work directory stores completed measurements and supports resuming an interrupted trial with the same inputs and environment. Use fresh output names for independent trials.

```sh
cd "$KIT"
python3 experiments/cache_policy_trial.py --engine "$ENGINE" --model "$MODEL" \
  --workdir ./my-kimi-policy-work --out ./my-kimi-policy-trial.json
python3 experiments/policy_replay.py --model "$MODEL" --output ./my-kimi-policy-replay.json
```

For a single prompt on a smaller machine, run just one streaming configuration. Substitute `slru` to exercise the alternative. The engine prints the active policy and the measurement script checks it.

```sh
python3 experiments/measure_stream.py "$ENGINE" "$MODEL" stream \
  'The train board lists Cedar at 09:15 on platform 2. Which platform is Cedar on?' \
  --threads 4 --generate 48 --cache-mib 2048 --cache-policy lru
```
