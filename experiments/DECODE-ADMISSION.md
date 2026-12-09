# Does a decode-only cache rule help after reading a document?

**The rule missed its preregistered target on both documents.** With the same 2 GiB cache and the same wide prompt processing, it read 1.3% more expert data than ordinary LRU for a delivery itinerary and 3.8% less for a radio checklist. The target was at least 5% less on each. All ten runs finished naturally with the exact expected answer. Each streamed token sequence matched its ordinary mmap reference. [Frozen protocol and prompts](../results/kimi-wide-decode-admission-plan.json) · [All ten raw answers, commands, timings and counters](../results/kimi-wide-decode-admission-trial.json)

| Document | Cache policy | Decode reads (MiB/token) | First visible text (s) | Complete visible answer (s) | Process exit (s) |
|---|---|---:|---:|---:|---:|
| Delivery itinerary | Ordinary LRU | 401.55 | 21.64 | 28.22 | 28.37 |
| Delivery itinerary | Decode-only admission | 406.72 | 19.54 | 26.80 | 26.95 |
| Radio checklist | Ordinary LRU | 432.74 | 18.26 | 24.31 | 24.55 |
| Radio checklist | Decode-only admission | 416.31 | 18.79 | 24.66 | 24.81 |

Each row gives medians across two fresh processes. Both repetitions gave identical read counts in each condition. The delivery prompt comprised 252 tokens and generated 30. The radio prompt comprised 224 tokens and generated 24. Both arms read exactly 26.35 GiB of expert weights during the delivery prompt and 24.55 GiB during the radio prompt. The gate was inactive throughout prompt processing. Prompt-processing time varied even with identical read counts, so the small timing differences alone cannot establish a speed benefit from the rule.

### Where the reads went

| Document | Generation steps | Ordinary LRU (GiB) | Decode-only admission (GiB) | Change |
|---|---|---:|---:|---:|
| Delivery itinerary | 1–8 | 3.434 | 4.169 | +21.4% |
| Delivery itinerary | 9–30 | 8.330 | 7.746 | −7.0% |
| Radio checklist | 1–8 | 3.433 | 3.397 | −1.1% |
| Radio checklist | 9–24 | 6.709 | 6.361 | −5.2% |

The rule saved reads after the eighth token on both tasks. On the itinerary, the extra 0.74 GiB in the first eight steps exceeded the 0.58 GiB saved afterward. On the checklist, the later saving brought the full-answer reduction to 3.8%. These results support keeping ordinary LRU as the default in this configuration.

Peak streaming RSS was 4.22 GiB, with zero swap. The candidate staged up to 36.09 MiB of temporary expert weights outside its retained cache. On this 16 GiB host the ordinary mmap references displayed the complete answers in 12.17 and 9.59 seconds, at 9.20 and 9.03 GiB peak RSS. Each reference was run once. Physical 8 GiB laptop timings remain unverified.

## What changed in the engine

Kimi-VL-A3B-Instruct uses six experts in each of 26 routed layers. A cache miss requires the streamer to read the selected weights before the layer can finish. Keeping those weights afterward can speed up a future token or evict something the model will need sooner.

The [earlier eight-token experiment](ADMISSION8.md) gave repeated experts a place in a segmented LRU cache and processed the prompt one token at a time. Here both streaming configurations start with the same 2 GiB ordinary least-recently-used (LRU) cache and read the prompt in batches of up to 64 tokens. This lets several prompt positions share an expert read. The comparison changes one decision during answer generation.

* **Ordinary LRU** retains every demand miss and evicts the least recently used expert as needed.
* **Decode-only admission** keeps the cache warmed by the prompt, starts a separate history at the first generated forward step, and retains a missed expert only if the same layer selected it in the preceding eight generated steps. Previously cached hits follow ordinary LRU. A bypass loads all the weights for the current layer and releases their temporary pages when safe.

The two new source documents require different work. One asks for the stops and times in a corrected delivery itinerary. The other asks for four radio studio tasks in the order implied by their dependencies. Each arm uses greedy decoding, the same quantized weights, four compute threads, four direct-I/O workers, a 512-token context and an output cap of 56. Every scored process starts fresh and requests eviction of the GGUF from the host file cache. The test machine is a KVM cloud host with an AMD EPYC 9V74, a 16 GiB memory limit, four cores' worth of CPU quota and zero swap devices.

We count aligned reader bytes per generated forward step. Counting begins after prompt processing. The time to first visible text starts at process launch and includes loading, reading the document and the first visible output. Time to the complete visible answer ends at the last text update. The raw records also give process exit time, per-step bytes, peak process RSS, host input blocks and the exact output token sequence. Virtual storage can cache reads below the filesystem.

## Run this comparison

Prepare the source trees from the [Kimi build recipe](ADMISSION8.md#reproduce-on-linux-x86-64), including the segmented-cache patch and the eight-token patch. From that BigMoeOnEdge directory, use the same CMake build options and apply the decode-only patch before rebuilding.

```sh
git apply "$KIT/experiments/kimi-decode8.patch"
cmake --build build --target bmoe-cli bmoe_segmented_cache_test -j2
ctest --test-dir build -R '^segmented_cache$' --output-on-failure
ENGINE="$PWD/build/cli/bmoe-cli"
```

Set `MODEL` to the local Kimi-VL-A3B-Instruct Q4_K_M GGUF. From the lab checkout, these commands measure one pair on an independent machine. Select `radio_checklist` for the other document. Repeat in the order specified in the plan, saving each repetition under a new filename. The ordinary mmap reference uses `resident` mode without the cache flags.

```sh
CASE=delivery_round
PROMPT=$(python3 -c 'import json,sys; print(json.load(open("results/kimi-wide-decode-admission-plan.json"))["prompts"][sys.argv[1]]["message"])' "$CASE")
for policy in lru lru8-decode; do
  python3 experiments/measure_stream.py "$ENGINE" "$MODEL" stream "$PROMPT" \
    --cache-policy "$policy" --cache-mib 2048 --ubatch 64 --threads 4 --generate 56 \
    --drop-file-cache --out "$CASE-$policy.json"
done
```

The full protocol on this host uses the original executable fingerprint and a fresh `RUN_DIR`. The individual commands above also accept separately compiled binaries.

```sh
PLAN=results/kimi-wide-decode-admission-plan.json
PLAN_SHA=3c48e981eaca0e5e506b33effec4c586fba07e6af715d267054c7d2bdc27cfd9
python3 -B experiments/admission_trial.py --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --engine "$ENGINE" --model "$MODEL" --raw-dir "$RUN_DIR"
python3 -B experiments/admission_summary.py --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --raw-dir "$RUN_DIR" --out ./my-wide-decode-results.json
```
