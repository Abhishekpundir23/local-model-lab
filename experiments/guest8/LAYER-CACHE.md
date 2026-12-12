# Keeping two Kimi experts per layer between generated tokens

The new **284 MiB cache reduced reader bytes per token by 10.3% and 12.7%** on two structured answers. Both cleared the registered 8% target. Every streamed answer matched the ordinary mmap reference token for token and met the exact wording requirement. **The cached answer finished later in all four matched pairs.** The patch is available for experiments. The everyday launcher uses its existing streaming path. [Raw answers, commands, per-token measurements and full guest logs](../../results/kimi-layer2-trial.json)

| Task | Expert reads per output token, plain → cached | First visible text | Complete visible answer | Process exit |
|---|---:|---:|---:|---:|
| Orchard dispatch label, 22 tokens | 851.8 → 764.1 MiB | 55.3 → 62.6 s | 64.7 → 72.5 s | 65.5 → 73.1 s |
| Study schedule, 30 tokens | 851.8 → 744.0 MiB | 49.4 → 55.6 s | 61.8 → 69.0 s | 62.6 → 69.7 s |

Times are medians from fresh engine launches in two guest boots per condition. The read counts repeated exactly in reverse order. The label had 355 cache hits out of 3,432 expert requests per answer. The schedule had 595 out of 4,680. All answers stopped below the cap. These are two distinct questions.

## Why the extra memory cost time

The largest delay was the initial cache fill. First-step management took a median 7.34 seconds for the label and 7.20 seconds for the schedule, up from under 2 milliseconds in the plain runs. The cache transfer timer includes copies in both directions, first touches of the allocated pages and iteration over the expert projections. It recorded 8.19 and 8.38 seconds over the entire answers. These timers overlap with the management measurements.

| Per answer | Reader bytes avoided during generation | Bytes copied into cache | Bytes copied back to work buffers | Host input over the entire guest boot, plain → cached |
|---|---:|---:|---:|---:|
| Dispatch label | 1.88 GiB | 5.15 GiB | 1.88 GiB | 12.40 → 12.42 GiB |
| Study schedule | 3.16 GiB | 6.61 GiB | 3.16 GiB | 11.72 → 11.93 GiB |

We examined the later steps separately after seeing the first-fill cost. For the label, mean reader wait per subsequent token fell from 267 to 249 ms while management rose from 5 to 50 ms. For the schedule, reader wait fell from 256 to 250 ms while management rose from 5 to 50 ms. These are medians of the two per-run means. Even from first to last visible text the median interval increased, from 9.37 to 9.90 seconds for the label and 12.48 to 13.40 seconds for the schedule.

Whole-process peak RSS stayed below 2.65 GiB and every guest had zero swap. The cost of the new buffers shows up during generation. The maximum sampled anonymous resident memory grew from 1,433 MiB to about 1,717 MiB. Both arms requested 19.21 GiB of expert data for the 163-token dispatch input and 18.91 GiB for the 150-token schedule input. Timing and host input depend on the guest and host storage paths.

## Where the cache fits

The 10.54 GB Kimi-VL-A3B-Instruct text model selects six of 64 experts at each of 26 routed layers. The ordinary streaming path reuses one set of work buffers across layers. By the time the model reaches the same layer on the next token, other layers have overwritten those buffers.

The [new engine patch](../kimi-layer2.patch) reserves two additional slots per routed layer. Once a layer's reads have finished, the engine retains the first two experts in the router's selection order. If the next token needs either of those experts anywhere in that layer's six selections, the engine copies its original quantized bytes back into the work buffer. It reads the other experts from the GGUF. A retained expert can stay in place when the selection order changes. Each step uses only information already available at that step.

The cache starts empty **after** the full input has been processed. Both arms disable prompt lookup and expert dropping and set the existing LRU budget to zero. Each of the two slots per layer holds 5,226,496 bytes in 14 layers and 6,307,840 bytes in the other 12. This adds up to **297,730,048 bytes (283.94 MiB)** of retained weights across 52 slots. It avoids reserving the conventional cache's per-layer virtual address ranges.

## Measurement

The [frozen study](../../results/kimi-layer2-plan.json) used two new documents that require combining facts into a requested format. For each document, one ordinary mmap process on the host supplied the reference tokens. Each streamed condition ran twice in a fresh one-vCPU, 8 GiB Linux guest with zero swap. We reversed the order within each document on the second repetition. Each process used one CPU inference thread, the same AVX2 binary and GGUF, a 512-token context, 64-token prompt batches, greedy decoding and a 64-token output cap. The guest used four buffered expert-reader workers. The KVM host ran on an AMD EPYC 7763 with a 16 GiB memory limit and a four-core CPU quota.

We requested eviction of the weights from the host file cache before each launch. Guest boot time is excluded. The observer recorded the first nonblank text, final visible text and process exit from engine launch. The file cache on each side of the guest boundary can affect all three times. The reader reports buffered expert bytes requested, including reads served from memory. Host input blocks cover the entire guest boot through shutdown. Physical SSD traffic and performance on a budget PC remain unmeasured.

An unrelated five-token kite prompt checked the new counters before registration. The runner verified the cached model fingerprint before scoring. A full SHA-256 check after the last measurement matched the frozen GGUF digest. We checked the patch against the previous source tree and rebuilt with GCC 14.2. The reader counters for every emitted token reconciled with the two sizes from the GGUF header.

For each guest we summed the reader bytes during generation and divided by all emitted IDs, including the first step. Each plain step requires 893,190,144 bytes. Each cached step must account for the missing bytes through actual hits and their layer-specific sizes. We paired the plain and cached observations within each repetition before taking the median percentage reduction per document. The preregistered test requires at least 8% on each document, plus matching every guest output token to its ordinary mmap reference. Exact answer scoring ignores only outer whitespace.

## Reproduce on Linux x86-64

Use the [pinned source trees and AVX2 build flags](SHARED-PREFIX.md#reproduce-on-linux-x86-64). After applying the three patches in that recipe and before configuring CMake, run the following from the BigMoeOnEdge source tree.

```sh
git apply "$KIT/experiments/kimi-layer2.patch"
```

Set `ENGINE` and `MODEL` to the rebuilt executable and pinned local GGUF. From the lab checkout, these commands run a matched pair on the current machine. Use fresh result names. Replace `orchard_dispatch` with `study_rooms` for the other document. The ordinary mmap cell `ref-orchard_dispatch` requires enough memory for the reference run.

```sh
PLAN=results/kimi-layer2-plan.json
PLAN_SHA=eb90c317ebeea5ed9bdb0c11d777e754f037dd2121823e9e48e06b12d656ae6f
for CELL in guest-orchard_dispatch-r1-plain guest-orchard_dispatch-r1-layer2; do
  python3 -B experiments/guest8/ngram_trial.py run-cell --on-this-host \
    --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --engine "$ENGINE" --model "$MODEL" \
    --cell "$CELL" --result "./my-$CELL.json"
done
```

For the original ten-session design, the host driver requires the registered binary hash. The single-cell runner above records local rebuild hashes. Prepare the [guest kernel and initramfs](README.md) and use an absolute `SHARE` directory containing the checkout, model, executable and fresh results directory.

```sh
python3 -B experiments/guest8/ngram_trial.py run-host --share "$SHARE" \
  --build "$GUEST_BUILD" --engine "$ENGINE" --model "$MODEL" \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output-dir "$SHARE/layer2-runs"
python3 -B experiments/guest8/layer2_summary.py --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --raw-dir "$SHARE/layer2-runs" --out ./my-layer2-summary.json
```
