# Reading Kimi experts directly from existing work buffers

**13 December 2026.** Kimi can reuse weights in the buffers it already needs for prompt processing. In a one-vCPU 8 GiB Linux guest this eliminated the previous cache's extra 284 MiB allocation and preserved every generated token. **Plain streaming took less time from first to last visible text in all four comparisons.** We kept the new mode experimental and left the launcher defaults unchanged.

[Preregistered plan](../../results/kimi-slots-plan.json) · [All 14 sessions, commands, raw answers, timing events and scores](../../results/kimi-slots-trial.json) · [Offline verification](#check-the-published-scores-without-a-model)

## What changed for the user

We asked for a parcel collection slip and a two-line ferry board. The following numbers are medians of two independent guest launches per task and mode. Each launch includes model loading and prompt processing. First and final text are measured from launch. First-step management is included in those times. The reader column covers generation only.

| Task | Streaming mode | MiB read per token | First-step management, ms | First text, s | Final text, s | Exit, s | Peak sampled anonymous memory, MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Parcel | Plain | 851.8 | 6.11 | 118.81 | 127.89 | 128.67 | 1,433.4 |
| Parcel | Packed | 730.1 | 12,813.65 | 128.54 | 140.57 | 141.79 | 1,716.8 |
| Parcel | In place | 730.1 | 7.19 | 148.34 | 159.40 | 160.57 | 1,433.4 |
| Ferry | Plain | 851.8 | 5.83 | 126.40 | 142.76 | 144.21 | 1,433.4 |
| Ferry | Packed | 742.9 | 12,097.74 | 142.95 | 158.91 | 160.26 | 1,717.4 |
| Ferry | In place | 742.9 | 5.67 | 128.57 | 147.57 | 149.81 | 1,432.9 |

The **primary prediction passed** on both tasks. Against the packed cache, first-step management fell by 99.94% for the parcel and 99.95% for the ferry. Compared with plain streaming, each generated token required 14.28% and 12.79% fewer expert bytes, respectively. Both caches had identical hit and read counts at every step, including a cold first step. Each cached parcel answer reused 313 of 2,184 expert selections. Each ferry answer reused 440 of 3,432.

The **speed prediction failed**. We asked for a 5% reduction in the interval between first and last visible text. With in-place reuse, the parcel interval grew by 15.8% and 29.4% across the two matched repetitions, a median increase of **22.6%**. The ferry interval grew by 7.5% and 22.1%, a median increase of **14.8%**. Full answers measured from launch arrived later in three of four pairs. The second ferry run loaded and processed the prompt faster, so that answer finished earlier despite taking longer to generate.

All twelve streamed sequences matched the ordinary mmap references on the same weights, including all 216 output IDs across the guest runs. No answer hit the cap. Only **one of two distinct tasks** passed the exact-text check. The 217-token parcel prompt produced 14 output IDs. Kimi supplied the right values but omitted the labels and capitalized “Photo”. All modes gave the same response.

```text
Requested   Name=Mina Rao | Locker=B17 | By=18:30 | Bring=photo ID
Returned    Mina Rao | B17 | 18:30 | Photo ID
```

The 226-token ferry prompt produced 22 output IDs and matched the requested board exactly.

```text
08:50 to Gull Point from Pier 1
15:25 to Pearl Island from Pier 3
```

## Where the time went

Loading the model and processing the prompt took 104–167 seconds across the guest runs. The new policy starts after those steps. Prompt processing alone requested 24.82 GiB of expert data for the parcel and 26.07 GiB for the ferry in every mode. The 1.66 and 2.34 GiB saved during generation translate to **4.56% and 5.27%** of the expert bytes for the full request. The median host input over the whole guest boot went from 12.77 to 13.06 GiB for the parcel and from 13.50 to 13.56 GiB for the ferry. We have no evidence of lower physical disk traffic here.

The packed cache copied 4.74 GiB for the parcel and 7.31 GiB for the ferry between work and cache buffers. Removing those copies brought the peak sampled anonymous memory during generation back to within 1 MiB of plain streaming. Whole-process RSS peaked at 2.65 GiB or less in every guest, and swap was zero. RSS excludes the full cost of the guest's file cache.

Even after the initial fill, the in-place runs spent longer waiting for expert reads. The median of the per-run mean reader times after the first output ID rose from 439 to 527 ms per step on the parcel and from 483 to 566 ms on the ferry versus plain streaming. Management also rose from 10 to 16 ms and from 12 to 21 ms per subsequent step. The timings vary substantially across boots. Two repetitions in a virtual machine cannot identify the cause or predict the speed on a physical budget PC.

### Individual guest launches in execution order

| Task and repeat | Mode | Load + prompt, s | First text, s | First to last text, s | Final text, s | Exit, s | Host input, GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Parcel 1 | Plain | 123.53 | 124.87 | 10.08 | 134.95 | 135.75 | 12.76 |
| Parcel 1 | Packed | 113.12 | 127.21 | 11.21 | 138.42 | 139.60 | 12.90 |
| Parcel 1 | In place | 167.13 | 168.79 | 11.67 | 180.46 | 181.54 | 13.11 |
| Ferry 1 | In place | 143.80 | 144.70 | 14.60 | 159.30 | 161.43 | 13.68 |
| Ferry 1 | Plain | 104.44 | 105.30 | 13.57 | 118.87 | 120.93 | 13.19 |
| Ferry 1 | Packed | 130.47 | 141.94 | 18.07 | 160.01 | 161.61 | 13.08 |
| Ferry 2 | Packed | 129.07 | 143.95 | 13.86 | 157.81 | 158.91 | 13.83 |
| Ferry 2 | Plain | 146.60 | 147.49 | 19.16 | 166.65 | 167.50 | 13.81 |
| Ferry 2 | In place | 111.14 | 112.43 | 23.40 | 135.83 | 138.18 | 13.45 |
| Parcel 2 | In place | 126.69 | 127.88 | 10.44 | 138.33 | 139.59 | 13.02 |
| Parcel 2 | Packed | 115.86 | 129.88 | 12.84 | 142.72 | 143.98 | 12.94 |
| Parcel 2 | Plain | 110.79 | 112.75 | 8.07 | 120.82 | 121.59 | 12.79 |

Ordinary mmap ran as an output control on the larger host. First text, final text and exit took 54.69, 57.98 and 58.23 seconds on the parcel and 44.70, 51.75 and 52.10 seconds on the ferry. Peak RSS was 8.97 and 9.08 GiB respectively. These host timings cannot establish a speed comparison with streaming in the guest.

## How the three modes work

Kimi-VL-A3B-Instruct selects six of 64 experts in each of 26 routed layers. The CPU streamer already allocates three buffers large enough to hold the gate, up and down projections for an entire layer during prompt processing. Each request starts generation with empty cache tags.

- **Plain streaming** reads the six experts into their ordinary positions on each layer visit.
- **Packed cache** retains the first two choices per layer from the last output step. It copies their weights to separate storage and copies a hit back into a work buffer. This is the [previous two-expert policy](LAYER-CACHE.md).
- **In-place cache** keeps exactly the same experts. It uses 52 positions for retained weights and four shared work positions within the existing 64. For the current layer, the six available positions are that layer's two retained positions plus the four shared ones. The streamer locates all hits before assigning free positions to misses. It reads each missing projection straight into its assigned position. The CPU matrix multiplication uses the physical address associated with the original expert ID. Once the layer finishes, its first two choices stay in their positions and the other four positions become available to the next layer.

The [streamer patch](../kimi-slots.patch) manages those positions. The [GGML patch](../llama-expert-slots.patch) enables address lookup only for the CPU thread executing a generation step. The in-place design changes the weight addresses. The router choices, tensor formats, scaling factors and output order follow the same code path. It avoids explicit copies between the cache and work buffers. The buffered file reader still moves bytes from the filesystem into memory. The 56 positions span 353,239,040 bytes in the existing buffers. The two retained choices per layer carry 297,730,048 bytes of actual weights after the initial fill.

## Conditions and measurements

We used the 10.54 GB Kimi-VL-A3B-Instruct Q4_K_M text GGUF. Each task had a fresh ordinary mmap reference on the host and two repetitions of each streamed mode in separate boots of a one-vCPU 8 GiB Linux guest with zero swap. The order of the three modes reversed between repetitions for each task. All 14 sessions used one patched AVX2 binary, greedy decoding, one inference thread, a 512-token context, 64-token prompt microbatches and a 64-token output cap. Streaming used four buffered reader workers and anonymous dense weights. Conventional LRU caching, speculation, prompt lookup and expert dropping were disabled.

The KVM host exposed an AMD EPYC 7763, a 16 GiB memory limit and four CPUs' worth of quota. The driver requested eviction of the GGUF from the host file cache before each run. Other caches can retain data. Times start at engine launch after guest boot. The final visible update and process exit have separate clocks. Reader counts cover requests for expert weights, including reads served by the file cache. Whole-guest host input blocks include startup and shutdown. Neither counter isolates physical SSD traffic.

The first-step management timer includes deciding which positions to keep, preparing read requests and recording the new positions. The address lookup during matrix multiplication counts toward compute time. The in-place engine reports zero cache copies by construction. We checked that the reader writes to the selected positions and that the kernel resolves all 468 weight slices per step. There is no independent memory-bus counter.

The [frozen plan](../../results/kimi-slots-plan.json) requires the in-place implementation to cut first-step management time at least 90% versus the packed cache and generation-time reader bytes per emitted token at least 8% versus plain streaming on **each** task. Cache hits and bytes must agree with the packed implementation at every step. All twelve guest output ID sequences must match the ordinary mmap references. Exact text is scored separately after trimming only outer whitespace. The secondary target is 5% less time from first to last visible text versus plain streaming on both tasks. We calculate each reduction within the matched repetition and take the median of those percentages for each task.

## Try the experimental launcher

Follow the [Linux x86-64 setup](../../README.md#experimental-kimi-on-8-gb). The option below builds the patched engine in a separate directory in the existing cache. The initial setup needs the pinned source archives and 10.54 GB model. Once those are cached, add `--offline`.

```sh
python3 stream_kimi.py --layer2-inplace "Write a short sentence about a blue kite."
```

This mode accepts a single prompt. It uses one CPU inference thread, four buffered readers, no separate expert cache and a default prompt microbatch of 64. It requires the pinned Kimi layout. Combining it with `--document`, `--ask-again`, `--prompt-lookup`, direct reads, multiple inference threads or an extra cache fails before setup. The launcher checks the engine's mode and mapped slice count against the token events. To compare against plain streaming with the same settings, replace `--layer2-inplace` with `--threads 1 --buffered --cache-mib 0 --ubatch 64`. Use the matched research commands below to compare modes in a single binary.

We checked installation separately using the short kite prompt above with `--offline --tokens 5`, cached source archives and weights, and no existing in-place build. The two-job native build and answer together took 8 minutes 24 seconds on the host. It returned “The blue kite soared” at the five-token cap, matching the pre-registration guest check. The launcher compiled for the host CPU (binary SHA-256 `d14ff68cdaf3a8e0f35c1bc7ffda748d994712c66f9bb4dd1ebd1201dbbcd91f`). All 14 measured sessions used the AVX2 build pinned in the plan. After the last session we rehashed the full GGUF and verified the pinned digest.

## Check the published scores without a model

Run `python3 -B experiments/guest8/replay_decode.py slots` from the repository root. It reconstructs the raw session files in a temporary directory, checks the recorded hashes, recomputes the score from the token events, counters and timing records, and compares the complete report. It needs only Python. Replace `slots` with `layer2` or `ngram` for the two preceding studies. This checks the analysis independently of the local results directory used during inference. It cannot verify the hardware or repeat generation.

## Reproduce on Linux x86-64

Prepare the [two pinned source trees](../KIMI-STREAM.md#reproduce-on-linux-x86-64) and apply the baseline Kimi and lazy-mmap patches. Set `KIT` to the absolute lab checkout. Follow the [shared-prefix build instructions](SHARED-PREFIX.md#reproduce-on-linux-x86-64) through the three additional patches. Run these commands from the BigMoeOnEdge source directory **before** the CMake configure step.

```sh
git apply "$KIT/experiments/kimi-layer2.patch"
git -C third_party/llama.cpp apply "$KIT/experiments/llama-expert-slots.patch"
git apply "$KIT/experiments/kimi-slots.patch"
```

Finish the AVX2 build from the shared-prefix recipe. Set `ENGINE` and `MODEL` to the rebuilt executable and pinned GGUF. From the lab checkout, run one matched set on your own machine. Use fresh result names. Substitute `ferry_board` for the other task. The optional reference cell `ref-parcel_desk` uses ordinary mmap and needs enough memory for the reference.

```sh
PLAN=results/kimi-slots-plan.json
PLAN_SHA=949cc812a307bd630685d96f576831bca02f7a7277877abbd05a1b8304e121f8
for CELL in guest-parcel_desk-r1-plain guest-parcel_desk-r1-layer2 guest-parcel_desk-r1-inplace; do
  python3 -B experiments/guest8/ngram_trial.py run-cell --on-this-host \
    --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --engine "$ENGINE" --model "$MODEL" \
    --cell "$CELL" --result "./my-$CELL.json"
done
```

The single-cell runner records local engine hashes. The full fourteen-session driver checks the registered binary hash. Prepare the [guest kernel and initramfs](README.md) in `GUEST_BUILD`. Set `SHARE` to an absolute directory containing the checkout, model, engine and a fresh output directory.

```sh
python3 -B experiments/guest8/ngram_trial.py run-host --share "$SHARE" \
  --build "$GUEST_BUILD" --engine "$ENGINE" --model "$MODEL" \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output-dir "$SHARE/slots-runs"
python3 -B experiments/guest8/slots_summary.py --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --raw-dir "$SHARE/slots-runs" --out ./my-slots-summary.json
```
