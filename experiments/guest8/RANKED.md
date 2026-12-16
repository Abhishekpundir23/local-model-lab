# Which two Kimi experts should stay in memory?

[Preregistered plan and questions](../../results/kimi-ranked-plan.json) · [Full report with raw outputs and routing decisions](../../results/kimi-ranked-trial.json) · [Engine patch](../kimi-ranked.patch)

**16 December 2026.** Choosing which two experts to keep by recent demand cut generation reads by **3.07% on a schedule** and **5.48% on a quotation** compared with keeping the first two router choices. We required 4% on each, so the primary prediction failed. The separate speed prediction passed. Once text appeared, ranked streaming finished it 17.1% and 13.0% sooner than plain streaming, respectively. The wait for the first word still exceeded 51 seconds in every ranked run.

## What waiting for an answer looked like

Each row gives the median of two independent 8 GiB guest runs. First text, final text and exit are seconds since engine launch. The interval covers the time from first to last visible text. MiB per token measures requested expert weights during generation. Host input covers the entire guest run.

| Task | Cache | MiB per token | First text, s | Interval, s | Final text, s | Exit, s | Host input, GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Schedule | Plain | 851.81 | 53.21 | 24.19 | 77.40 | 78.13 | 10.99 |
| Schedule | First two | 748.86 | 58.25 | 20.76 | 79.01 | 79.74 | 10.98 |
| Schedule | Ranked | 725.86 | 51.99 | 20.03 | 72.02 | 72.82 | 10.98 |
| Quotation | Plain | 851.81 | 50.37 | 28.02 | 78.39 | 79.17 | 11.44 |
| Quotation | First two | 743.49 | 51.58 | 25.72 | 77.30 | 78.15 | 11.43 |
| Quotation | Ranked | 702.73 | 51.04 | 24.35 | 75.39 | 75.96 | 11.45 |

The ranked runs peaked at **2,773,992 KiB (2.65 GiB) process RSS**. All guest modes rounded to the same 2.65 GiB. The maximum sampled anonymous memory during ranked generation was about 1.46 GiB. No session used swap. Prompt processing requested the same 7.87 GiB on the schedule and 7.77 GiB on the quotation in every streaming mode.

Compared with plain streaming, ranking reduced requested bytes per token by 14.79% and 17.50%. Including prompt processing, it saved 5.17 GiB and 6.70 GiB of requests per answer, yet median host input changed by less than 0.02 GiB on each task. Buffered reads can come from memory. These results give no evidence of comparable savings on a physical SSD.

The first-to-last interval fell by 21.26% and 12.92% against plain on the two schedule runs and by 14.77% and 11.31% on the quotation runs. Against first two, the median paired reductions were only **3.53% and 5.30%**. Both caches beat plain on that interval here. The [earlier first-two study](INPLACE.md) found the opposite on shorter outputs with a different host and prompt batching. Two repetitions cannot isolate those factors. The regular launcher defaults are unchanged.

## What changed inside the cache

All **528 guest output IDs** matched the ordinary mmap references. Across 9,152 cached layer visits, both policies saw the same ordered choices for each task and all retained pairs, hits and byte counts checked out. Each task's read counts repeated exactly. The breakdown below is exploratory and counts realized hits once per answer. A gained hit is an expert that ranked reused and first two had to read. A lost hit is the reverse.

| Task | Selections | First-two hits | Gained | Lost | Ranked hits | Net bytes saved |
|---|---:|---:|---:|---:|---:|---:|
| Schedule | 6,552 | 793 | 553 | 378 | 968 | 1,013,039,104 |
| Quotation | 7,176 | 912 | 656 | 309 | 1,259 | 1,966,063,616 |

On the schedule, displaced hits canceled 68% of the new hits. On the quotation they canceled 47%. Changes to the last retained pair cannot help the current answer and get no credit. For a follow-up, test whether protecting one high-ranked router choice reduces this cost on new structured tasks. The long initial wait remains a separate bottleneck. Ranking starts after the prompt has been read.

### Output quality

Only one of the two distinct answers matched the requested text. All sessions stopped before the 64-token limit. The schedule (250 input tokens, 42 output tokens) had the right times, duties and order. Kimi lowercased the names, including in the reference.

```text
09:30 | box office | ben cho
11:40 | prop room | maya bell
13:15 | costume desk | leah west
15:20 | book stall | owen fox
```

The quotation (234 input tokens, 46 output tokens) matched exactly.

> The lower tap will be closed on Tuesday while we replace a pipe. Please fill your watering cans at the upper tap beside the green shed. Leave the lids on the rain barrels so that birds can drink safely from the shallow trays.

## What the CPU does

Kimi-VL-A3B-Instruct selects six of 64 experts at each of 26 routed layers. During generation the CPU can keep two experts per layer in the [same work buffers it already uses to read the input](INPLACE.md). A [replay of previously recorded routes](../RETENTION.md) suggested that an expert with recent repeated demand might be more useful than one ranked highly by the router just once. In this experiment we ran three modes of the same patched CPU engine on two fresh prompts.

- **Plain** reads every selected expert. A generated token requests 893,190,144 bytes (851.8125 MiB).
- **First two** keeps the first two of this step's six choices at each layer for possible reuse on the next step.
- **Ranked** keeps the two with the highest recent demand scores among those six. After each layer's reads, it multiplies all 64 integer scores for that layer by 7/8 and rounds down, then adds 64 to each selected expert's score. Ties favor the earlier router choice. An absent expert retains its score but loses its weights. Reusing it later requires reading the weights again.

The retained payload is 297,730,048 bytes. Both caches keep 52 positions and rotate four temporary positions, all within existing buffers. Scores and cache tags start empty after prompt processing. Each layer charges hits against the old pair before selecting the next pair. The engine still computes the original six experts in their original order. There is no prefetch, speculation, expert dropping or separate LRU cache.

### How to check what happened

Both cache modes record the six selected IDs and the two retained IDs at every layer visit. The engine collects these records in memory and writes them to standard error after the final answer update. The plain control skips this logging. Measurement includes record collection in both cache modes. Exit time also includes formatting and writing the log.

The [scorer](ranked_summary.py) independently recomputes both rules from the recorded selections. It checks every retained pair, recomputes each token's hit count and sums the encoded [layer-specific byte sizes](../../results/routes/coding-replay.json) of the missed experts. The count must agree with the engine's read counter for that step. A digest of the ordered expert IDs must match across all four cached launches per task. To verify the published results with Python alone, run the following from the lab checkout.

```sh
python3 -B experiments/guest8/replay_decode.py ranked
```

## Conditions and scoring

This run used a fresh Intel Xeon Platinum 8573C KVM host with a 16 GiB memory limit, a four-CPU quota and no swap. The older lab checkout, ZIP and cached runtime were unavailable here. We restored the published source, downloaded the pinned 10.54 GB text GGUF, rebuilt the AVX2 engine from the original pinned revisions plus the new patch and recreated the one-vCPU 8 GiB Linux 6.12.113 guests. The kernel and initramfs hashes matched the previous one-pass study. All timing comparisons use the current run. A physical 8 GB desktop remains untested.

Each input has one ordinary mmap control on the host for token comparison. The earlier [wide guest mmap test](ONE-PASS.md) failed on both documents in both repetitions. For this study we used two repetitions of the three streaming modes in 12 fresh guest boots without swap. Each input's second repetition reversed the first repetition's mode order. We used a single ChatML request, greedy decoding, a 512-token context, a 512-token prompt microbatch limit, a 64-token output cap, one inference thread and four buffered reader workers. Each process started fresh. The host requested file eviction before each launch. Lower caches may have remained warm.

The primary target required at least 4% fewer expert bytes per output ID versus first two on each task, including the initial cold step. It also required matching all guest token sequences to the native references, identical verified cached routes, and at most 3 GiB peak process RSS with no swap in each ranked run. Separately, we tested for at least 5% less time between first and last visible text versus plain on both tasks. We compute each percentage within the same task and repetition and take the median of the two percentages. Exact answer scoring ignores only outer whitespace.

First text, final visible answer and process exit are timed from engine launch after boot. Expert bytes are actual requests to the buffered reader, including file cache hits. Host input includes the guest boot and shutdown. Physical device traffic is unknown. Peak process RSS excludes unmapped file cache and kernel memory.

## Reproduce on Linux x86-64

Use the [same pinned source trees and patches as the in-place study](INPLACE.md#reproduce-on-linux-x86-64). Apply the following from the BigMoeOnEdge source directory after the in-place patches and before the AVX2 build. Set `KIT` to the absolute path to the lab checkout.

```sh
git apply "$KIT/experiments/kimi-ranked.patch"
```

We used Debian 13, GCC 14.2.0, CMake 3.31.6 and Ninja with the shared-prefix AVX2 Release flags. We built in `/workspace/scratch/kimi-rank` with `cmake --build build --target bmoe-cli -j4`. Build paths and tools can change the binary hash.

Set `ENGINE` to the rebuilt `bmoe-cli` and `MODEL` to the pinned Kimi GGUF. From the lab root these commands run one matched set on the current machine. The single-cell runner records local build hashes. Use fresh result filenames. Substitute `garden_notice` for the other prompt. The `ref-staff_board` and `ref-garden_notice` cells require enough memory for ordinary mmap.

```sh
PLAN=results/kimi-ranked-plan.json
PLAN_SHA=a32c5dd4e4a542d748b2c9870f76bf0c8fffa12443d128f30ce7bfef91d74513
for CELL in guest-staff_board-r1-inplace guest-staff_board-r1-plain guest-staff_board-r1-ranked; do
  python3 -B experiments/guest8/ngram_trial.py run-cell --on-this-host \
    --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --engine "$ENGINE" --model "$MODEL" \
    --cell "$CELL" --result "./my-$CELL.json"
done
```

To reproduce the full order, prepare the [guest kernel and startup image](README.md) in `GUEST_BUILD`. Set `SHARE` to an absolute directory containing the lab checkout, the model, the engine and room for a fresh output directory. The full runner checks the registered engine hash. The new mode uses `--layer2-inplace --layer2-ranked` and the study adds `--layer2-trace` to both cache modes. This experiment leaves the regular launcher unchanged.

```sh
python3 -B experiments/guest8/ngram_trial.py run-host --share "$SHARE" \
  --build "$GUEST_BUILD" --engine "$ENGINE" --model "$MODEL" --timeout 1200 \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output-dir "$SHARE/ranked-runs"
python3 -B experiments/guest8/ranked_summary.py --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --raw-dir "$SHARE/ranked-runs" --out ./my-ranked-summary.json
```
