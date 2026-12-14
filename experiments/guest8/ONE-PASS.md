# Can Kimi read a long prompt in one pass on 8 GiB?

[Preregistered plan and two test documents](../../results/kimi-onepass-plan.json) · [All commands, hardware, boot logs, answers, token events and measurements](../../results/kimi-onepass-trial.json)

**14 December 2026.** Processing the entire input together cut Kimi's prompt reads by **79%** on two long documents. First text arrived sooner and the complete answer finished earlier in all four paired comparisons with 64-token batches. The improvement still left a long wait of **108–120 seconds** for the first visible text on this virtual machine.

## What changed in 8 GiB

These are medians of two fresh guest launches per condition. Width gives the maximum number of input tokens processed together. Time starts at engine launch. Prompt reads count requested expert bytes. Host input includes the whole guest boot.

| Document | Width | Prompt reads, GiB | First text, s | Final text, s | Exit, s | Peak RSS, GiB | Host input, GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seeds | 64 | 38.42 | 144.66 | 150.29 | 151.32 | 2.65 | 14.53 |
| Seeds | 512 | 8.05 | 113.97 | 122.17 | 123.78 | 2.65 | 10.61 |
| Tools | 64 | 38.75 | 133.19 | 143.38 | 144.59 | 2.65 | 14.86 |
| Tools | 512 | 8.02 | 110.23 | 124.20 | 125.57 | 2.65 | 10.71 |

The **read and memory targets passed**. Both wide runs on each task requested less than the 8.873 GiB ceiling for one pass through all experts. Compared with 64-token groups, reads per input token fell 79.06% on the seed collection reminder and 79.29% on the courier list. Peak process memory stayed below 2.65 GiB with zero swap. All eight streamed answers matched the same-width ordinary mmap host references and each other across widths for the same task, covering all 92 streamed output IDs.

The **first-text target passed** on both tasks. The seed reminder arrived 33.4% and 5.7% sooner in the two repetitions, a median paired reduction of **19.5%**. The courier list arrived 20.8% and 13.3% sooner, a median reduction of **17.0%**. These are the medians of within-repetition percentages. The differences between the first-text columns above are about 31 and 23 seconds. Two repetitions on a cloud machine give a poor estimate of timing variability on a physical PC.

Generation still requested **851.8125 MiB per output token** in every streamed run. Counting both prompt and output, the expert bytes requested per answer fell 65.0% for the reminder and 62.0% for the list. Whole-boot host input fell 26.9% and 27.9% when comparing the medians. This smaller change shows why reader savings cannot be taken as a measurement of physical disk savings.

## What the answers got right

Only **one of the two tasks** passed the exact answer rubric. The 367-token seed prompt produced the correct 10-token reminder in every completed run.

```text
Thursday at 17:20 | Hill Street branch
```

The 376-token courier prompt required two pickups in time order.

```text
14:35 | paper cutter | Room 5
16:10 | label printer | Room 2
```

Every completed run produced these 13 tokens. Kimi identified both rooms but omitted both times and reversed pickup order. Neither task reached its output cap.

```text
label printer | Room 2
paper cutter | Room 5
```

## Why the mmap speed comparison remains open

All four ordinary mmap launches in the guest returned partial text before exiting on signal 11. Each emitted seven or eight correct prefix IDs relative to its host reference, then stopped. Peak process RSS was 7.69–7.70 GiB. Each boot log reported a User-Mode Linux host-side memory or mapping-limit error. The logs do not identify which constraint caused it. The four ordinary mmap references all completed on the larger host.

We kept the four failures and excluded them from timing comparisons as registered. We cannot establish a speed advantage over mmap from these data or predict whether mmap would fail on a physical 8 GB PC. Every streamed guest completed. The trial driver returned a nonzero exit status because it counts any terminal failure. The [report](../../results/kimi-onepass-trial.json) includes the attempted commands, exit signals, partial answers, token timings and resource counters.

### Individual launches in order

For failed guest mmap rows, the last update refers to **partial** text and exit records the crash. No successful load or prompt summary was available for those rows. The larger host's ordinary mmap timings are included as reference metadata only.

| Document | Repeat | Mode | Load, s | Prompt, s | First text, s | Last update, s | Exit, s | Peak RSS, GiB | Host input, GiB | Output IDs |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seeds | Host | mmap 64 | 1.88 | 87.65 | 89.87 | 92.75 | 93.01 | 9.07 | 9.79 | 10 |
| Seeds | Host | mmap 512 | 1.30 | 69.78 | 71.48 | 74.15 | 74.31 | 9.14 | 9.80 | 10 |
| Tools | Host | mmap 512 | 0.98 | 77.93 | 79.29 | 84.36 | 84.56 | 9.13 | 9.78 | 13 |
| Tools | Host | mmap 64 | 1.03 | 68.15 | 69.52 | 72.90 | 73.10 | 9.09 | 9.78 | 13 |
| Seeds | 1 | Stream 64 | 24.61 | 137.12 | 162.41 | 169.06 | 170.18 | 2.65 | 15.00 | 10 |
| Seeds | 1 | Stream 512 | 17.08 | 90.19 | 108.23 | 115.99 | 117.88 | 2.65 | 10.64 | 10 |
| Seeds | 1 | mmap 512 | — | — | 114.32 | 118.89 | 119.79 | 7.70 | 11.40 | 8 before failure |
| Tools | 1 | mmap 512 | — | — | 148.02 | 155.08 | 156.82 | 7.69 | 11.70 | 7 before failure |
| Tools | 1 | Stream 512 | 24.54 | 84.78 | 111.45 | 128.67 | 129.61 | 2.65 | 10.71 | 13 |
| Tools | 1 | Stream 64 | 21.77 | 117.55 | 140.68 | 150.34 | 151.42 | 2.65 | 14.91 | 13 |
| Tools | 2 | Stream 64 | 15.69 | 108.62 | 125.70 | 136.41 | 137.76 | 2.65 | 14.82 | 13 |
| Tools | 2 | Stream 512 | 17.56 | 89.63 | 109.02 | 119.74 | 121.52 | 2.65 | 10.71 | 13 |
| Tools | 2 | mmap 512 | — | — | 146.08 | 157.42 | 158.82 | 7.70 | 11.72 | 8 before failure |
| Seeds | 2 | mmap 512 | — | — | 170.86 | 178.22 | 179.62 | 7.70 | 11.43 | 8 before failure |
| Seeds | 2 | Stream 512 | 25.15 | 93.18 | 119.72 | 128.34 | 129.69 | 2.65 | 10.59 | 10 |
| Seeds | 2 | Stream 64 | 16.58 | 109.70 | 126.91 | 131.52 | 132.46 | 2.65 | 14.05 | 10 |

## Why the number of passes matters

Kimi-VL-A3B-Instruct picks six experts out of 64 at each of 26 routed layers for every token. When processing several known input tokens together, the streamer collects their selections at the current layer and loads each requested expert once for the group. It can then reuse those weights for all the tokens that selected them. With a 64-token limit, the next group can request many of the same experts again.

We tested a 512-token limit so that each entire document and question fits in **one** group. This is a setting on the existing engine. The attention mask still enforces causality. No future answer tokens are available. There is no speculation, expert dropping, explicit expert cache or change in precision. Generation continues one token at a time.

The [pinned quantization](../../sources.json) has two expert sizes. Even if a group needs every expert in every layer, the maximum routed weight payload for the prompt is

```text
64 × (14 × 5,226,496 + 12 × 6,307,840) = 9,527,361,536 bytes = 8.873 GiB
```

This counts requests to the buffered reader. The machine needs only the current layer's weights in its work buffers. Dense weights, attention state and other buffers also consume memory. A wider computation can raise peak memory. The 512-token setting leaves the context limit unchanged. With a 64-token output cap the engine allows at most 440 rendered input tokens, including the chat template and an eight-token safety margin.

## Test design

We ran the same 10.54 GB Kimi-VL-A3B-Instruct Q4_K_M text model and the same AVX2 executable in all 16 sessions. Four ordinary memory-mapped (mmap) references ran on a KVM Linux host with an AMD EPYC 7763, a 16 GiB memory limit, four CPUs' worth of quota and no swap. We took a separate reference at each width because grouping work can affect floating-point results. Host reference times stay out of guest comparisons.

Each document also ran in six independent one-vCPU, 8 GiB Linux guests without swap. Both repetitions included ordinary mmap at width 512, buffered streaming at width 64 and buffered streaming at width 512. The order reversed for each document on the second repetition. One process ran at a time. We used one CPU inference thread, the native router, a greedy sampler and the same 512-token context. Streaming used four reader workers and anonymous dense weights.

Every launch started a fresh process. The host requested model file eviction with `POSIX_FADV_DONTNEED`. Lower caches can stay warm. The first visible text, final visible text and process exit clocks all start at engine launch after guest boot. The reader records requested expert bytes, including reads served from the file cache. Host input blocks cover the child process tree, including guest boot and shutdown. Neither measure isolates physical SSD traffic. Peak process RSS excludes unmapped guest file cache and kernel memory.

The primary test required both documents to save at least 70% of prompt expert bytes per input token against width 64. Each wide streamed run had to stay within one pass of routed weights and 3 GiB of peak process RSS without swap. All streamed output IDs had to agree with the references and across widths. We separately tested whether width 512 cut time to first visible text by at least 15% against width 64. Against ordinary mmap in the guest we required matching output IDs and at least 10% less time to first text at width 512. Exact answer scoring trims only outer whitespace. For each document we compute the percentage change within each matched repetition, then take the median of those two changes. Missing measurements leave the affected comparisons unassessed.

## Try it with one document

Use the [experimental Kimi launcher](../../README.md#experimental-kimi-on-8-gb) on Linux x86-64. Once the model and engine are cached, this command uses the first document in the plan. Omit `--offline` for initial setup. Set `PROMPT` to your own short document and question for another task. The limit is measured in tokens, including the chat template.

```sh
PROMPT=$(python3 -c 'import json; print(json.load(open("results/kimi-onepass-plan.json"))["prompts"]["seed_library"]["message"])')
python3 stream_kimi.py --offline --threads 1 --buffered --cache-mib 0 --ubatch 512 "$PROMPT"
```

We left the launcher defaults unchanged. This test used one-shot questions, the instrumented AVX2 build and two documents close to the context limit. It does not establish a benefit on short inputs, multi-question sessions or other CPUs. After measurement, we rehashed the complete model file and confirmed the registered SHA-256. We also checked the offline launcher using the same AVX2 build via `--engine` with the separate prompt “The visitor badge is green. What colour is it? Reply with one word.” It returned “Green.”

## Check the reported scores offline

From the repository root, run `python3 -B experiments/guest8/replay_decode.py onepass`. It verifies the stored hashes and recomputes the report from the archived raw records. This requires only Python. Inference and hardware reproduction are separate checks.

## Repeat on Linux x86-64

Use the same [pinned builds and patches](INPLACE.md#reproduce-on-linux-x86-64), including the two in-place patches, to build the instrumented AVX2 executable. Leave all extra cache options off. Set `ENGINE` to that executable and `MODEL` to the verified GGUF. The following example runs one matched set on the current machine. The ordinary mmap arm may exceed available RAM on a small PC. Substitute `tool_return` for the other input. Use new output names for each attempt.

```sh
PLAN=results/kimi-onepass-plan.json
PLAN_SHA=ca004f6f411f92c31371bb3c33e017d3aa555d9df2a5d4b7831268e174ee420a
for mode in stream64 stream512 mmap512; do
  cell=guest-seed_library-r1-$mode
  python3 -B experiments/guest8/ngram_trial.py run-cell --on-this-host \
    --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --model "$MODEL" --engine "$ENGINE" \
    --cell "$cell" --result "./my-$cell.json"
done
```

The single-cell runner records a local engine digest. The 16-session driver checks the original binary digest. For the latter, prepare the [guest kernel and initramfs](README.md) in `GUEST_BUILD`. Place the checkout, executable, weights and fresh results directory beneath the absolute path `SHARE`. Score every terminal attempt, including failed runs.

```sh
python3 -B experiments/guest8/ngram_trial.py run-host --share "$SHARE" \
  --build "$GUEST_BUILD" --model "$MODEL" --engine "$ENGINE" --timeout 1200 \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output-dir "$SHARE/onepass-runs"
python3 -B experiments/guest8/onepass_summary.py --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --raw-dir "$SHARE/onepass-runs" --out ./my-onepass-summary.json
```
