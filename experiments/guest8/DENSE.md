# Which Kimi weights should stay mapped after a restart?

[Preregistered plan and prompts](../../results/kimi-dense-plan.json) · [Raw records, answers and paired analysis](../../results/kimi-dense-trial.json) · [Scorer](dense_summary.py)

**18 December 2026.** All four ordinary mmap restarts completed in an 8 GiB Linux guest. Streaming the experts while leaving the shared weights mapped cut peak process memory by **54% on the trail guide and 72% on the orchestra notice** relative to ordinary mmap. First text appeared 23% and 34% sooner. This result applies to return visits with a saved prompt. The [earlier full-prompt mmap failures](ONE-PASS.md#why-the-mmap-speed-comparison-remains-open) remain unresolved.

Our primary prediction had a different comparison. We asked whether changing only the streamer's handling of shared weights would save at least 10% of the wait for first text on each task. It saved **15.66% and 6.01%**, missing the target on the longer revision. The separate comparison with ordinary mmap passed on both tasks.

## What changed for a returning reader

Each row is the median of two fresh guest launches. Times are seconds. Load and prompt evaluation are internal stages. First text, final text and exit are measured from the start of the request, including validation of the saved file. Host input covers the whole guest run.

| Document | Mode | Load | Prompt | First text | Final text | Exit | Peak RSS, GiB | Host input, GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Trail guide | Anonymous streaming | 10.93 | 6.55 | 18.37 | 19.18 | 19.62 | 2.65 | 8.64 |
| Trail guide | Mapped streaming | 8.56 | 6.02 | 15.48 | 16.16 | 16.56 | 2.09 | 8.49 |
| Trail guide | Ordinary mmap | 3.69 | 15.54 | 20.16 | 20.99 | 21.43 | 4.58 | 8.37 |
| Orchestra notice | Anonymous streaming | 10.62 | 15.56 | 27.09 | 32.03 | 32.53 | 2.65 | 10.17 |
| Orchestra notice | Mapped streaming | 8.63 | 16.07 | 25.46 | 30.11 | 30.78 | 2.12 | 10.05 |
| Orchestra notice | Ordinary mmap | 3.64 | 34.23 | 38.61 | 42.30 | 43.04 | 7.68 | 10.04 |

Ordinary mmap loaded fastest but spent the longest evaluating the changed input. On the orchestra notice it produced the remaining visible text in 3.70 seconds after the first update, compared with 4.66 seconds for mapped streaming. The head start on first text accounts for the earlier finish on that task. These short answers cannot establish sustained generation speed.

| Reduction from mapped streaming | Trail guide | Orchestra notice |
|---|---:|---:|
| First text vs anonymous streaming, runs 1 and 2 | 14.16%, 17.16% | 6.36%, 5.67% |
| Final text vs anonymous streaming, median paired | 15.75% | 5.99% |
| First text vs ordinary mmap, runs 1 and 2 | 21.20%, 25.04% | 36.37%, 31.44% |
| Final text vs ordinary mmap, median paired | 22.92% | 28.70% |
| Peak process RSS vs ordinary mmap, median paired | 54.26% | 72.39% |

### Memory and reads

Mapping the shared weights reduced anonymous memory at the first decode sample from 1,429 to 472 MiB on the trail guide and from 1,454 to 497 MiB on the notice. Some of the same data remained in file-backed pages, so the drop in peak RSS was smaller, about half a GiB compared with anonymous streaming. All 14 guests had zero swap.

The two streamers requested identical expert bytes. Prompt evaluation needed 3.33 GiB for the eight new tokens in the trail guide and 6.74 GiB for the 50 new tokens in the revised notice. Generation requested 851.8 MiB per emitted ID in both modes. Mapped streaming recorded slightly more host input than ordinary mmap on both documents. These timings do not demonstrate savings in physical disk traffic.

The median whole-process count of major page faults was 7,863 versus 20,743 on the trail guide and 7,889 versus 34,753.5 on the notice for mapped streaming versus ordinary mmap. The guest's host-backed filesystem can service faults from a host cache. Fault counts do not measure device operations.

### Answers and initial costs

The four distinct answers matched the expected text exactly. All 77 guest output IDs matched the independent full-prompt host references, including 55 streamed IDs and 22 from ordinary mmap. No launch failed or reached its output cap.

| Document | Initial answer | Return answer | Saved input IDs | Reused / total new input IDs | Snapshot, MiB |
|---|---|---|---:|---:|---:|
| Trail guide | Maple Crossing | Silver Ridge | 320 | 313 / 321 | 9.50 |
| Orchestra notice | Aspen Hall at 18:30 | Birch Studio at 19:45 | 331 | 281 / 331 | 9.82 |

The initial guest visits took 84.49 and 65.62 seconds to show text, and 85.86 and 70.48 seconds to finish the visible answers. They created the snapshots used in all subsequent modes. No visit needs to keep a process alive between questions. An independent audit checked the stored token positions, file digests, decoded prompts, answers, memory counts and timing calculations.

Two documents with two repetitions each are a small sample. A matched physical 8 GB PC test with the same snapshots and a longer answer would show whether the memory advantage survives sustained decoding. The public launcher's default remains unchanged.

## Why compare three modes?

The [previous study](RESUME.md) showed that a private file can save most of a document's attention calculations across shutdowns. Loading the model still took 26–36 seconds on the return visits. We tested whether leaving shared weights mapped would reduce the time the user spends waiting. We also checked ordinary memory mapping under the same conditions. All three modes load the same prompt snapshot in a fresh 8 GiB guest. The restored state contains no generated answer.

| Mode in the report | Non-expert weights | Routed experts |
|---|---|---|
| Anonymous streaming (`load`) | Copy 959 MiB into 352 anonymous buffers | Explicit buffered reads |
| Mapped streaming (`mapped`) | Leave the shared weights mapped from the model file | Explicit buffered reads |
| Ordinary mmap (`mmap512`) | Map from the model file | Map from the model file |

Both streaming modes run the same initial capture pass to identify tensors. Only the anonymous mode rebinds the shared tensors to separate buffers. The runner verifies the initial mapping, arguments, CSV settings and presence or absence of the anonymous copy in the engine log. Ordinary mmap disables the entire expert streamer. Its CSV contains an unused default value for `dense_weights`.

## Conditions and scoring

- Kimi-VL-A3B-Instruct Q4_K_M text only. Identical AVX2 executable, model, kernel and startup image to the previous restart trial. Greedy one-shot ChatML, 512 context, 512-token microbatch limit, 64-token output cap and a single CPU inference thread. The streamers use four buffered readers, no explicit expert cache, no speculative decoding, no expert dropping and no prefetch.
- Intel Xeon Platinum 8573C KVM host with four CPUs of quota and a 16 GiB memory limit. Four independent ordinary mmap references evaluated each full input on the larger host. Every other request used a separate Linux 6.12.113 guest with one CPU, 8 GiB assigned and zero swap. No physical budget PC was available.
- Two new synthetic documents. In each, one anonymous streaming guest wrote a private snapshot after the initial prompt and before sampling. Subsequent guests all loaded that same file. The question changed in the trail guide. The room and time changed in the orchestra notice. The scorer independently verifies the longest shared token prefix, leaving at least one token to recompute. Each document had two repetitions of all three modes. Repetition two reversed the order.
- Before every launch the runner requested model eviction and, on return, snapshot eviction using `POSIX_FADV_DONTNEED`. Lower caches are uncontrolled. The guest and process start fresh. The saved prompt is intentionally available. Time starts after boot immediately before snapshot verification, or at engine launch for the initial visit. First text is the first non-whitespace update. Final text is the last visible update. Exit includes cleanup. Internal load and prefill clocks exclude verification and restoring the snapshot.
- Within each document and repetition we compute 100 × (1 − mapped streaming / control) and take the median of the two changes. Positive values favor mapped streaming. For the primary prediction against anonymous streaming we required at least 10% less time to first text with no increase in time to final text, exact streamed output IDs, at most 3 GiB process peak RSS, zero swap, verified equal positive reuse and equal streamed prompt reads on both tasks.
- Against ordinary mmap we separately required at least 40% lower peak process RSS and no more than 10% longer to first text on each task. The four corresponding returns per task must finish with verified matching prefixes and reference output IDs. A failed ordinary run leaves its document comparison unassessed. We score exact answers separately, trimming only outer whitespace.
- Expert bytes are requests measured by the buffered reader. Ordinary mmap has no such counter. We model two full file reads for each snapshot, verification and reload. Host input measures the child process tree in 512-byte blocks, including guest boot and shutdown. It cannot identify physical SSD traffic. Peak process RSS excludes unmapped file cache and kernel memory. Anonymous and file-backed RSS samples come from decode, so they need not sum to the peak.

## Reproduce

To check the complete published analysis from the recorded inputs and counters without weights, run this command at the lab root.

```sh
python3 -B experiments/guest8/replay_decode.py dense
```

For live Linux x86-64 tests, build the [same snapshot-capable engine](RESUME.md#replay-and-reproduction). This experiment needs no extra engine patch. Set `ENGINE` and `MODEL` to the executable and pinned GGUF. The following runs one example on your machine. These commands impose no guest memory limit. Ordinary mmap can exhaust available memory. The JSON and the snapshot both contain recoverable input text. Use only your own trusted files from the same build and model. Use a new private directory for every set.

```sh
PLAN=results/kimi-dense-plan.json
PLAN_SHA=e370fe03a5fce537fc9ac20df94660529f9770d06874cd00269a24f8afe39b66
PRIVATE=$(mktemp -d "$HOME/kimi-dense.XXXXXXXX")
run_kimi_mapping() {
  cell_id=$1
  shift
  python3 -B experiments/guest8/ngram_trial.py run-cell --on-this-host \
    --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --engine "$ENGINE" --model "$MODEL" \
    --cell "$cell_id" --result "$PRIVATE/$cell_id.json" "$@"
}
run_kimi_mapping guest-lockers_prior-r1-save
for mode in load mapped mmap512; do
  run_kimi_mapping "guest-lockers_reopen-r1-$mode" --saved-result "$PRIVATE/guest-lockers_prior-r1-save.json"
done
```

Replace `lockers` with `rehearsal` for the second document. The single-cell runner records the local build hash. The registered driver checks the original binary hash. For all 18 launches, put the [guest boot files](README.md) in `GUEST_BUILD`, and use an absolute `SHARE` directory containing the checkout, model, engine and room for a fresh results directory. Keep the private files on this machine. The scorer can preserve terminal failures even if the driver exits nonzero.

```sh
python3 -B experiments/guest8/ngram_trial.py run-host --share "$SHARE" \
  --build "$GUEST_BUILD" --engine "$ENGINE" --model "$MODEL" --timeout 1200 \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output-dir "$SHARE/kimi-dense-runs"
python3 -B experiments/guest8/dense_summary.py --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --raw-dir "$SHARE/kimi-dense-runs" --check-snapshots --out ./my-dense-summary.json
```
