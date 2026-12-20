# Comparing two equally sized Kimi cache predictors

[Preregistered design](../../results/kimi-equal-plan.json) · [Measurements, raw answers and logs](../../results/kimi-equal-trial.json) · [Training code](jepa_equal.py) · [Audit](jepa_summary.py)

**20 December 2026. Recent-use ranking still requested the fewest bytes overall.** The JEPA-inspired predictor requested 0.32% more than ranking and 0.10% more than the equally sized direct predictor. It lost to the direct predictor on all three new tasks. The registered prediction required at least 1% savings against both controls overall and no per-task increases. It failed. Neither learned policy becomes a default.

| Live policy | Hits out of 10,920 | Requested MiB per token | Total host input (GiB) | Scoring wall time (ms) | Scoring thread CPU (ms) |
|---|---:|---:|---:|---:|---:|
| Recent-use ranking | 1,608 | 727.16 | 33.04 | 50.85 | 120 |
| Direct next use | 1,587 | 728.73 | 32.95 | 70.78 | 170 |
| JEPA-inspired | 1,578 | 729.49 | 35.41 | 66.18 | 120 |

Each row combines 70 generated tokens. The timers sum all 1,820 layer visits per policy. Thread CPU readings include timer calls and advance in coarse 10 ms increments. They cannot resolve small scoring differences. The larger host input for JEPA is concentrated in the first guest boot, the library task. It includes 13.13 GiB of host input despite identical guest prompt demand across policies. This design cannot isolate the cause or establish a speed advantage.

### What changed between the two neural predictors?

The two networks left different incoming pairs at 195 layer visits. JEPA gained 55 hits and displaced 64, costing 53.11 MiB of extra requests in total. The last retained pair of each answer earns no credit. The last column estimates the earlier logistic predictor on the same live routes by offline replay.

| Task | Different incoming pairs | JEPA gains | JEPA losses | Logistic hits in replay |
|---|---:|---:|---:|---:|
| Library CSV | 73 | 21 | 22 | 474 |
| Reminder | 68 | 18 | 25 | 730 |
| Readings | 54 | 16 | 17 | 374 |

The earlier logistic model and JEPA happened to tie at 1,578 hits and 53,544,910,848 requested bytes in aggregate. Their per-task results differ. The logistic replay has no live latency, RSS or storage measurements. Relative to ranking, JEPA gained 141 hits and lost 171. The first pilot and this follow-up now both favor ranking in total requests. Changing predictor size alone has little support here. A useful next test would keep the ranked choice unless a training-calibrated confidence margin is met, then measure displaced hits on new documents.

### Nine live 8 GiB runs

| Task | Policy | Hits | MiB/token | First (s) | Last (s) | Interval (s) | Exit (s) | Peak RSS (GiB) | Host input (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Library CSV | Ranked | 491 | 735.90 | 32.89 | 44.35 | 11.46 | 45.04 | 2.65 | 10.75 |
| Library CSV | Direct | 467 | 741.60 | 31.66 | 43.10 | 11.44 | 43.80 | 2.65 | 10.76 |
| Library CSV | JEPA | 466 | 741.86 | 39.35 | 54.37 | 15.01 | 54.91 | 2.65 | 13.13 |
| Reminder | Ranked | 734 | 705.08 | 44.43 | 57.58 | 13.15 | 58.27 | 2.65 | 11.30 |
| Reminder | Direct | 743 | 702.92 | 44.46 | 59.36 | 14.90 | 59.99 | 2.65 | 11.29 |
| Reminder | JEPA | 736 | 704.48 | 42.50 | 56.38 | 13.88 | 57.37 | 2.65 | 11.35 |
| Readings | Ranked | 383 | 746.93 | 37.07 | 47.31 | 10.24 | 47.87 | 2.65 | 10.98 |
| Readings | Direct | 377 | 748.78 | 36.76 | 46.91 | 10.16 | 47.64 | 2.65 | 10.90 |
| Readings | JEPA | 376 | 749.03 | 36.54 | 46.39 | 9.85 | 46.90 | 2.65 | 10.93 |

The audit reproduced 5,460 layer decisions. All nine runs had identical prompt byte counts and ordered routes **within each task**. All 210 guest token IDs matched the ordinary mmap references. No guest used swap. The largest process RSS was 2,774,564 KiB.

The appointment reminder was the only exact answer. For the library request Kimi wrote `header,shelf` instead of `title,shelf` and inserted a third field into the last row. It identified all three invalid readings but retained the original format instead of writing `time = value`. These errors occurred in the reference too. Both references and guests stopped before the 64-token cap. In table order, the tasks used 72, 181 and 100 prompt tokens, generated 23, 27 and 20 tokens, and requested 7.11, 7.57 and 7.75 GiB during prompt processing. Time to first text ranged from 31.66 to 44.46 seconds. A choice made after processing the prompt cannot reduce those prompt reads.

## What changed from the first trial

In the [first live pilot](JEPA.md), the JEPA-inspired predictor beat logistic regression by 0.21% in requested expert bytes. It also used 13 times as many scoring parameters. For the new trial we kept the JEPA predictor fixed and gave the direct predictor the same inference architecture and parameter budget. Recent-use ranking remained the third arm. The three evaluation documents were written for this test and excluded from training. None of the earlier pilot evaluation prompts entered training.

Both learned predictors use a 12-feature input, including bias, a 12-unit tanh layer and a linear output. Each reads 156 doubles (1,248 bytes) and uses the same inference code. Both use four prior rank arrays plus recent-use scores, totaling 10,368 bytes of history including layer zero. Ranking uses 3,456 bytes of scores. Both learned parameter sets are compiled into the same binary for every arm. Those byte counts exclude code, stack, allocator metadata, traces and shared work buffers.

Both fits used the same 56,316 examples from five public route sequences. The number of independent documents is small. The initial context encoder, optimizer, 300 training steps, squared loss family and available history match. The direct head predicts a centered indicator of reuse on the next step. The JEPA-inspired head predicts four PCA coordinates representing reuse and router rank over three future steps. We project its prediction back to the next-use coordinate and fold the projection into its last layer. No future information enters scoring. The extra output dimensions exist only during fitting. The training targets differ in both horizon and representation, so this comparison cannot separate their effects.

The model is Kimi-VL-A3B-Instruct Q4_K_M in text mode. At each of 26 routed layers the model still chooses and computes six experts. Two of the six stay in existing work buffers until the next step. We used greedy decoding, a 512-token context and prompt microbatch, one inference thread, four buffered read workers, anonymous dense weights, 56 work slots totaling 353,239,040 bytes, and no speculative reads. The cache begins empty after prompt processing. The only intervention is which two experts survive.

## Measurement scope

We rebuilt the research engine and ran the three ordinary mmap references on the host. Each subsequent run used a new User-Mode Linux 6.12.113 guest with 8 GiB assigned, one vCPU and no swap. The order of the three policies rotated across tasks. The host had a 16 GiB cgroup cap, four CPUs worth of quota and a virtualized Xeon Platinum 8573C. Before each process the runner requested eviction of the GGUF via POSIX_FADV_DONTNEED. Guest caches started cold. Underlying host caches and storage were uncontrolled. This is a new holdout on the same class of cloud machine. We have no physical PC replication.

The primary endpoint uses the sum of requested decode bytes over the three tasks. Every request counts, even if the data was already in memory. Host input uses the child-process tree's filesystem input blocks from boot to shutdown. It includes unrelated startup activity and cannot establish physical SSD traffic. RSS excludes guest kernel and unmapped page cache. First and last text are timed from engine launch after boot. The interval is the time between those two events. Reported times are individual observations, with one run of each policy per task.

## Reproduce

To audit without a GGUF, run from the repository root using Python 3.12 and NumPy 2.3.5. The summary retrains and checks the old and new headers, validates raw commands, kernel and memory evidence, and replays actual router selections against every retained pair, token and byte charge. Numerical library changes can change the generated header. The check rejects a mismatch.

```sh
export OPENBLAS_NUM_THREADS=1
PLAN=results/kimi-equal-plan.json
SHA=82fdc5df5d59d874809234fc6f8dff8623711b7270ea1022fc121816538bb426
python3 -B -m unittest discover -s experiments -p 'test_*.py'
python3 -B experiments/guest8/jepa_summary.py --plan "$PLAN" --plan-sha256 "$SHA" \
  --verify results/kimi-equal-trial.json
```

For live replication, follow the [pilot build recipe](JEPA.md#rebuild-the-research-executable) with the same source revisions and patches. Replace just the header generation command with the following from the BigMoeOnEdge source root. Keep the generated file local.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B "$KIT/experiments/guest8/jepa_equal.py" --header core/src/moe/jepa_model.h
```

Our build path was `/workspace/scratch/kimi-equal`. The header SHA-256 starts with `85a10648960c`. Check the full header hash against the plan before use. The binary digest also depends on the build environment. Pin a local rebuild in a fresh copy of the plan if necessary, recording its new path and digest before measurements. Use the lab root, PLAN and SHA above with the prepared [8 GiB guest](README.md), the pinned GGUF, the rebuilt executable and a common share as in the pilot. Use fresh output paths. The guest needs enough space for its memory backing on an executable tmpfs.

```sh
export TMPDIR=/dev/shm
python3 -B experiments/guest8/ngram_trial.py run-host --share "$SHARE" \
  --build "$GUEST_BUILD" --engine "$ENGINE" --model "$MODEL" --timeout 1200 \
  --plan "$PLAN" --plan-sha256 "$SHA" --output-dir "$SHARE/equal-runs"
python3 -B experiments/guest8/jepa_summary.py --plan "$PLAN" --plan-sha256 "$SHA" \
  --raw-dir "$SHARE/equal-runs" --out ./my-equal-report.json
```
