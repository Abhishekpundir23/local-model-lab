# Can a confidence threshold prevent harmful Kimi cache evictions?

[Preregistered plan](../../results/kimi-gate-plan.json) · [Raw answers, traces and audit](../../results/kimi-gate-trial.json) · [Threshold fit](jepa_gate.py) · [Engine patch](../kimi-gate.patch)

**21 December 2026. Recent-use ranking won on total requested bytes for a third set of tasks.** The JEPA-inspired policy used 0.090% more than ranking and 0.003% less than direct prediction. It needed 1% savings against both controls, with no regression on any task. It beat both only when sorting labels. Keep ranking as the research baseline. No predictor is enabled in the app.

| Live policy | Hits / 7,800 | Requested MiB per generated token | Host input GiB | Scoring wall ms | Scoring thread CPU ms |
|---|---:|---:|---:|---:|---:|
| Recent-use ranking | 1,294 | 711.04 | 34.62 | 41.38 | 140 |
| Gated direct | 1,288 | 711.70 | 33.72 | 47.13 | 110 |
| Gated JEPA | 1,288 | 711.68 | 34.67 | 58.34 | 120 |

Each policy generated 50 tokens across three fresh held-out tasks. Both learned policies had the same total hits. The small difference in byte counts comes from which layers hit. Each row includes 1,300 scoring calls. The host input column includes guest startup and filesystem effects. It cannot measure physical disk traffic. The model received a host eviction hint before each session. A single run per cell cannot establish a latency advantage.

## The threshold avoided most of the bad evictions

The secondary test passed for both predictors. JEPA displaced 32 ranked hits, down from 124 in unconstrained replay, a 74.2% reduction. It saved 86.97 MiB (0.24%) against **its own ungated replay**. Direct lost 71.0% fewer ranked hits and saved 190.95 MiB (0.53%) on the same comparison. Both also gave up useful changes. JEPA gained just 26 hits in exchange for the 32 it displaced.

| Policy | Different incoming pairs vs ranking | Hits gained | Hits displaced | Total hits |
|---|---:|---:|---:|---:|
| Direct, ungated replay | 362 | 90 | 131 | 1,253 |
| Direct, gated live | 94 | 32 | 38 | 1,288 |
| JEPA, ungated replay | 370 | 102 | 124 | 1,272 |
| JEPA, gated live | 82 | 26 | 32 | 1,288 |

The replay charges the previous pair before scoring the current six experts. It uses the exact ordered routes from each live learned arm and gives no credit to the last pair. The predictors' history depends on routes alone. Replay supplies request counts only. No wall times, storage measurements or RSS are imputed for the ungated controls.

## Live results in the 8 GiB guest

| Task | Policy | Hits | MiB/token | First (s) | Last (s) | Interval (s) | Exit (s) | Peak RSS (GiB) | Host input (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Directions | Ranked | 406 | 714.18 | 34.24 | 42.36 | 8.12 | 42.89 | 2.65 | 11.09 |
| Directions | Direct | 406 | 713.99 | 49.84 | 57.81 | 7.98 | 58.34 | 2.65 | 11.17 |
| Directions | JEPA | 402 | 715.43 | 28.87 | 36.81 | 7.93 | 37.33 | 2.65 | 12.04 |
| Repair | Ranked | 501 | 708.39 | 47.93 | 58.56 | 10.63 | 59.83 | 2.65 | 12.92 |
| Repair | Direct | 494 | 710.50 | 47.51 | 58.24 | 10.73 | 59.20 | 2.65 | 11.84 |
| Repair | JEPA | 497 | 709.55 | 58.08 | 70.47 | 12.39 | 71.41 | 2.65 | 11.88 |
| Labels | Ranked | 387 | 711.05 | 34.47 | 41.23 | 6.77 | 41.75 | 2.65 | 10.62 |
| Labels | Direct | 388 | 710.78 | 32.75 | 39.76 | 7.01 | 40.67 | 2.65 | 10.71 |
| Labels | JEPA | 389 | 710.38 | 34.84 | 41.92 | 7.09 | 42.45 | 2.65 | 10.76 |

The first and last visible text times are measured from engine launch after boot. Exit includes teardown. Peak process RSS was at most 2,774,560 KiB. The cloud host reported a Xeon Platinum 8573C with a four-CPU quota and 16 GiB cgroup limit. Every guest had zero swap. Prompt sizes were 62, 176 and 60 tokens in table order. All policies requested the same 6.73, 7.54 and 6.99 GiB respectively for prompt processing. The retention decision happens after this work, so it cannot save those bytes.

The audit reconstructed all 3,900 layer decisions. Ordered routes agreed across policies. All 150 guest output IDs matched the three ordinary mmap references. The directions, bicycle pickup message and sorted labels were each exact after trimming outer whitespace. A first answer still took 28.87–58.08 seconds. For document questions, avoiding repeated prompt processing is a separate problem worth pursuing.

## What the threshold tests

All three live arms use the same executable and frozen Kimi-VL-A3B-Instruct Q4_K_M text weights. They keep two of the six selected experts per routed layer in existing work buffers after each decode step. A miss fetches the requested expert. The cache starts empty after the prompt. The router and all selected computations are unchanged. Each scoring method uses only history through the current step. We compare token IDs to ordinary mmap running **on the host**. The streamed arms use fresh 8 GiB Linux guests with a single vCPU and no swap. This is a cache test on a cloud machine. It does not establish physical laptop performance.

We froze the [two equal-size networks](JEPA-EQUAL.md) and the five original training traces. The direct network predicts a centered next-step reuse indicator. The JEPA-inspired network predicts a four-dimensional representation of use and rank over the next three steps, projected to a next-use score for deployment. The targets differ in both representation and horizon. No evaluation data entered the fit or threshold choice.

At each training visit, take the sum of the two highest prediction scores and subtract the sum on the two experts selected by recent-use ranking. Use integer scores rounded at a scale of 100,000. The cutoff is the nearest-rank 75th percentile of **strictly positive** differences among 9,386 complete training windows. Direct accepted 691 of 2,760 positive gaps at a cutoff of 9,495. JEPA accepted 675 of 2,698 at 8,505. At inference we compute both choices. Below the model's cutoff we keep the exact ranked pair. The gap measures preference, with no claim that it is a calibrated probability.

Both predictors read 1,248 bytes of parameters plus a four-byte cutoff each, with 10,368 bytes of history versus 3,456 bytes for ranking. The same binary contains both sets of constants in every arm. These figures exclude code, traces, stack and common work buffers. Thread CPU counters advance in coarse 10 ms steps. Scoring wall time includes the fallback comparison.

## Reproduce

From the lab root with Python 3.12 and NumPy 2.3.5, audit the archived runs without any GGUF. This refits the networks, verifies the trained header and cutoffs, reconstructs the actual pairs, and checks hits and bytes at each step.

```sh
export OPENBLAS_NUM_THREADS=1
PLAN=results/kimi-gate-plan.json
SHA=de5b76bc2719572c9f3ffa9e116927a0feebb41f43fa99955cfb40f94150c432
python3 -B -m unittest discover -s experiments -p 'test_jepa*.py'
python3 -B experiments/guest8/jepa_summary.py --plan "$PLAN" --plan-sha256 "$SHA" \
  --verify results/kimi-gate-trial.json
```

For live reproduction follow the [pilot build recipe](JEPA.md#rebuild-the-research-executable) through the application of `kimi-jepa.patch`. Add the following from the BigMoeOnEdge source directory in place of the original header export. Resume the pilot's CMake build. The generated header stays local.

```sh
git apply "$KIT/experiments/kimi-gate.patch"
OPENBLAS_NUM_THREADS=1 python3 -B "$KIT/experiments/guest8/jepa_gate.py" --header core/src/moe/jepa_model.h
```

Our build directory was `/workspace/scratch/kimi-gate/build`. The header SHA-256 starts with `74ec30629c44`. Compare the full hash in the frozen plan. If the binary differs due to build paths, record its digest in a fresh copy of the plan before running. Use that plan and its SHA for both commands. From the lab root use the same guest and share layout as in the pilot.

```sh
export TMPDIR=/dev/shm
python3 -B experiments/guest8/ngram_trial.py run-host --share "$SHARE" \
  --build "$GUEST_BUILD" --engine "$ENGINE" --model "$MODEL" --timeout 1200 \
  --plan "$PLAN" --plan-sha256 "$SHA" --output-dir "$SHARE/gate-runs"
python3 -B experiments/guest8/jepa_summary.py --plan "$PLAN" --plan-sha256 "$SHA" \
  --raw-dir "$SHARE/gate-runs" --out ./my-gate-report.json
```
