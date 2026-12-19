# Does skipping CPU weight repacking help the 8 GiB launcher?

Protocol fixed on 19 December 2026 before collecting paired results. The [0.1 acceptance run](CHECKS.md) spent about 21–22 seconds between entering the loading stage and readiness. That stage includes unpacking the release and waiting for llama-server. This test separates those waits and checks whether a memory saving carries a startup or generation penalty. The earlier Kimi host observation does not answer this for Qwen.

## Intervention and controls

* Use the Linux x64 desktop sources at `79c30f2d6c82c5b2d607dd3e305012ab447ab725`. Rebuild both with Go 1.27.5, CGO off, trimpath, no VCS stamp, stripped symbols. A must reproduce the 0.1 executable SHA-256 `bd9dd2f823f8cece770d93956cb92f117ac9d1dcc3686f0777297d2e2b2ebc92`. B adds only `--no-repack` to the child command. Check the running server flag without saving its command line. No change to the model, quantization, mmap, warmup, verification, chat template or prompt cache.
* Use the manifest's Qwen3.5 2B Q4_K_M and b12939 Linux CPU archive, one thread, 1,024 context, microbatch 128, one slot, greedy, thinking off. Stage and hash both files anew before every boot. Use only loopback, no swap, no browser, one CPU and 8 GiB assigned to each fresh Linux UML guest. The host is a cloud VM. Its page cache is likely warm. Guest boot, staging and download are excluded from Start. No cache drops or concurrent benchmarks.
* Use two tasks in `guest_smoke.py`. The existing manifest task tests a longer prompt with one exact code. The new bulletin task extracts a full notice verbatim to exercise sustained generation. Freeze both in the same commit as this plan. Run eight separate boots in adjacent pairs, in this order.

| Slot | Task | Arm |
|---:|---|---|
| 1 | manifest | A |
| 2 | manifest | B |
| 3 | bulletin | B |
| 4 | bulletin | A |
| 5 | manifest | B |
| 6 | manifest | A |
| 7 | bulletin | A |
| 8 | bulletin | B |

## Decisions

For each task separately, calculate B/A inside each adjacent pair, then the median of the two ratios. Report individual observations and these medians. No significance claims. Use server VmHWM sampled after the answer as the primary memory endpoint. Report launcher VmHWM separately. The memory hypothesis needs at least 20% savings on **both** tasks. Use Start through first nonblank text and through stream completion as the two primary time endpoints. A startup win requires at least 10% lower time on both endpoints for both tasks. Record submit through first text and completion as well. On the bulletin, also compare first through last text elapsed time, requiring at least 16 predicted tokens to use it as a generation check.

A candidate for a default requires the memory target or startup win, all eight successful boots, exact answers after trimming, byte-identical raw text within each pair, matching prompt and prediction counts, normal stop, no swap or leftover server, and at most 10% slower on every time endpoint above for each applicable task. Any changes to defaults must stay within the tested profile. An exact, stable memory saving with a time penalty may justify an explicit option. No automatic change on ambiguous evidence. Keep wrong answers, timing regressions and failures. If the infrastructure fails before any model starts, document the failure and repair it before restarting the series. Do not discard completed observations.

Report the first observed load stage, server appearance and readiness as approximate boundaries. Status polling is 100 ms and the launcher checks health every 250 ms. If a long wait is concentrated in engine startup, make this phase distinguishable to users. Retain guest per-process logical I/O, host block counters, private and file-backed RSS when available. Hostfs and mmap make these insufficient for physical SSD bandwidth claims. Check the shipping app separately with unit tests, platform builds and the actual launch, response and shutdown path.
