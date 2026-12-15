# Is it worth keeping Kimi experts across skipped tokens?

**15 December 2026. Both predictions failed.** On two archived Kimi-VL-A3B-Instruct traces, letting frequently used experts survive a skipped token saved 3.68% and 4.80% of modeled generation reads compared with keeping the first two router choices. Our target was at least 5% on each task. Ranking only the six experts in current use saved more bytes on both tasks.

[Plan frozen before scoring](../results/kimi-retention-plan.json) · [Replay source](retention.cjs) · [All token IDs, step counts and scores](../results/kimi-retention-trial.json)

## What changed

Our [in-place streamer](guest8/INPLACE.md) retains two experts at each of 26 routed layers. It keeps the first two of the current six choices. We tested whether to keep a frequently used expert even when this token skips it. Every policy starts with empty tags after prompt processing, reads all selected weights missing at each layer and keeps exactly two experts per layer for the next step.

| Trace | First two, MiB/token | Rank current six, MiB/token | Allow skipped experts, MiB/token | Saving vs first two | Saving vs ranking current six |
|---|---:|---:|---:|---:|---:|
| Editing | 722.71 | 690.20 | 696.13 | 3.68% | −0.86% |
| Coding | 713.00 | 674.31 | 678.76 | 4.80% | −0.66% |
| Cooking, development only | 693.49 | 643.90 | 644.76 | 7.03% | −0.13% |

The candidate missed the separate 3% target against ranking the current six. The reason becomes clearer when we separate cache hits by how long ago the expert was selected. Each trace contains 14,976 selections over 96 generated IDs, including the cold first step.

| Evaluation trace | Hits recovered after a gap | Fewer immediate repeat hits | Bytes served after a gap, MiB | Fewer bytes served on immediate repeats, MiB | Net extra reads, MiB |
|---|---:|---:|---:|---:|---:|
| Editing | 399 | 509 | 2,183.67 | 2,752.58 | 568.91 |
| Coding | 442 | 528 | 2,438.22 | 2,865.84 | 427.63 |

The skipped experts occupied 1,319 of 4,992 retention decisions on editing and 1,196 on coding. Some returned, but retaining them displaced more immediate repeats than it recovered. The table compares aggregate hit counts by class, so it cannot attribute a particular later miss to a single eviction. The two expert sizes also make a byte comparison more informative than counting hits alone.

**Practical decision.** Leave the existing launcher unchanged. The stronger candidate for a future live test is to rank the current six using recent demand. As a descriptive comparison, that rule saved 4.50% on editing and 5.43% on coding against the first two. This replay cannot establish that the added bookkeeping would make an answer arrive sooner.

## How the replay works

We used the [recorded greedy routes](TRACE.md) of the text component of Kimi-VL-A3B-Instruct Q4_K_M from stock llama.cpp b12939. The traces have appeared in earlier research. Cooking was the development case. Editing and coding were held out from designing this rule. These are two distinct evaluation prompts, with no independent repeated trials. The experiment concerns the decode phase only. The [previous one-pass experiment](guest8/ONE-PASS.md) addressed prompt processing.

For each layer the replay resolves all hits using the previous residents before making a retention decision. Each miss costs the encoded bytes of all three projections, 5,226,496 bytes in 14 layers or 6,307,840 bytes in 12 layers. A completely cold step costs 893,190,144 bytes. Each score starts at zero. After the current requests are charged, the replay multiplies the prior score by 7/8, rounds down and adds 64 if that expert was requested. It records scores even for absent weights. Ties favor current gate order, followed by ascending expert ID. An evicted weight can return only after another paid read.

- **First two** keeps the first two router selections in the current layer.
- **Rank current six** keeps the highest two scores among the current six.
- **Allow skipped experts** keeps the highest two scores among the current six and the previous pair. Only this rule can retain an expert missing from the current selections.

All three hold 297,730,048 bytes of logical weight payload between steps. The first two policies use 52 retained positions and four shared positions. The last needs six shared positions because both old experts might survive while six different experts are being used. The 58 maximum-width positions span 365,854,720 bytes within the existing allocation of 64. The span is 12,615,680 bytes larger than the 56-position span. This is a storage feasibility calculation. It does not measure resident memory. Scores alone would take another 3,328 bytes with 16-bit counters.

## Reproduce without the model

From the repository root, use Node.js 18 or later with no extra packages.

```sh
node experiments/retention.cjs > /tmp/kimi-retention-replay.json
cmp /tmp/kimi-retention-replay.json results/kimi-retention-trial.json
```

The program verifies the frozen plan and all six input files against SHA-256 digests. It validates trace order, unique expert IDs, token counts, geometry, cold starts and accounting. Each result includes the original prompt, the fixed generated IDs and per-step miss counts, requested bytes, hits following a gap and unrequested retention counts. The raw router records and layer sizes remain in [results/routes](../results/routes/).

The cloud worker failed to provision for this run. We executed the calculation in a JavaScript V8 runtime with the archived files supplied from GitHub. A separate implementation that tracks individual buffer positions reproduced the byte totals and hit counts across all 22,464 layer visits. We also ran the command-line code with file and hashing adapters in V8. We could not run the Node.js executable in the lab checkout.

No new inference ran. We have no new answer text, quality measurement, live output parity, first-text time, completion time, peak RSS, swap, device I/O or CPU timing. File-cache state is irrelevant to this calculation. All byte figures are logical expert requests and exclude operating system behavior, dense weights and computation. The model is the smaller Kimi-VL checkpoint.
