# Can Kimi reopen a document faster after a shutdown?

[Plan and prompts](../../results/kimi-resume-plan.json) · [Measurements, answers and raw logs](../../results/kimi-resume-trial.json) · [Engine patch](../kimi-resume.patch)

**17 December 2026.** After a shutdown, a saved prompt snapshot under 10 MiB cut the wait for Kimi's first visible text by **48% on a new question and 56% on a revised document** in an 8 GiB guest. All 12 streamed answers matched the host references token for token, including the revised room and time. Both preregistered targets passed. The gains apply to documents seen before. The first visit still took 94–114 seconds to show text.

## What the user would see

The return visits used two fresh boots per mode. Times below are medians in seconds. The snapshots were created in separate boots during the initial visit. The ordinary mmap references ran on the larger host solely to check answers.

| Return task | Mode | Input tokens reused | First text | Final text | Exit | Input requests, GiB | Host input, GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Harbor handbook | Read again | 0 of 320 | 99.22 | 102.78 | 104.20 | 7.77 | 10.18 |
| Harbor handbook | Restore | 309 of 320 | 51.60 | 54.68 | 55.34 | 4.04 | 9.20 |
| Revised clinic notice | Read again | 0 of 328 | 105.93 | 112.29 | 113.97 | 7.94 | 10.43 |
| Revised clinic notice | Restore | 304 of 328 | 46.12 | 51.93 | 52.67 | 5.71 | 10.01 |

- **Harbor.** Kimi answered `Willow Desk` for wheelchair loans, then `Cedar Kiosk` for a walking map. Restoring cut time to first text by 46.68% and 49.37% in the paired runs. The median reduction was 48.03% to first text and 46.83% to final text.
- **Clinic.** Kimi gave `Room B at 09:15` on the original notice and `Room F at 08:40` on the revision. The question stayed the same. Restoring cut time to first text by 52.00% and 60.38%. The median reduction was 56.19% to first text and 53.53% to final text.

All four distinct answers matched the expected strings. All 64 guest output IDs matched the ordinary references. No output hit the cap. Peak guest process RSS was 2,774,504 KiB (2.65 GiB), with zero swap. Checking the two private files confirmed the expected hashes and positions for all 318 and 328 saved input tokens. A separate check decoded the recorded input and output IDs using the model vocabulary.

## Does the first save erase the benefit?

Each first-visit measurement below is a single observation. The two-visit total includes the full first process, the post-save hash and the median return time through final text.

| Document | First visit | First text, s | Final text, s | Exit, s | Snapshot, MiB | Two visits, s |
|---|---|---:|---:|---:|---:|---:|
| Harbor | Plain | 105.02 | 107.42 | 109.42 | 0 | 212.20 |
| Harbor | Save | 94.48 | 96.76 | 97.47 | 9.44 | 152.19 |
| Clinic | Plain | 110.28 | 116.76 | 119.34 | 0 | 231.63 |
| Clinic | Save | 114.41 | 120.65 | 121.52 | 9.73 | 173.48 |

The median paired two-visit savings were **28.29% and 25.03%**. Hashing took 38 and 33 ms after saving, and 57 and 53 ms on the median reload. First-visit timings varied even though the engine requested the same expert bytes within each document. The data cannot isolate the time spent writing the snapshot from background variation.

## Why the next answer still takes nearly a minute

The engine still loaded the model on each visit. Median model load time on restore was 36.48 seconds for the harbor and 26.38 seconds for the clinic. Evaluating just 11 and 24 remaining tokens still requested 4.02 and 5.69 GiB of expert weights. Many experts can be selected across even a few tokens. Including both snapshot reads, prompt requests fell **48.02% and 28.17%**. The corresponding median host input fell by only 0.98 and 0.42 GiB. Generating each output token still requested 851.8 MiB.

For repeated questions while the process can stay open, the [live document mode](SHARED-PREFIX.md) also avoids model reload. A useful next experiment is to isolate cold model loading from suffix processing on the same hardware. Two short answers per document and a virtual filesystem cannot establish interactive performance on a physical 8 GB PC.

## How the snapshot works

Kimi stores the keys and values it calculates for each input token. A later request can reuse the calculation up to the first token that changes. The [earlier experiment](SHARED-PREFIX.md) held that state in a running process. Here the initial process saves it to a private file before generating the first answer. The process exits and the guest shuts down. Another guest can use the file without keeping the model in RAM between visits.

The file contains the old input IDs, including the question, and sequence 0's attention state. It has no generated answer or expert weights. The runner checks the saved request against this plan, model and executable, then reads and hashes the file. The CPU engine loads it using the pinned llama.cpp sequence API. The engine compares the original and new token IDs and removes the entire suffix from the first mismatch onward. It evaluates at least the final input token to get fresh logits. The scorer independently computes the prefix length from the original input traces and compares the entire generated sequence to ordinary mmap.

The two documents test different risks. A visitor asks about a different service in the same harbor handbook. A second visitor asks the same question after a bicycle clinic changes the volunteer room and time near the end of its notice. Keeping the old answer or matching the question alone would be wrong in both cases.

### Conditions

- Kimi-VL-A3B-Instruct Q4_K_M text only, one AVX2 CPU binary, greedy ChatML, 512-token context, up to 512 prompt tokens per microbatch and 64 generated tokens. All prompts fit in one batch. Four buffered readers, a single inference thread and no extra expert cache.
- Intel Xeon Platinum 8573C KVM host, four CPU quota, 16 GiB memory limit and zero swap. Four independent ordinary mmap reference processes used the larger host. All streamed requests ran in fresh one-vCPU 8 GiB Linux 6.12.113 guests with zero swap. The model, kernel and initial filesystem matched the [previous run](RANKED.md) by SHA-256. No physical budget PC was attached.
- For each document, the first visit ran once without saving and once with saving, in opposite orders across documents. The return visit ran twice per mode, reversing their order. The host requested eviction of the model and any input snapshot before each boot. Lower caches may have stayed warm.
- Timings start after boot just before launching the engine, or just before validating the file for a restore. The first non-whitespace text, final visible update and exit are separate. The first visit includes writing and syncing the file before sampling. For the two-visit total we count the first process through exit, the cost of hashing its file, then the return visit through final text. Each pair uses the same single initial observation per mode. The total excludes idle time and guest boot.
- Primary success required at least 25% less time to first text on each return task, correct full ID sequences in all guests relative to the references, every restored prefix verified, process peak RSS at most 3 GiB and zero swap. Exact text quality ignores outer whitespace only. The separate byte target was at least 15% fewer input bytes on each return task. For both percentages, compute the reduction relative to the plain run within each repetition, then take the median.
- Input bytes here count measured expert-reader requests during prompt processing plus two full file lengths on reload, modeling verification and restore. Dense weights, host cache effects and writes are outside that measure. The child-process input counter covers the whole guest boot through shutdown. Neither measure identifies physical SSD traffic. Peak process RSS excludes unmapped file cache.

## Replay and reproduction

From the lab root, verify the analysis with the original receipts and no model download. This replay checks the recorded hashes, token IDs and counters. The live recipe below also checks the local snapshot contents with `--check-snapshots`.

```sh
python3 -B experiments/guest8/replay_decode.py resume
```

For a live Linux x86-64 run, follow the [ranked build](RANKED.md#reproduce-on-linux-x86-64) through its patches. In the BigMoeOnEdge source directory apply the following **before** configuring and compiling the AVX2 Release build. Set `KIT` to the absolute lab checkout. This experiment leaves the normal launcher unchanged.

```sh
git apply "$KIT/experiments/kimi-resume.patch"
```

**Use only snapshots you created locally with these weights, settings and engine.** Both the file and the logs contain recoverable input text. Use a private directory outside the repository and fresh output names. The experiment publishes synthetic prompts, their token IDs, file lengths and hashes. The binary snapshots stay local. A digest detects changes against a trusted record. It cannot establish where someone else's file came from.

### Try the new-question case locally

Set `MODEL` to the pinned GGUF and `ENGINE` to the rebuilt `bmoe-cli`. From the lab root, run the following commands. Every invocation starts a fresh engine. These single-cell commands record local hardware and build hashes. They do not impose an 8 GiB limit. Replace `harbor` with `clinic` for the revised notice.

```sh
PLAN=results/kimi-resume-plan.json
PLAN_SHA=3a587cf5e2b1edd392937444c9e3b9d70c58d27a032bf7c487853d43e47b328b
PRIVATE=$(mktemp -d "$HOME/kimi-restart.XXXXXXXX")
run_kimi_visit() {
  cell_id=$1
  shift
  python3 -B experiments/guest8/ngram_trial.py run-cell --on-this-host \
    --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --engine "$ENGINE" --model "$MODEL" \
    --cell "$cell_id" --result "$PRIVATE/$cell_id.json" "$@"
}
run_kimi_visit guest-harbor_prior-r1-save
run_kimi_visit guest-harbor_reopen-r1-load --saved-result "$PRIVATE/guest-harbor_prior-r1-save.json"
run_kimi_visit guest-harbor_reopen-r1-plain
```

### Reproduce the registered sequence

The full driver checks the exact executable digest. We used Debian 13 with GCC 14.2, CMake 3.31.6 and Ninja, building in `/workspace/scratch/kimi-resume`. A fresh build from the patch produced a byte-for-byte match to the executable used in the trial. For the full run, prepare the [kernel and initramfs](README.md) in `GUEST_BUILD`. Use the same `PLAN` and `PLAN_SHA`. Set `SHARE` to a private absolute directory containing the lab checkout, engine, model and room for the new output directory.

```sh
python3 -B experiments/guest8/ngram_trial.py run-host --share "$SHARE" \
  --build "$GUEST_BUILD" --engine "$ENGINE" --model "$MODEL" --timeout 1200 \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output-dir "$SHARE/kimi-resume-runs"
python3 -B experiments/guest8/resume_summary.py --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --raw-dir "$SHARE/kimi-resume-runs" --check-snapshots --out ./my-resume-summary.json
```
