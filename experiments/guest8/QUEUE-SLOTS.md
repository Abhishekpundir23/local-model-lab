# Reusing two documents while answering questions in order

[Registered plan and inputs](../../results/queue-slots-plan.json) · [All eight boots and raw answers](../../results/queue-slots-trial.json) · [Policy](queue_policy.py) · [Audit](queue_slots_summary.py) · [Use the tool](#try-it-offline)

**22 December 2026. Both blocks passed the registered test.** In a six-question Qwen3.5 2B batch, looking ahead at submitted prompts let two memory slots do the same amount of prompt work as grouping by document, while keeping the original request order. This took 34.49 and 34.75 seconds, saving **26.6% and 24.0%** of batch time versus the single-slot arrival order. The CPU savings were 26.6% and 24.0%. The server used 54.4 MiB more peak RSS. The improvement is opt-in.

**What changed at the interruption?** Before question C, one slot had the volunteer roster and the other had the library schedule. The roster had been touched more recently. LRU discarded the schedule. Looking at the already queued B2 and B3 questions showed that the schedule was still useful. Replacing the roster instead let B2 reuse 387 tokens. Over the whole batch, this saved 13.7–15.0% of the CPU time and wall time compared with LRU at the same slot capacity.

All eight boots returned the same 21 output IDs per batch, including end tokens, and 6/6 exact answers. All 48 stream completions confirmed the requested slot. There was no swap. The rule required at least 15% less CPU time **and** batch wall time than FIFO and at least 5% less than LRU in each block. It also required fewer evaluated tokens than both, at most 256 MiB extra server peak RSS over FIFO, and complete, exact, identical answers with matching input and output IDs.

## Batch results

| Boot | Exact | Evaluated | Reused | CPU s | Wall s | Startup s | Startup + batch s | Server peak MiB | Host input GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01-fifo | 6/6 | 2,211 | 388 | 46.98 | 46.99 | 8.59 | 55.58 | 1434.7 | 1.193 |
| 02-grouped | 6/6 | 1,485 | 1,114 | 33.16 | 33.17 | 7.67 | 40.84 | 1434.7 | 1.193 |
| 03-lru | 6/6 | 1,872 | 727 | 40.59 | 40.59 | 6.86 | 47.45 | 1489.1 | 1.193 |
| 04-ahead | 6/6 | 1,485 | 1,114 | 34.49 | 34.49 | 8.47 | 42.96 | 1489.0 | 1.193 |
| 05-ahead | 6/6 | 1,485 | 1,114 | 34.75 | 34.75 | 8.76 | 43.51 | 1489.1 | 1.193 |
| 06-lru | 6/6 | 1,872 | 727 | 40.25 | 40.25 | 9.17 | 49.43 | 1489.1 | 1.193 |
| 07-grouped | 6/6 | 1,485 | 1,114 | 34.04 | 34.04 | 6.95 | 40.99 | 1434.7 | 1.193 |
| 08-fifo | 6/6 | 2,211 | 388 | 45.71 | 45.71 | 6.15 | 51.86 | 1434.6 | 1.193 |

Including server startup, the reductions versus FIFO were 22.7% and 16.1%. The scheduling decision itself took 0.28 and 0.27 ms for Ahead. Client RSS peaked below 25 MiB. The guest server process reported zero storage bytes read during each timed batch after startup. The host input totals were essentially unchanged. The measured savings were in repeated CPU work.

### When did individual answers arrive?

First visible text / stream completion in seconds from the start of the queue. Columns stay in caller order. The stream measurements are at the guest client. Per-request times from actual submission and the final text update are also in the raw report.

| Boot | A1 | B1 | A2 | C | B2 | B3 |
|---|---:|---:|---:|---:|---:|---:|
| 01-fifo | 9.89 / 10.06 | 19.62 / 19.80 | 28.81 / 28.99 | 31.59 / 33.14 | 42.46 / 42.83 | 46.61 / 46.98 |
| 02-grouped | 8.80 / 8.98 | 22.15 / 22.34 | 12.18 / 12.36 | 31.72 / 33.17 | 25.53 / 25.89 | 29.17 / 29.54 |
| 03-lru | 9.73 / 9.92 | 19.10 / 19.29 | 22.76 / 22.95 | 25.44 / 26.87 | 35.99 / 36.36 | 40.20 / 40.59 |
| 04-ahead | 9.58 / 9.76 | 19.08 / 19.26 | 22.76 / 22.95 | 25.46 / 26.89 | 30.52 / 30.90 | 34.12 / 34.49 |
| 05-ahead | 9.41 / 9.60 | 19.39 / 19.57 | 23.05 / 23.23 | 25.70 / 27.16 | 30.79 / 31.16 | 34.38 / 34.75 |
| 06-lru | 9.59 / 9.78 | 19.00 / 19.19 | 22.75 / 22.94 | 25.40 / 26.83 | 35.79 / 36.15 | 39.86 / 40.25 |
| 07-grouped | 9.45 / 9.63 | 22.86 / 23.04 | 13.13 / 13.32 | 32.63 / 34.04 | 26.16 / 26.50 | 29.72 / 30.09 |
| 08-fifo | 9.05 / 9.23 | 18.79 / 18.97 | 27.50 / 27.69 | 30.37 / 31.87 | 41.17 / 41.56 | 45.34 / 45.71 |

Grouping finished the whole batch 1.32 and 0.71 seconds sooner than Ahead. It delayed B1 relative to FIFO by 2.54 and 4.08 seconds. Ahead's worst additional completion delay versus FIFO was zero in the first block and 0.61 seconds in the second. Both approaches improved some jobs more than others. Use grouping when only the final array matters, and consider two slots when partial results are useful in order. The first request is still cold and this test establishes no acceleration for a single question.

## Try it offline

On Linux x64, use Python 3.11 or newer with the desktop app's existing Qwen3.5 2B Q4_K_M and matching llama.cpp b12939 runtime archive. Close the running chat before using the same cache. If you only have the 4B weights, this command will stop. It never downloads missing files. Use `--cache /path/to/cache` for a different location.

The [batch command](../../batch.py) now accepts `--two-slots` to retain two prompt histories and `--json-lines` to emit each answer as soon as it finishes. The two flags are independent. FIFO remains the default. Grouping still returns a complete array in input order and cannot be combined with either flag.

From a checkout you can run `python3 -B batch.py` with these flags, or [build a single file](build_batch.py) and copy just that file to the target machine. It contains the lab code and pinned asset metadata. Keep the weights and runtime in the local cache. The tiny example below illustrates the format. Prompts this short do not benefit from the two-slot policy.

```sh
python3 -B experiments/guest8/build_batch.py lab-batch.pyz
python3 -I -B lab-batch.pyz --two-slots --json-lines <<'JSON'
[
  "The train stops at Oak Street and River Road. What is the first stop?",
  "The help desk opens on Friday. What is the opening day?",
  "The train stops at Oak Street and River Road. What is the last stop?"
]
JSON
```

Send one JSON array of 1–16 independent questions, all from the same user. The complete queue is required up front even for line-by-line output. The command checks every prompt before generation. Each formatted prompt may use at most 1,000 tokens and each answer has a 24-token budget. A stop reason of `limit` means the answer may be incomplete. Check the process exit code because a later error can follow earlier successful lines. Keep any terminal history, input files and output private.

The offline command verifies the cached files, uses an authenticated loopback server and closes it after each batch. It sends no telemetry. The timings in the guest study use streamed replies. In the user command a line is a **complete answer**, so the first line includes all of the first answer's generation. Desktop chat defaults have not changed.

## What the engine did

We tested six independent, pre-submitted questions for one person. A1 and A2 use a volunteer roster, B1 and B2 use a library schedule, C asks for an exact sentence from a short correction, and B3 appends an update to the library schedule. The application does no retrieval or summarization. Reuse is limited to identical token prefixes. The answers themselves never enter the scheduling decision.

| Policy | Execution order | Strategy |
|---|---|---|
| FIFO | A1 B1 A2 C B2 B3 | Use the original single slot. |
| Grouped | A1 A2 B1 B2 B3 C | Start with the first request. Greedily maximize overlap with the preceding prompt. Put replies back in input order. |
| LRU | A1 B1 A2 C B2 B3 | Keep two slots. Replace the least recently used one on a miss. |
| Ahead | A1 B1 A2 C B2 B3 | Keep two slots. On a miss, keep the slot with the longest shared prefix among remaining submitted inputs. |

The two-slot arms still run **one request at a time**. Both pick the slot with the longest matching prefix of at least 128 tokens, favoring the most recently used slot on ties. On a miss, Ahead gives no credit to a future match shorter than 128 tokens. Equal scores fall back to LRU then the lower slot number. A slot represents its latest prompt. The length of a match estimates value. Actual reuse depends on the checkpoints the recurrent model can restore. We charge the server's evaluated token count and log the restored count for each prompt.

The implementation uses only the pending queue. It cannot optimize against unknown future inputs. Six questions on a constructed queue with an interruption tell us little about unrelated requests, interactive conversations or long answers. We make no claims about a faster individual CPU or physical laptop. The experiment concerns prompt processing for Qwen3.5 2B. The [earlier Kimi study](JEPA-GATE.md) tested a different form of reuse during generation. Recent-use ranking remains the Kimi control after three held-out trials.

## Conditions and checks

The [preregistration](https://github.com/Abhishekpundir23/local-model-lab/commit/819e93bb395cfac6ec8290276459d42a9fb6b167) froze the inputs, implementations and decision rules. The control was the [previous single-slot batch experiment](WORK-REUSE.md) at `2617e00`. We pinned the same model, b12939 binary and guest image. We explicitly addressed the slot on every request, including slot zero for the one-slot controls. The public one-token preflight only checked the server API. In this version intermediate stream chunks can report slot -1, so we compare the final event to the requested slot and audit prefix reuse against that slot's own history.

Each arm used a fresh User-Mode Linux boot with 8 GiB RAM, one vCPU, loopback only and zero swap on a Xeon Platinum 8573C cloud host with a four-CPU quota and 16 GiB memory limit. The host issued a model eviction hint before each boot. Lower caches were uncontrolled. One offline CPU thread served Qwen3.5 2B Q4_K_M with normal warmup, no weight repacking, 128-token batches and microbatches, greedy decoding, up to 24 output tokens and no separate RAM prompt store. We requested four checkpoints per slot with a minimum spacing of 128 tokens. Two slots double the total context reservation to 2,048 tokens while keeping the per-request cap at 1,024. Every arm starts without prior user history and keeps its server warm for the six answers.

Batch time begins before tokenizing the whole queue and includes scheduling, streaming and restoring caller order. CPU is the sum of server tick deltas and client process time. The startup-inclusive column adds time from launching the server to readiness. It excludes guest boot, checking the model's digest and downloads. Process peak memory is the server high-water mark. The host input column counts host child input blocks times 512 for the full boot through shutdown. Guest process counters can miss hostfs activity. Neither establishes physical SSD traffic.

## Reproduction

Audit the published measurements without weights from the lab root with Python 3.11 or newer. The audit reconstructs the schedule and per-slot prefixes, checks guest resources, streaming IDs and text, and recomputes the two block decisions. The JSON report retains the raw measurements and receipts.

```sh
PLAN=results/queue-slots-plan.json
SHA=4c6e7722428818fc7d079b5e90fbddb2adf7b1327563d97180e6e3df2ed1056b
python3 -B -m unittest discover -s experiments -p 'test_queue*.py'
python3 -B -m unittest discover -s experiments -p 'test_batch.py'
python3 -B experiments/guest8/queue_slots_summary.py --plan "$PLAN" --plan-sha256 "$SHA" \
  --verify results/queue-slots-trial.json
```

For live replication, use the [guest recipe](README.md) and [model and runtime digests](../../sources.json). Place the checkout, verified weights, runtime directory and output directory under a common dedicated share. If the local initramfs digest differs because of system libraries, freeze a separate copy of `queue-slots-plan.json` with the new digest and document the difference before starting. Use the new path and SHA for both commands. The original output directory must not be reused.

```sh
export TMPDIR=/dev/shm
python3 -B experiments/guest8/queue_slots_host.py --plan "$PLAN" --plan-sha256 "$SHA" \
  --build "$GUEST_BUILD" --share "$SHARE" --engine "$LLAMA_DIR/llama-server" \
  --model "$MODEL" --output-dir "$SHARE/slot-runs"
python3 -B experiments/guest8/queue_slots_summary.py --plan "$PLAN" --plan-sha256 "$SHA" \
  --raw-dir "$SHARE/slot-runs" --out my-slot-report.json
```

The separate [packaged command check](../../results/queue-slots-cli.json) runs on the Linux host with a warm local cache. It builds the single-file tool in a fresh directory, checks FIFO and two-slot delivery with `--json-lines`, and reports arrival times from process launch. It always uses the six fixed public prompts. It records no private inputs or cache paths. To repeat it, set `CACHE_2B` to the preseeded cache and use a fresh report path.

```sh
python3 -B experiments/guest8/queue_cli_check.py --cache "$CACHE_2B" --out my-cli-report.json
```

The Linux host run printed all six correct answers in order in both modes. The first complete line arrived at 11.61 seconds for FIFO and 11.20 seconds with two slots. The last arrived at 46.01 and 32.55 seconds respectively. Both processes exited normally. The host run used the same public inputs as the guest trial. This is a functional check on the same host, with one run per mode. The tested package SHA-256 is `bd09fa211ca27a28b910baf7c969a0764aaacad8b2a4c984c30e3e083bc914be`.
