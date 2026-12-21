# How much CPU time can we save by grouping questions about the same document?

[Preregistered plan and questions](../../results/compute-reuse-plan.json) · [Raw answers, IDs, timing and receipts](../../results/compute-reuse-trial.json) · [Scheduler](work_reuse.py) · [Offline audit](work_reuse_summary.py)

**21 December 2026. Grouping delivered 1.39× and 1.50× the four-question batch throughput on the same single virtual CPU. The full test failed on capitalization.** We ran Qwen3.5 2B Q4_K_M locally in four fresh Linux guests with 8 GiB RAM and no swap. Each pair saved 850 of 2,212 prompt evaluations (38.4%). Guest CPU time and elapsed time both fell 28.2% in the first pair and 33.3% in the reversed pair. Including server startup the batches finished 24.2% and 29.9% sooner.

The preregistration required both time savings to reach 15% in **each** pair, fewer prompt evaluations, identical inputs and output tokens, no truncation or swap, and four exact answers. Every boot returned the same IDs and text, including stop tokens. All passed the timing and equivalence checks. Each scored **2/4** on the frozen answer key. The model gave `Oak` and `Sky` correctly but wrote `Blue` and `White` where the document required `blue` and `white`. We retained the case-sensitive test. Grouping remains opt-in. The desktop chat setting is unchanged.

## Four live batches

| Boot | Prompt tokens evaluated | Reused | Batch CPU s | Batch wall s | Startup s | Startup + batch s | Server peak GiB | Host input GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01-fifo | 2,212 | 0 | 41.14 | 41.14 | 9.79 | 50.93 | 1.382 | 1.220 |
| 02-grouped | 1,362 | 850 | 29.52 | 29.52 | 9.10 | 38.62 | 1.382 | 1.193 |
| 03-grouped | 1,362 | 850 | 28.16 | 28.16 | 7.74 | 35.90 | 1.382 | 1.193 |
| 04-fifo | 2,212 | 0 | 42.22 | 42.23 | 8.96 | 51.19 | 1.382 | 1.193 |

Each batch includes tokenization, scheduling, generation and restoring input order. Guest CPU combines server user and system ticks with client process time. At this resolution the two times are nearly identical. Grouped scheduling took 0.10 and 0.14 ms. Tokenization across all four prompts took 18–24 ms per batch. The client peaked below 26 MiB. The guest server reported zero additional storage read bytes during each batch after startup. This does not imply that loading the model was free. The cloud host reported a Xeon Platinum 8573C with a four-CPU quota and 16 GiB cgroup limit.

### Who waited longer?

Each cell gives first visible text / stream completion in seconds from the start of the batch, including time waiting behind other jobs. For each prompt these are measurements at the streaming client. The optional command prints the batch together at the end. Per-request submission times, stream events and token IDs are in the raw report.

| Boot | A1 | B1 | A2 | B2 |
|---|---:|---:|---:|---:|
| 01-fifo | 10.93 / 11.12 | 20.82 / 21.01 | 31.02 / 31.22 | 40.95 / 41.14 |
| 02-grouped | 11.15 / 11.35 | 25.46 / 25.66 | 15.19 / 15.39 | 29.32 / 29.52 |
| 03-grouped | 10.92 / 11.11 | 24.21 / 24.40 | 14.55 / 14.73 | 27.94 / 28.16 |
| 04-fifo | 11.93 / 12.12 | 21.92 / 22.11 | 31.99 / 32.18 | 42.04 / 42.23 |

A2 finished 15.83 and 17.45 seconds sooner. B1 moved back a position and finished 4.64 and 2.29 seconds later. The first job gained no reuse. Although A2 and B2 shared 540 and 512 tokens with their predecessors, only 439 and 411 were actually reused. Both still evaluated the last 128 input tokens. A useful follow-up is to compare waiting time and throughput with a limit on how far an older job can be pushed back, on different documents with less overlap and longer answers.

## How one slot can do less work

Take one person's four already pending questions in order A1, B1, A2, B2. A1 and A2 begin with the same synthetic festival handout. B1 and B2 begin with the same delivery manifest. The questions at the end differ. Both arms tokenize the full queue, use the same prompt caching settings and start with A1. FIFO submits the original order. Grouping chooses the pending prompt sharing the longest **exact token prefix** with the last prompt, using the oldest on ties. It executes A1, A2, B1, B2 and restores the input order for the caller. It reuses model state, never a previous answer.

This combines familiar prefix scheduling and llama.cpp checkpoint reuse. There is no change to model weights, arithmetic precision or the underlying processor. Qwen3.5 has recurrent state. The prefix that two prompts have in common can be longer than the state the engine can actually restore. We charge `timings.prompt_n` and report `timings.cache_n` from the server. The shared string length and `tokens_cached` are unsuitable measures of avoided work.

These are favorable conditions for reuse. The documents are identical down to the start of each question and the replies are short lookups. A single new question has no sibling, and generating long answers can dominate any prompt savings. Dependent chat turns cannot be rearranged. Both arms pay for tokenizing all requests up front. An interactive client can instead start its first request before the rest arrive. The scheduler cannot know future requests. We make no estimate of a benefit for interactive chat or a physical PC.

## Try a local batch

The optional [Python tool](../../batch.py) is separate from the desktop app. It uses the cached, hash-checked Linux x64 b12939 archive and Qwen3.5 2B Q4_K_M from the lab launcher. It never downloads files. Close any chat using the same cache, then run from the lab root with Python 3.11 or later.

```sh
python3 -B batch.py --group <<'JSON'
[
  "The store opens at nine and closes at five. When does it open?",
  "The market sells pears on Monday and plums on Friday. What is sold on Friday?",
  "The store opens at nine and closes at five. When does it close?",
  "The market sells pears on Monday and plums on Friday. What is sold on Monday?"
]
JSON
```

Omit `--group` for FIFO. These tiny prompts illustrate the format only. Use `--cache PATH` to change the cache. Input is a JSON array of 1–16 independent plain-text prompts from a **single user**. The input limit is 256 KiB total and 1,000 tokens per formatted prompt. The command launches one authenticated loopback server, submits the batch and closes it. The returned array is in input order. Each entry includes the answer, stop reason, prompt tokens evaluated and tokens reused. A stop of `limit` means the 24-token answer budget was reached. Check for incomplete answers. The program does not log prompts or store the conversation. Keep input, shell history and stdout private.

The [CLI check](../../results/compute-reuse-cli.json) exercises the public questions on the Linux host. This tool uses nonstreamed responses and private session authentication. The benchmark uses streaming to time first text. The benchmark never takes user input. To reproduce the CLI check, wrap the original synthetic questions exactly once using the batch tool's own template. From the lab root run the following with and without `--group`. Use only public evaluation data when saving results.

```sh
python3 - <<'PYTHON' | python3 -B batch.py --group
import json
from pathlib import Path
plan = json.loads(Path("results/compute-reuse-plan.json").read_bytes())
print(json.dumps([r["prompt"].removeprefix("<|im_start|>user\n").removesuffix(
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") for r in plan["requests"]]))
PYTHON
```

## Audit and reproduce

The benchmark uses Qwen3.5 2B Q4_K_M and llama.cpp b12939, CPU only, one thread, one 1,024-token slot, four recurrent checkpoints, 128-token minimum checkpoint step, no extra RAM prompt store and no repacking. Every boot starts with a new server, normal warmup, and an empty task history. Within the boot the slot stays warm. The host advises model page eviction before each boot. The host filesystem, virtual device and lower caches remain uncontrolled. Whole-boot input is the change in `ru_inblock` for host children times 512. Guest server I/O counters may miss hostfs traffic. Neither establishes physical SSD reads. No physical computer was tested.

Audit the four archived cells and two pairs from the lab root, without weights or network access.

```sh
PLAN=results/compute-reuse-plan.json
SHA=1b27be3190849a930293d271305aa22b22988c9f752f1eb0657c2a9410a34524
python3 -B -m unittest discover -s experiments -p 'test_work_reuse*.py'
python3 -B -m unittest discover -s experiments -p 'test_batch.py'
python3 -B experiments/guest8/work_reuse_summary.py --plan "$PLAN" --plan-sha256 "$SHA" \
  --verify results/compute-reuse-trial.json
```

To run live, prepare the [guest](README.md) in a dedicated share containing the checkout, official extracted runtime and verified model. Use the file digests in the plan and [source manifest](../../sources.json). The archive digest identifies the distribution. The runner checks the server executable, model, guest kernel, initramfs and guest script hashes before starting. The initramfs digest depends on local system files. If necessary, freeze a separate copy of `compute-reuse-plan.json` with your build digest and record its new SHA before running. Use a fresh output path.

```sh
export TMPDIR=/dev/shm
python3 -B experiments/guest8/work_reuse_host.py --share "$SHARE" --build "$GUEST_BUILD" \
  --model "$MODEL" --engine "$LLAMA_DIR/llama-server" --output-dir "$SHARE/queue-runs" \
  --plan "$PLAN" --plan-sha256 "$SHA"
python3 -B experiments/guest8/work_reuse_summary.py --plan "$PLAN" --plan-sha256 "$SHA" \
  --raw-dir "$SHARE/queue-runs" --out my-queue-report.json
```
