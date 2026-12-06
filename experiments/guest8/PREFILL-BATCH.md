# How much can Kimi reuse an expert while reading a document?

On two 273-token documents, increasing Kimi's prompt microbatch from 16 to 64 cut the expert weights requested during prompt processing by **59%**. The first visible words arrived **12.4 seconds sooner** on the pool roster and **4.3 seconds sooner** on the museum booking, comparing medians. All eight guest answers matched the corresponding ordinary mmap reference token for token. [Raw answers, token IDs, timings, commands and guest receipts](../../results/kimi-prefill-batch-trial.json)

| Document | Prompt tokens per batch | Expert reads during prompt (GiB) | First visible text (s) | Last visible answer text (s) | Process exit (s) |
|---|---:|---:|---:|---:|---:|
| Pool roster | 16 | 75.35 | 58.30 | 63.19 | 63.75 |
| Pool roster | 64 | 30.74 | 45.94 | 50.91 | 51.36 |
| Museum booking | 16 | 74.82 | 50.96 | 55.55 | 56.04 |
| Museum booking | 64 | 30.48 | 46.69 | 51.18 | 51.68 |

The table gives medians of two fresh guest runs per row. The primary test required at least 25% fewer expert bytes per input token on each document plus exact same-width token agreement. Both passed, with savings of 59.2% and 59.3%. The secondary test required at least 15% lower first-visible latency on **each** document, measured by pairing the two widths within each repetition. The roster passed at 20.2% (individual reductions of 29.2% and 11.1%). The booking missed at 8.4% (8.8% and 7.9%). With only two repetitions, the roster's 64.8-second first run has a large effect on its median.

All twelve outputs, including the four ordinary mmap controls, ended below the 40-token cap and returned the exact expected line. At either width, the roster answer used the same 17 token IDs and the booking answer the same 16.

```text
Lead: Nia Patel | Station: West pool | Start: 14:00
Group: Willow class | Entrance: Archive gate | Time: 10:45
```

Peak process RSS stayed below 2.65 GiB throughout the eight guest runs, each with zero swap. Every recorded decode step still requested exactly 893,190,144 expert bytes (851.8125 MiB). The improvement comes while reading the document. At width 64 the user still waited about 46 seconds for the first words, and the host could serve many buffered reads from RAM. Measuring the same prompts on a physical 8 GiB PC with its own storage is necessary to establish laptop latency.

## The comparison

A prompt token routes to six experts per routed layer. Two tokens can need the same expert. In the buffered streaming engine, the reader loads an expert's projections once for all the tokens that need it in a physical compute microbatch at that layer. The next group can request the same weights again. Raising the maximum from 16 to 64 tokens gives more of the known input a chance to share each read. Generation still advances one token at a time.

We compared the two widths in fresh 8 GiB Linux guests with one virtual CPU, no swap, the full Kimi-VL-A3B-Instruct Q4_K_M text weights and no explicit expert cache. The host was a Linux x86-64 cloud machine. The 512-token context, messages, greedy decoding, number of active experts, four expert I/O workers and output cap were fixed. The measurement records both the requested width and the effective width logged by the runtime. This run used the previously instrumented engine to count reads during prompt evaluation. [Frozen plan and exact documents](../../results/kimi-prefill-batch-plan.json) · [Model and engine provenance](../KIMI-STREAM.md)

Two documents and two paired repetitions per document establish a small workload. Each native mmap reference used one compute thread on the host and the same microbatch width as the corresponding guest condition. Changing how floating-point work is grouped can affect greedy token choices, so we compared IDs both within each width and across widths. The host reference timings are excluded from the guest comparison.

**What the clocks and bytes mean.** Each request starts from a fresh process. The guest is rebooted each time, and the host requests file-cache eviction on the GGUF before each measurement. The first-visible time runs from process launch through the first non-whitespace answer text. Complete-process time includes shutdown. The reader counts encoded expert bytes requested during prefill separately from decode. Guest buffered reads can hit the host filesystem cache. Boot logs, host block accounting and guest reader counts cannot identify how many bytes reached a physical SSD. Peak process RSS excludes the guest kernel and its unmapped file cache.

## Reproduction

To use the wider batch on Linux x86-64 with an already installed model and streamer, pass the document and question together as `PROMPT`. The standard launcher returned the exact pool-roster answer offline with this command in a separate check after the timed experiment.

```sh
python3 stream_kimi.py --offline --buffered --cache-mib 0 --threads 1 --tokens 40 --ubatch 64 "$PROMPT"
```

Use the [guest preparation recipe](README.md) and the [baseline Kimi build instructions](../KIMI-STREAM.md#reproduce-on-linux-x86-64). Apply the additional [reader-counter patch](../kimi-srrip.patch) and rebuild the engine to record prompt reads. The experiment uses that patch's counters with its optional SRRIP cache switched off.

For the original executable and prepared guest, place the lab, model, engine and output directory under the path identified by `SHARE`. Use a fresh output directory. The runner checks the preregistration and binary digests and saves one receipt per attempt. The summary can also read a directory containing failed cells.

```sh
python3 experiments/guest8/prefill_batch_trial.py run-host \
  --share "$SHARE" --build "$GUEST_BUILD" --model "$MODEL" --engine "$ENGINE" \
  --output-dir "$SHARE/guest-prefill-runs"
python3 experiments/guest8/prefill_batch_summary.py \
  --raw-dir "$SHARE/guest-prefill-runs" --out ./my-guest-prefill.json
```

To measure the two widths directly on a physical Linux PC with a locally rebuilt instrumented engine, choose either document by its name in the plan. The following commands write token IDs and effective context settings alongside timings. For a same-width mmap reference on a machine that can run it, change the mode to `resident` and omit the expert-cache and buffering options.

```sh
CASE=pool_roster  # or museum_booking
PROMPT=$(python3 -c 'import json,sys; print(json.load(open("results/kimi-prefill-batch-plan.json"))["prompts"][sys.argv[1]]["message"])' "$CASE")
for width in 16 64; do
  python3 experiments/measure_stream.py "$ENGINE" "$MODEL" stream "$PROMPT" \
    --ubatch "$width" --threads 1 --generate 40 --buffered --cache-mib 0 \
    --drop-file-cache --out "${CASE}-u${width}.json"
done
```
