# Does copying a phrase reduce expert reads in 8 GiB?

Prompt lookup reduced expert reads per generated token by **29.7%** when Kimi quoted a sentence verbatim. When Kimi had to combine three facts into a handover label, it **increased** reads per token by **7.2%**. Both comparisons were reproduced in reverse run order. All eight guest output sequences matched the same-weight ordinary mmap controls. The quotation exceeded the registered 15% savings target. [Frozen prompts and predictions](../../results/kimi-ngram-plan.json) · [Raw outputs, per-token counters, clocks and guest receipts](../../results/kimi-ngram-trial.json)

| Task | Expert reads per output token, plain → lookup | Total expert reads during generation, plain → lookup | Accepted / proposed | Target inference passes, plain → lookup |
|---|---:|---:|---:|---:|
| Quote an approved tool-return sentence, 23 output tokens | 851.8 → 598.9 MiB | 19.13 → 13.45 GiB | 15 / 15 | 23 → 8 |
| Combine destination, time and contact, 10 output tokens | 851.8 → 913.4 MiB | 8.32 → 8.92 GiB | 1 / 3 | 10 → 9 |

Both methods quoted the entire approved sentence exactly. On the label they returned `Stone Yard | 09:40 | Niko`. The signed revision named **Priya**. The ordinary mmap reference made the same error, and every answer stopped below the 64-token cap. The label shows how accepting one proposal can eliminate an inference pass while checking the two rejected tokens still costs more reader bytes overall.

| Guest task and decoding mode | First visible text | Complete visible answer | Process exit | Engine decode rate |
|---|---:|---:|---:|---:|
| Quotation, plain | 71.8 s | 84.5 s | 85.1 s | 1.74 tok/s |
| Quotation, prompt lookup | 62.1 s | 72.9 s | 73.6 s | 2.07 tok/s |
| Handover label, plain | 61.5 s | 66.7 s | 67.6 s | 1.74 tok/s |
| Handover label, prompt lookup | 72.4 s | 79.7 s | 80.5 s | 1.25 tok/s |

Times are medians of two fresh launches per condition. Input processing requested exactly the same expert bytes in both arms, 19.14 GiB for the 164-token quotation prompt and 19.56 GiB for the 170-token label prompt. Its wall time varied by about 9–11 seconds between arm medians despite the identical read counts. The smaller timing window from first to last visible text was 12.7 → 10.7 seconds for the quote and 5.2 → 7.3 seconds for the label. Peak process RSS remained below 2.65 GiB in every guest, with zero swap. Physical low-cost PC timing remains unmeasured.

Host-accounted input over a whole guest boot was 12.60 → 12.65 GiB for the quotation and 12.26 → 12.41 GiB for the label. Those counters also cover startup, prompt evaluation and shutdown. The 5.68 GiB saved on the quote was measured at the expert reader during generation. There was no corresponding decrease in whole-boot host input.

## How the comparison works

Kimi-VL-A3B-Instruct normally reads the experts it needs to generate one token at a time. The pinned BigMoeOnEdge engine also supports prompt-lookup decoding. It searches for the last three or more confirmed tokens in the prompt and output so far, then proposes up to three tokens that followed the match. Kimi checks the tokens together and accepts only the leading tokens that agree with its own greedy predictions. If it finds no match, it takes the ordinary one-token path. The lookup needs no second model. Verifying together can save reads when several positions use the same expert. A rejected proposal can spend extra reads.

The two arms use the same 10.54 GB Q4_K_M text weights, executable, input, 512-token context, 64-token prompt microbatch and 64-token reply limit. Each streamed run starts in a fresh 8 GiB, one-vCPU Linux guest with zero swap, one inference thread, four buffered expert readers and zero explicit expert cache. A host-side file eviction request precedes each run. The host is a Linux KVM instance on an AMD EPYC 7763 with a 16 GiB memory limit and a four-core execution quota. The same host runs two plain ordinary mmap controls, one per prompt.

The primary I/O measurement is the total aligned expert bytes the reader requests during generation divided by all emitted tokens. A group of verified tokens shares one bill. The engine charges its first token and writes zero for the other tokens the same pass confirmed. The sum includes work spent checking rejected proposals. Prompt-processing bytes, native memory-mapping counters and host input blocks are recorded separately. The guest's buffered path and host storage cache can satisfy reads, so the expert counts cannot determine physical SSD traffic.

The first-visible and complete-visible clocks start at engine process launch inside the already-booted guest. A final clock includes process exit. We compare complete output token sequences against a fresh greedy ordinary mmap control because batched arithmetic can change a close token decision. Separately, we score the exact requested answer after trimming outer whitespace. [Registration](../../results/kimi-ngram-plan.json)

## Reproduce

For your own short UTF-8 note on Linux x86-64, use the document launcher. Add `--offline` after initial setup. A separate offline launcher check on a pottery-studio note reproduced the requested instruction verbatim and returned “blue drawer” on a second independent question. It used the cached native engine and reused 50 of 68 input tokens for the follow-up. [Launcher setup](../../README.md#experimental-kimi-on-8-gb)

```sh
python3 stream_kimi.py --offline --document notice.txt --prompt-lookup \
  "Quote the complete return instruction exactly."
```

Build the instrumented AVX2 engine using the [source revisions, patches and build flags](SHARED-PREFIX.md#reproduce-on-linux-x86-64). From the lab checkout, set `ENGINE` and `MODEL` to the absolute paths of the executable and the pinned GGUF. These commands measure the quotation on the Linux PC that runs them and save separate JSON receipts. Each is a fresh process. On machines with enough memory the final cell supplies the same-weight ordinary mmap reference.

```sh
PLAN=results/kimi-ngram-plan.json
PLAN_SHA=5e4e3a47b55a387f998795741b52e7d6b06c4a702d5e75645b16010105fadc63
for CELL in guest-signed_notice-r1-plain guest-signed_notice-r1-ngram ref-signed_notice; do
  python3 -B experiments/guest8/ngram_trial.py run-cell --on-this-host \
    --engine "$ENGINE" --model "$MODEL" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
    --cell "$CELL" --result "./my-$CELL.json"
done
```

To replay the ten-cell sequence, prepare the [8 GiB guest](README.md) and put the lab, pinned executable, model and a fresh output directory under `SHARE`. The host driver checks the registered executable hash. The single-cell commands above record the executable hash of a local rebuild. Use a fresh output filename when scoring.

```sh
python3 -B experiments/guest8/ngram_trial.py run-host --share "$SHARE" \
  --build "$GUEST_BUILD" --engine "$ENGINE" --model "$MODEL" \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output-dir "$SHARE/ngram-runs"
python3 -B experiments/guest8/ngram_summary.py --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --raw-dir "$SHARE/ngram-runs" --out ./my-ngram-summary.json
```
