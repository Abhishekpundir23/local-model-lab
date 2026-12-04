# Waiting for Kimi to answer a longer notice on 8 GiB

**Adding 226 input tokens increased the streaming model's median wait for the first visible text from 26.6 to 62.0 seconds.** It produced the same correct 12-token answer at both lengths. Its peak process RSS stayed at 2.65 GiB and generation speed stayed near 3.2 tokens/s. The longer wait came mainly from processing the input document. This was a one-vCPU, zero-swap Linux guest on an AMD EPYC 9V74 cloud host. [Measurements, commands, timings, outputs and all eight boot logs](../../results/kimi-guest-length-trial.json)

| Prompt and loading method | Completed | First visible text, both runs in order (s) | Median first visible (s) | Median process wall (s) | Median prefill (s) | Max process RSS (GiB) |
|---|---:|---|---:|---:|---:|---:|
| 85 tokens, ordinary mmap | 2/2 | 47.6, 28.4 | 38.0 | 41.5 | 35.2 | 7.69 |
| 85 tokens, buffered expert streaming | 2/2 | 27.1, 26.1 | 26.6 | 30.5 | 19.0 | 2.65 |
| 311 tokens, ordinary mmap | 0/2 | both failed | — | — | — | — |
| 311 tokens, buffered expert streaming | 2/2 | 64.7, 59.2 | 62.0 | 65.9 | 53.7 | 2.65 |

The streaming arm exceeded the preregistered 10-second threshold by a wide margin. Its median first-visible time rose by **35.4 s**, and median prompt processing rose by 34.7 s. Both original loading methods produced identical token sequences on the short input. Each successful streaming run requested 10,221.8 MiB of expert data during generation, including the runs with the longer prompt. The generated answer was identical, and this counter excludes prefill reads.

**Why the long mmap cells are blank.** In both fresh boots the model process exited on signal 11. User-Mode Linux reported a host-side memory or mapping-limit error while applying guest mappings. The boot logs give 7.67–7.68 GiB as the peak of the guest command's process tree. The logs cannot distinguish the reported possible causes or predict how a native 8 GB laptop would behave. These cells produced no usable latency measurements. The joint hypothesis covering both loading methods and the proposed 20% streaming advantage on long inputs remain unassessed.

**Separate correctness check.** After those failures, we ran one ordinary mmap reference on the native 16 GiB host, using the same binary, weights, one compute thread and the 311-token prompt. It emitted the same 12 IDs as both streamed long answers and returned “Friday, 4:30 pm, Alder Room.” This additional result establishes agreement with a reference that could finish. Its latency and RSS are excluded from the guest comparisons. [Native reference, command and decision record](../../results/kimi-guest-length-native-reference.json)

## What changed between the two inputs

Both repair-café notices say that Friday laptop drop-off at the South Desk at 3 pm has been corrected to **4:30 pm in Alder Room**. Both end with the same question and requested one-line format. The long version adds four ordinary announcements before the outdated notice and correction. The distance between the correction and the question stays the same. Success requires the corrected details and the requested format. The test uses Kimi-VL-A3B-Instruct's text weights at Q4_K_M. [Frozen prompts, order, thresholds and scoring rule](../../results/kimi-guest-length-plan.json)

## How to repeat it

Use the pinned Kimi engine with the deepseek2 layout and lazy mmap patches from the [build instructions](../KIMI-STREAM.md#reproduce-on-linux-x86-64). Prepare the [8 GiB Linux guest](README.md). Put the kit, executable, weights and output directory under the filesystem path passed to `--share`. The plan checks the SHA-256 of the measured executable. A new native build can produce a different executable hash. For that replication, copy the plan, replace only `engine.sha256` in the copy, and pass the same copy to both commands with `--plan`. Record the machine and build details with the results.

```sh
python3 experiments/guest8/length_trial.py run-host \
  --share "$SHARE" --build "$GUEST_BUILD" \
  --model "$MODEL" --engine "$ENGINE" --output-dir "$SHARE/guest-length-run"
python3 experiments/guest8/length_summary.py \
  --raw-dir "$SHARE/guest-length-run" --out ./my-guest-length-summary.json
```

The runner boots a fresh guest for each measurement. It calls POSIX_FADV_DONTNEED on the host model file before boot and stores the success or failure of the request. The guest cold-starts both the process and its kernel page cache. Host and storage caches below it remain outside the experiment's control.

A failed cell produces a failure receipt, and the host runner returns a nonzero exit status after trying all scheduled cells. Run the summary on that directory to retain the failures alongside successful runs.

**Timing.** Inside the guest a monotonic clock starts just before process launch. The first-visible timer stops on the first flushed CLI event whose assembled answer contains non-whitespace text. Reasoning-only and empty events do not start the answer. The complete-process timer includes normal termination. The raw output also retains the last visible-text update, the first token event, and the engine's separate load, prompt and decode measurements. Guest boot and host setup are excluded.

**Memory and reads.** Peak process RSS comes from Linux `wait4`. The guest's 8 GiB also covers its own kernel and filesystem cache. Mapped weights can raise process RSS even when the kernel can reclaim those pages. In the streaming arm, shared weights stay in anonymous memory and selected experts are read through buffered hostfs with zero explicit expert cache. The engine counts expert bytes requested during generation. Ordinary mmap performs demand paging and has no corresponding expert-byte counter. The host's block counters cover the whole guest boot, inference and shutdown. Neither read metric identifies physical laptop SSD traffic.

The host CPU and virtual storage, single guest vCPU, short answer, and one topic limit the comparison. A warm chat server and a physical desktop under memory pressure can produce different first-answer times. The input-length comparison alone cannot establish how accurately any automatic document selector would find the correction.
