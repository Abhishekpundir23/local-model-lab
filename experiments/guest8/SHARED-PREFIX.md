# Asking a second question about the same document in 8 GiB

On two short documents, an already-open Kimi-VL-A3B-Instruct text session started showing the second answer in a median **9.7 and 8.8 seconds** when it reused the document. Reading the input again took **49.1 and 50.4 seconds** in the same 8 GiB guest configuration. All 16 guest outputs matched their corresponding ordinary mmap reference token for token. [Frozen protocol](../../results/kimi-shared-prefix-plan.json) · [Raw answers, commands, event clocks, hardware and scorer output](../../results/kimi-shared-prefix-trial.json)

| Follow-up question | Shared tokens / full input | First visible text, reread → reuse | Complete visible answer, reread → reuse | Expert reads during input, reread → reuse |
|---|---:|---:|---:|---:|
| Where and by when must the lantern be returned? | 176 / 216 | 49.1 → 9.7 s | 52.5 → 13.1 s | 25.17 → 6.34 GiB |
| Which tune and folder does choir rehearsal require? | 185 / 220 | 50.4 → 8.8 s | 52.9 → 11.0 s | 25.70 → 6.23 GiB |

Each table entry is the median of two sessions per condition. We also paired the repetitions as registered. The reductions in time to first visible text were 78.8% and 81.6% for the lantern, and 79.0% and 85.5% for the choir. Their medians, **80.2% and 82.3%**, both cleared the 30% target. The four follow-ups with reuse took 7.7–9.9 seconds to start. All exceeded five seconds. The first question on each new guest launch still took **66.9–98.0 seconds** to show text. Peak process RSS was **2.65 GiB** across the eight guest sessions, with zero guest swap.

Reusing the prefix saved 74.8% and 75.7% of expert-reader bytes while processing the second input. Generating the actual reply still requested 5.82 GiB for the lantern and 4.16 GiB for the choir in both conditions. The reader operated in buffered mode, so cached pages can serve these requests. Timing on a physical budget PC with its own storage remains unmeasured.

Two of the four distinct answers matched the frozen wording exactly. Kimi returned “East hatch by 19:30” and “Reed room at 16:20” as requested. It returned “trail map and a canvas strap” without the initial “a” and “Valley Light | amber” without “folder”. The same omissions occurred in the native references, and every answer stopped before the 32-token limit.

## What was reused

A decoder stores intermediate attention keys and values (KV) as it reads each input token. If the next request starts with the same tokens in the same positions, the engine can reuse that part of the KV cache and evaluate the new suffix. For a model that streams expert weights, this can avoid rereading weights used to process the shared text.

Both arms keep one Kimi-VL-A3B-Instruct process open. They ask two different questions about the same document, each formatted as a standalone user message. The second question receives neither the text of the first question nor its answer as chat history. Both arms start question one with an empty KV cache. For question two, one arm clears KV and processes the complete message again. The other retains KV only up to the exact token prefix shared with the new message. The engine evaluates the rest. The experiment tests reuse of attention state in the same running process.

Each streamed session runs in a fresh 8 GiB user-mode Linux guest with one virtual CPU, zero swap, a 512-token context, 64-token prompt microbatches, four buffered expert-reader workers and no explicit expert-weight cache. The KVM host is an AMD EPYC 7763 with a four-core CPU quota and a 16 GiB memory limit. Before each session the runner requests eviction of the GGUF from the host file cache. Both questions can still benefit from host and guest caching. Reader counters measure expert weight bytes requested by the engine. Physical storage traffic is unmeasured.

Two ordinary mmap sessions on the host supply reference answers for each question. All ten sessions used the same model and AVX2 executable, built with GCC 14.2 and CMake 3.31.6. Each guest condition is run twice per document in counterbalanced order. Cold first-visible time for question one starts at process launch. For question two the clock starts when the client submits the new request to the already-open process. The final visible update and request return are recorded separately. Process peak RSS covers the whole pair. Each answer is checked both for exact expected text and token-for-token agreement with its own reference.

## Reproduce on Linux x86-64

For your own short UTF-8 file, run `python3 stream_kimi.py --document notice.txt "Where is the meeting?" --ask-again "When does it begin?"` from the lab checkout. The launcher builds the document-capable engine and reports reused tokens for each question. Add `--offline` once the sources and 10.54 GB model are cached. [Setup and requirements](../../README.md#experimental-kimi-on-8-gb)

As an installation check, we ran the launcher on the Linux host with cached source archives and weights and no existing document-mode engine. The offline build and two answers took 7 minutes 21 seconds together. The first answer gave the ticket desk opening time, “09:30”. The second correctly named the west shed and reused 31 of 47 input tokens. This setup check used the launcher's native build, SHA-256 `a846b9e8698d3bb8500280a2666414669c676d00078e80c02a648c70f27ec58c`. The timed guest comparisons above used the AVX2 build recorded in the frozen plan.

Prepare the two pinned source trees and apply the baseline Kimi tensor-layout and lazy-mmap changes from the [Kimi build recipe](../KIMI-STREAM.md#reproduce-on-linux-x86-64). Set `KIT` to the absolute lab checkout. From the prepared BigMoeOnEdge source directory:

```sh
for patch in kimi-segmented-cache kimi-slru8 kimi-independent-prefix; do
  git apply "$KIT/experiments/$patch.patch"
done
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBMOE_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
  -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_OPENMP=OFF \
  -DGGML_CCACHE=OFF -DGGML_LLAMAFILE=OFF
cmake --build build --target bmoe-cli -j2
ENGINE="$PWD/build/cli/bmoe-cli"
```

Set `MODEL` to the pinned local GGUF. On an AVX2-capable Linux PC, the single-cell runner exercises both questions without a virtual machine. From the lab checkout, use a new result filename for each run. Select `guest-lantern_loan-r1-reset` for the matching full-reevaluation control.

```sh
PLAN=results/kimi-shared-prefix-plan.json
PLAN_SHA=d2c8c5b9d0347a1f0a3facbdcaeee552d9d362eb042c0abf58f79eccdcf9447d
python3 -B experiments/guest8/prefix_pair_trial.py run-cell --on-this-host \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --engine "$ENGINE" --model "$MODEL" \
  --cell guest-lantern_loan-r1-reuse --result ./my-lantern-reuse.json
```

To reproduce the registered guest sequence on this host, use the [guest build recipe](README.md). Set `SHARE` to the common parent of the lab checkout, engine, model and fresh output directory. The ten-cell driver verifies the registered executable digest before running. On another toolchain, the single-cell command above records the digest of your local build and verifies the model.

```sh
python3 -B experiments/guest8/prefix_pair_trial.py run-host \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --engine "$ENGINE" --model "$MODEL" \
  --share "$SHARE" --build "$GUEST_BUILD" --output-dir "$SHARE/my-prefix-runs"
python3 -B experiments/guest8/shared_prefix_summary.py --plan "$PLAN" \
  --plan-sha256 "$PLAN_SHA" --raw-dir "$SHARE/my-prefix-runs" --out ./my-prefix-summary.json
```
