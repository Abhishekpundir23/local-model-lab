# Offline language models on an 8–16 GB PC

Local Model Lab runs text chat on your own CPU and works offline after setup. No account or API key is needed.

## Automatic setup in the desktop preview

The [desktop app](desktop/README.md) checks available RAM, CPU threads and free storage. It recommends Qwen3.5 2B or 4B, adjusts the context and CPU settings, and shows the download size before you start. It opens in your browser and keeps conversation text on this computer. Use **Quit** to release the model and close the app.

![The desktop app recommending Qwen3.5 4B in a 16 GiB Linux environment](desktop/setup.png)

The [build instructions](desktop/README.md#build-and-check) produce self-contained launchers for Linux x64, Windows x64 and both Mac architectures. Linux has been exercised end to end. The other targets still need native testing. The app uses one model download of 1.28 or 2.74 GB plus the runtime. In [eight fresh 8 GiB guest boots](desktop/REPACK.md), skipping CPU weight repacking cut peak server memory by about 26% and the wait from Start through a completed answer by 37–42%. The launcher uses this setting for Qwen3.5 2B on single-CPU Linux x64 systems in the 8 GiB tier. Physical laptop performance is still an open question.

Preview 0.1.3 [adjusts CPU and memory settings again before launch](desktop/README.md#resources-can-change-while-setup-runs) if your resources changed during setup. It can also [resume interrupted downloads automatically](desktop/README.md#recovering-an-interrupted-download). When the server cuts a transfer short after saving some data, setup asks for the missing bytes up to twice. The app verifies the whole file before using it.

## Start chatting with the Python launcher

The original command-line route defaults to Qwen3.5 2B and supports manual model selection.

1. Clone this repository or extract its ZIP. On Windows with Python installed, double-click **Start Chat.cmd**. For the command-line route, open a terminal in the folder containing `start.py`.
2. Use Python 3.9 or newer. On Windows, run `py start.py`. On Linux or macOS, run `python3 start.py`.
3. Keep the terminal open. After downloading and checking the files, the launcher opens the local chat. Press Ctrl+C in the terminal when finished.

For a first test, paste a paragraph and ask for a specific field that you can check. On the second launch, add `--offline`. The chat stays on `127.0.0.1`. If a browser does not open, use the address printed in the terminal. Download verification and model loading can take longer on a slow disk.

| What to try | Command on Linux or macOS | One-time weights | What we learned |
|---|---|---:|---|
| Start on 8 GB | `python3 start.py` | 1.28 GB | Qwen3.5-2B handled extraction. It supplied a person's name when a notice gave no evidence for the question. |
| Try a more capable small model on 8–16 GB | `python3 start.py --model qwen-4b` | 2.74 GB | Qwen3.5-4B scored 15/24 exact answers versus 10/24 for 2B on our fixed reading test. It still made arithmetic errors. |
| Compare an AWS-authored Mistral derivative on 16 GB | `python3 start.py --model megabeam` | 4.37 GB | MegaBeam-Mistral-7B is a separate document model. Its tokenizer needed 2,140 tokens for our long test. |
| Compare a Moonshot model on 16 GB | `python3 start.py --model kimi-vl` | 10.54 GB | The launcher disables CPU weight repacking. The text-only server peaked at 9.98 GiB on short prompts. Leave room for the OS and other apps. |

On Windows, substitute `py` for `python3` in the examples. The app downloads an additional 13–26 MB for the compressed runtime, depending on platform, and needs space for its extracted libraries. Use `--cache-dir PATH` to keep these assets on a different drive. Downloads can resume. `--no-browser` prints the local address and `--port 8766` selects a different port if needed. The default context is 2,048 tokens and the server handles one conversation at a time.

The installer has pinned binaries for Ubuntu-compatible x86-64 Linux, Windows x86-64, and Intel or Apple Silicon macOS. We ran the Linux version through the browser with external requests blocked. The Windows and macOS archives passed hash and extraction checks. For another CPU or operating system, supply a compatible llama.cpp server with `--server /path/to/llama-server`. The automatic Linux binary depends on the distribution's system libraries. [Runtime release](https://github.com/ggml-org/llama.cpp/releases/tag/b12939)

### Experimental Kimi on 8 GB

We also ran the 10.54 GB Kimi-VL text model inside a Linux guest limited to 8 GiB. A separate CPU streamer fetched selected experts on demand and matched all 64 tokens of a reference generation. Its first token took about 20 seconds on that prompt. On Linux x86-64 with C/C++17, CMake 3.21+, Ninja, patch and OpenSSL development files installed, the command below builds the pinned engine with two build jobs, caches it, and runs one prompt. It shares downloaded Kimi weights with the ordinary launcher.

```sh
python3 stream_kimi.py "Write a short notice that Tuesday pickup moves to Room B at 3 pm."
```

The default expert cache is 2,048 MiB. The successful 8 GiB guest used `--cache-mib 0 --buffered` because its virtual filesystem rejected direct reads. Add `--offline` after setup. The experiment uses a 512-token context and caps replies at 64 tokens by default. [Comparisons and build details](experiments/KIMI-STREAM.md)

For a single document and question, try the seed-library example below or set `PROMPT` to your own text. With the 64-token reply allowance, the input must fit in 440 tokens including chat formatting.

```sh
PROMPT=$(python3 -c 'import json; print(json.load(open("results/kimi-onepass-plan.json"))["prompts"]["seed_library"]["message"])')
python3 stream_kimi.py --threads 1 --buffered --cache-mib 0 --ubatch 512 "$PROMPT"
```

On two documents in an 8 GiB guest, processing the whole prompt together cut expert reads during prompt processing by 79% compared with 64-token groups. First text appeared 17–20% sooner in paired comparisons, though the wait was still 108–120 seconds. All streamed outputs matched the larger host's reference tokens. Only one document got the exact requested answer. [Single-pass test, mmap failures and offline replay](experiments/guest8/ONE-PASS.md) · [Earlier 16 vs 64 comparison](experiments/guest8/PREFILL-BATCH.md)

To ask several independent questions about the same short text file, keep the model open for the whole set. Replace `notice.txt` with your own UTF-8 document.

```sh
python3 stream_kimi.py --document notice.txt "Where is the meeting?" \
  --ask-again "When does it begin?"
```

The first question processes the whole document. Later questions reuse the portion with identical input tokens. Each question sees the document and its own question. The document mode builds its engine on first use and defaults to one CPU thread, buffered reads, zero explicit expert cache and up to 32 output tokens. The document, question, formatting and reply allowance must fit in 512 tokens. After setup, add `--offline`. [Measured follow-up times on two documents](experiments/guest8/SHARED-PREFIX.md)

If you need to close the model between visits, we tested [saving the document's attention state to disk](experiments/guest8/RESUME.md). In an 8 GiB guest, snapshots under 10 MiB cut the wait for first text by 48–56% on two return visits. Median waits were still 46–52 seconds. This requires a research build. The snapshot and logs contain the original input, so keep them private.

For those return visits, we also [compared three ways of loading Kimi](experiments/guest8/DENSE.md). Leaving the shared weights mapped and fetching experts on demand used 2.09–2.12 GiB of peak process memory. Mapping the whole model used 4.58–7.68 GiB. All modes gave the same answers. The two documents had already been processed and saved.

For a verbatim quotation, add `--prompt-lookup` to let Kimi verify up to three likely next tokens together. In an 8 GiB guest this saved 29.7% of expert reads per generated token on an exact quote. It increased reads by 7.2% on a handover label that required combining facts from different sentences. The option is off by default. [Answers, timings and reproduction commands](experiments/guest8/PROMPT-LOOKUP.md)

For a single prompt, `--layer2-inplace` lets Kimi read two retained experts per layer from its existing work buffers. This experimental option builds a separate engine, uses one CPU thread and buffered reads, and works offline after setup. On two tasks in the 8 GiB guest, it cut expert reads during generation by 13–14% but took longer from first to last text in all four comparisons. Leave it off for normal use. [Results and offline replay](experiments/guest8/INPLACE.md)

A [follow-up with longer answers](experiments/guest8/RANKED.md) tested which two experts to keep. Ranking them by recent use saved a further 3.07% and 5.48% of requested bytes per token. It missed the 4% target on one task. All 12 streamed answers matched the reference tokens, including a capitalization error. First text still took 51–53 seconds with ranking. This patch is for research builds only.

We also [tested a JEPA-inspired predictor and a simpler reuse predictor](experiments/guest8/JEPA.md) in the same two slots. On three new tasks, JEPA requested 0.29% more expert data during generation than recent-use ranking. In a [second trial with equally sized networks](experiments/guest8/JEPA-EQUAL.md), ranking again requested the fewest bytes overall. In a [third trial with a confidence threshold](experiments/guest8/JEPA-GATE.md), JEPA displaced fewer useful experts but still requested 0.09% more data than ranking. All 150 guest output tokens matched their references. Both predictors remain experimental.

## Experimental batch questions on Linux x64

For a queue of independent questions, the offline [batch tool](experiments/guest8/QUEUE-SLOTS.md#try-it-offline) can reuse model work across repeated documents. Use the cached Qwen3.5 2B model and its matching runtime. It accepts a JSON array on standard input and makes no downloads.

| Need | Command |
|---|---|
| Process in arrival order with one prompt slot | `python3 -B batch.py` |
| Keep arrival order and print each answer when complete | `python3 -B batch.py --two-slots --json-lines` |
| Group similar questions for throughput, then return the array in original order | `python3 -B batch.py --group` |

In [eight 8 GiB guest boots](experiments/guest8/QUEUE-SLOTS.md), two slots cut batch time by 24–27% compared with one slot in arrival order. Peak server memory grew by about 54 MiB. Each run answered all six questions exactly. Grouping finished slightly sooner overall but delayed one question by up to four seconds. An [earlier test](experiments/guest8/WORK-REUSE.md) missed the requested capitalization on two answers in both modes. These results apply to the tested document queues. Desktop chat still processes turns normally.

## The research

- [A 284 MiB Kimi cache cut expert reads by 10–13% and delayed both answers in the 8 GiB guest](experiments/guest8/LAYER-CACHE.md)
- [When the eight-token rule missed its target against ordinary LRU on two longer documents](experiments/DECODE-ADMISSION.md)
- [Live Kimi cache test in 16 GiB. An eight-token admission rule reduced reads by 43–48% and completed two answers about 6.5 seconds sooner](experiments/ADMISSION8.md)
- [Kimi expert eviction at 2 and 4 GiB, with live answer times and verified output tokens](experiments/CACHE-POLICY.md)
- [Kimi cache-size experiment with 0, 2 and 4 GiB, complete-answer times, memory, and exact output checks](experiments/CACHE-SWEEP.md)
- [Results, hardware, interpretation, and research priorities](RESEARCH.md)
- [Measurements published by people with physical low-cost PCs](field-evidence.md)
- [Amazon Ergo's weights, cost and streaming evidence](amazon.md)
- [Exact revisions, sizes and download hashes](sources.json)
- [Raw outputs, timings, memory and route traces](results/)

Qwen3.5-2B and 4B, along with MegaBeam-Mistral, use Apache 2.0. Kimi-VL-A3B-Instruct uses MIT. The ZIP contains scripts and measurements. On request the launcher obtains weights from the named quantizer and binaries from llama.cpp. Ergo and Kimi K3.1 Pro have their own license terms. [Qwen model](https://huggingface.co/Qwen/Qwen3.5-4B) · [Kimi-VL model](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct) · [MegaBeam model](https://huggingface.co/asp-prototyping/MegaBeam-Mistral-7B-512k)

## Benchmark the PC you own

After installing a model, use its GGUF and the downloaded `llama-server` executable from the cache. The default cache is `.cache/local-model-lab` inside your home directory. For a server on PATH the following command writes a result file.

```sh
python3 bench.py --model /path/to/model.gguf --threads 4 --context 2048 --runs 3 --out my-pc.json
```

Add `--server /path/to/llama-server` if needed. Use a fresh output filename for each run. Add `--suite stress` for the document and false-premise tests or `--no-repack` to measure a lower-memory option. The JSON includes raw answers, input and output token counts, elapsed time to the first visible text, prompt and generation rates, process startup, and Linux peak RSS and swap. Record PC model, RAM configuration and disk model alongside the JSON. Open a normal desktop session when checking fit for everyday use. A speed result is most informative alongside the answer that produced it.

## License and attribution

The lab's original code is available under the [MIT License](LICENSE). The patches include code from BigMoeOnEdge and llama.cpp under their respective upstream licenses. [BigMoeOnEdge license](experiments/licenses/BigMoeOnEdge-LICENSE.txt) · [llama.cpp license](experiments/licenses/llama.cpp-LICENSE.txt)

The SQuAD 2.0 questions and reference answers in the two reading-test result files are adapted from the Stanford Question Answering Dataset by Pranav Rajpurkar, Robin Jia and Percy Liang. We selected 24 examples and attached local predictions and scores. The dataset material is distributed under CC BY-SA 4.0. Model weights are downloaded from the publishers or quantizers identified above and carry their own terms. [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
