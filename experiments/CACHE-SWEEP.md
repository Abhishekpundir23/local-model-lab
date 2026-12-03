# How much does an expert cache help Kimi on a CPU?

Among the three streaming settings, a 4 GiB explicit cache gave the shortest median time to a complete answer on both test prompts. It used up to 6.14 GiB process RSS. With the cache switched off, peak RSS stayed below 2.65 GiB. A 2 GiB cache reduced expert reads. Both prompts took longer under that setting than with the explicit cache switched off.

## Complete responses

Timings are medians of two independent runs per prompt and explicit cache size. The ranges show both observed total wall times. Each RSS value is the larger kernel-measured process peak from the two runs. Time to first token includes process launch, model loading, the prompt and the first emitted token event. Prompt evaluation is included in those times. Decode speed covers generation. Expert read volume comes from the engine's generation-only counters.

**Laundry notice, 68 input tokens and 62 generated tokens.** The response included the closed floor, date, time and alternative. It met the 35-word limit exactly using the prespecified whitespace count.

| Expert cache, MiB | First token, s | Prompt evaluation, s | Total wall, s (range) | Decode, tok/s | Peak RSS, GiB | Expert MiB per output token |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 9.5 | 5.9 | 22.8 (20.8–24.8) | 4.65 | 2.65 | 854 |
| 2048 | 11.4 | 8.4 | 25.4 (23.7–27.0) | 4.48 | 4.12 | 385 |
| 4096 | 10.6 | 7.6 | 18.7 (17.6–19.9) | 7.82 | 6.12 | 132 |

**Copy-shop bill, 72 input tokens and 137 generated tokens.** The response opened with a total of 100 rupees and change of 76 rupees. Later it computed the 60-rupee total correctly and again claimed that 100 minus 60 equals 76. The correct change is 40 rupees. The answer also exceeded the requested two short sentences. Every cache setting reproduced this error.

| Expert cache, MiB | First token, s | Prompt evaluation, s | Total wall, s (range) | Decode, tok/s | Peak RSS, GiB | Expert MiB per output token |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 10.2 | 6.6 | 41.4 (39.2–43.7) | 4.38 | 2.65 | 854 |
| 2048 | 11.2 | 7.8 | 44.1 (43.0–45.1) | 4.19 | 4.14 | 466 |
| 4096 | 9.9 | 6.8 | 32.0 (31.6–32.4) | 6.27 | 6.14 | 210 |

For comparison, the one resident reference for the laundry notice finished in 10.5 s at 8.52 GiB peak RSS. The extended resident bill reference finished in 13.4 s at 9.16 GiB. These are single observations. Every repeated stream produced the same token IDs as its corresponding same-cap resident reference. The six completed stream runs per prompt matched all 62 or all 137 output IDs, respectively.

## Run design and limits

The original plan specified 96 generated tokens. The bill hit the cap in each original run. Median wall times for that 96-token prefix at 0, 2,048 and 4,096 MiB were 30.5, 34.2 and 25.5 s respectively. After observing the capped reference, we specified an extension to 256 tokens for the identical bill question and measured one fresh reference plus two new runs per cache setting. The extended bill stopped naturally at 137 tokens, and its first 96 token IDs matched the original reference. The raw data retains both sets of runs and their recorded order. [Original plan, prompts and criteria](../results/kimi-cache-sweep-plan.json) · [Amendment, individual runs and token IDs](../results/kimi-cache-sweep.json)

The experiment used the pinned Kimi-VL-A3B-Instruct Q4_K_M text checkpoint and the CPU streamer with lazy model mapping. The Linux x86-64 test host exposed an AMD EPYC 9V74, a four-core CPU quota and a 16 GiB memory limit. Each request started a new process with four compute threads, four expert I/O workers, a 512-token context, 16-token microbatch and greedy decoding. Each model-file run requested targeted page-cache eviction. All 18 streamed runs confirmed direct expert I/O, used all six routed experts and recorded zero swap. The host and storage device can cache data. A home desktop, other applications and unmapped OS cache require memory in addition to process RSS. The separate 8 GiB guest experiment used a zero explicit cache. [Engine build and guest measurements](KIMI-STREAM.md)

To repeat a cell after building the engine, run the following command from the lab directory. Set `ENGINE` to the compiled executable and `MODEL` to the local GGUF. Change `--cache-mib` to 2048 or 4096 for the other settings. The original JSON plan lists the exact order.

```sh
message='Laundry room update: the washers on Floor 2 are closed Wednesday from 9 am to noon. The Floor 1 washers remain open. Write a notice of no more than 35 words. State where, when, and which alternative residents can use.'
python3 experiments/measure_stream.py "$ENGINE" "$MODEL" stream "$message" \
    --generate 96 --threads 4 --cache-mib 0 --drop-file-cache
```
