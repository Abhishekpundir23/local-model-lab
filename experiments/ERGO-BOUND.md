# A bandwidth floor for decoding Amazon Ergo on a small PC

We examined three published GGUFs of the full 1.1T-parameter model. The DwarfStar, Firworks and Humanjava files occupy 368.11 GB, 361.23 GB and 285.04 GB respectively. Humanjava has the smallest download, yet Firworks has the lowest weight traffic floor of the three. In the DwarfStar file, the shared expert and attention projections remain BF16. Firworks stores these projections in Q4_K. Humanjava uses Q8_0 for them and applies more aggressive quantization to the routed experts. [DwarfStar checkpoint](https://huggingface.co/antirez/ergo-gguf/tree/6d4d3445d2d0a91250a5c898e1a4fbe05584ef16) · [Firworks checkpoint](https://huggingface.co/Firworks/Ergo-IQ2_S-GGUF/tree/f67cb6c23558e0d09ad7eb2d9c6c5d76e07f0d1f) · [Humanjava checkpoint](https://huggingface.co/HumanjavaEnterprises/Ergo-upstream-GGUF/tree/084a733da485e6a8e6e26f46ee491f701da83754)

## What we measured

The range reader fetched only metadata and tensor descriptors, checked each HTTP 206 response against its requested byte range, and verified all 1,149 tensor lengths against the next offset or end of shard, allowing for alignment padding. It read 15,116,810 bytes from DwarfStar in 61 requests, 6,495,020 bytes across all nine Firworks files in 271 requests, and 6,495,210 bytes across all seven Humanjava shards in 243 requests. It checked the complete set of layer and split numbers. The resulting JSON contains shapes, quantization types, file lengths and example tensor ranges. This experiment measures the serialized layout. It uses the published model graph to infer a minimum traffic requirement. [Upstream Ergo graph](https://github.com/ggml-org/llama.cpp/blob/9b4a75c/src/models/ergo.cpp) · [Quantization block layouts](https://github.com/ggml-org/llama.cpp/blob/9b4a75c/ggml/src/ggml-common.h) · [DwarfStar converter](https://github.com/antirez/ds4/blob/7d40ef8eb20f14850bd9d205537c725bfdb88931/gguf-tools/ergo_quantize.py)

For a conventional single-token decode, the first block has a dense feed-forward network. Each of the following 63 blocks uses eight of 256 routed experts and one shared expert. Every expert has an up and down projection. They occupy distinct tensors for distinct blocks. The selected expert IDs vary by token, but all experts in one projection tensor have identical serialized size. The first two dimensions of each routed tensor contain 33,554,432 weights per expert. DwarfStar stores 256-weight up-projection blocks in 66 bytes (IQ2_XXS) and down blocks in 84 bytes (Q2_K). One pair therefore needs 18.75 MiB. Firworks uses 82-byte IQ2_S blocks for both projections, giving 20.5 MiB per pair. Humanjava uses IQ1_M for routed up projections in 58 blocks, IQ2_XXS for the other five, and IQ2_XXS for all routed down projections. Its model files are counted without the separate calibration artifact. [Amazon model card](https://huggingface.co/Amazon-FMR/Ergo) · [Quantization block layouts](https://github.com/ggml-org/llama.cpp/blob/9b4a75c/ggml/src/ggml-common.h)

| Selected projection bytes for one token | DwarfStar, GiB | Firworks, GiB | Humanjava, GiB |
| --- | ---: | ---: | ---: |
| Eight routed experts × 63 layers | 9.229 | 10.090 | 7.555 |
| One shared expert × 63 layers | 15.750 | 4.430 | 8.367 |
| Attention QKV and output matrices × 64 layers | 18.000 | 5.063 | 9.563 |
| First block’s dense up and down matrices | 1.000 | 0.281 | 0.531 |
| **Total for these projections** | **43.979** | **19.863** | **26.016** |

## Why cache capacity matters

Let *S* be the number of distinct bytes from the listed projections needed in one step and *C* the total capacity of all memory on the fast side of the boundary. At most *C* of those exact serialized bytes can be present when the step starts. At least **max(0, S − C)** bytes must come from outside. This grants the cache perfect knowledge of the next token's routes and its entire capacity for weights. It excludes OS use, activations, KV cache, alignment waste, re-reads, embedding lookups, the output head, norms and router weights. In particular, it does not count all rows of the input embedding just because there is a large embedding tensor. One GiB equals 1,073,741,824 bytes. The bandwidth column uses decimal GB per second.

| File | Total fast capacity | Routed-only floor per token | Floor incl. shared expert | Floor incl. attention and first dense block | Required external bandwidth at 3 tokens/s, all counted projections |
| --- | ---: | ---: | ---: | ---: | ---: |
| DwarfStar | 8 GiB | 1.229 GiB | 16.979 GiB | 35.979 GiB | 115.89 GB/s |
| DwarfStar | 16 GiB | 0 | 8.979 GiB | 27.979 GiB | 90.13 GB/s |
| Firworks | 8 GiB | 2.090 GiB | 6.520 GiB | 11.863 GiB | 38.21 GB/s |
| Firworks | 16 GiB | 0 | 0 | 3.863 GiB | 12.44 GB/s |
| Humanjava | 8 GiB | 0 | 7.922 GiB | 18.016 GiB | 58.03 GB/s |
| Humanjava | 16 GiB | 0 | 0 | 10.016 GiB | 32.26 GB/s |

For other target rates, multiply the per-token byte floor by the target rate. If the PC has a separate GPU, include usable VRAM on the fast side along with RAM when deriving an SSD traffic bound. Count unified or shared memory once. A zero floor means cache capacity alone gives no positive lower bound for that projection set. Actual misses can still be substantial. If another tier can supply bytes, the bound applies to combined traffic across that boundary. The SSD supplies that minimum only when it is the sole backing store.

These results apply to one ordinary, unbatched forward pass per token, with conventional dense matrix-vector kernels consuming the declared GGUF block representation. “Exact” here means evaluating the released quantized matrices and all selected experts. The BF16 publisher checkpoint has different numerical values. A new representation, weight reconstruction, sparse activation kernels that skip provably unnecessary blocks, speculative decoding that accepts multiple tokens per verification pass, and cross-request batching need their own analysis. The ratios above establish a necessary bandwidth under these conditions. Predicting a response time also requires measured storage performance, compute throughput, prompt processing and output length.

## Reproduce

From the project directory, run the following with Python 3 and internet access. No model tensor payload is requested.

```sh
python experiments/flagship-bound.py --checkpoint dwarfstar --output results/ergo-bound.json
python experiments/flagship-bound.py --checkpoint firworks --output results/ergo-iq2s-bound.json
python experiments/flagship-bound.py --checkpoint onecard --output results/ergo-onecard-bound.json
```

To inspect absolute file offsets for any other tensors, pass one or more `--tensor NAME` options. The output records the pinned revision, shard, start byte, length and inclusive end byte. The first four rows of the projection table are additive. The columns of lower bounds are progressively more inclusive and must not be added together.
