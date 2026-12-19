# Can a learned predictor choose better Kimi experts to keep in 8 GiB?

[Preregistered plan](../../results/kimi-jepa-plan.json) · [Live data](../../results/kimi-jepa-trial.json) · [Startup failures](../../results/kimi-jepa-startup-failures.json) · [Engine patch](../kimi-jepa.patch)

**19 December 2026. Keep recent-use ranking as the research baseline.** On three new tasks in a one-vCPU 8 GiB Linux guest, JEPA requested **0.29% more** expert data during generation than recent-use ranking and **0.21% less** than a direct predictor. It requested more than ranking on every task. The preregistered prediction required at least 1% savings against each control on the combined workload, with no task regression. It failed. The desktop app and regular Kimi launcher are unchanged.

| Policy | Requested MiB per generated token | Hits out of 11,388 | History bytes | Parameter bytes used | Total scoring wall time (ms) |
|---|---:|---:|---:|---:|---:|
| Ranked | 713.57 | 1,855 | 3,456 | 0 | 61.46 |
| Direct | 717.11 | 1,809 | 10,368 | 96 | 58.77 |
| JEPA | 715.61 | 1,829 | 10,368 | 1,248 | 71.58 |

Each row combines 73 tokens across three answers. The score and rank histories include an unused dense layer. Both learned heads are compiled into the same executable in all runs. The table lists the parameter data used to compute each score, excluding temporary variables and allocator overhead. Scoring timers include instrumented rank updates and pair selection. Aggregated thread CPU times were 120, 120 and 90 ms, respectively. The CPU readings advance in coarse 10 ms increments on this guest and include timer overhead. They cannot resolve small differences. All runs used the same expert buffers.

**What cost JEPA the lead?** In an exploratory replay, JEPA changed the incoming pair on 539 of 1,898 layer visits compared with ranking. It gained 178 hits and displaced 204. Direct changed 451 pairs, gaining 136 hits and losing 182. Perfect knowledge of the next step would save at most 8.57% of requested bytes over ranking under the same retention constraints. A follow-up should compare a direct network with the same hidden width as JEPA, and test whether changing the ranked pair only when predictions are confident reduces displaced hits. Freeze thresholds on separate training data and use new test documents.

### All nine guest answers

Each task had the same input length, ordered routes, prompt read volume and output tokens across the three policies. All **219 guest token IDs** matched the ordinary mmap references. The two exact answers were parcel JSON (80 input tokens, 28 output) and walking directions (207 input, 30 output). On restocking (95 input, 15 output), the reference and all three policies omitted bracket and washer. All answers stopped naturally. Peak engine RSS was 2,774,560 KiB at most. No guest used swap.

| Task | Policy | Hits | MiB/token | First (s) | Last (s) | Interval (s) | Exit (s) | Peak RSS (GiB) | Host input (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Parcel JSON | Ranked | 635 | 728.76 | 37.84 | 53.31 | 15.47 | 53.85 | 2.65 | 11.55 |
| Parcel JSON | Direct | 612 | 733.44 | 36.56 | 52.04 | 15.49 | 52.76 | 2.65 | 11.54 |
| Parcel JSON | JEPA | 634 | 729.04 | 32.77 | 47.75 | 14.98 | 48.28 | 2.65 | 11.30 |
| Walking route | Ranked | 950 | 679.26 | 49.56 | 64.73 | 15.17 | 65.62 | 2.65 | 11.29 |
| Walking route | Direct | 935 | 682.03 | 49.04 | 64.07 | 15.03 | 64.65 | 2.65 | 11.27 |
| Walking route | JEPA | 934 | 682.30 | 49.42 | 64.89 | 15.47 | 65.83 | 2.65 | 11.35 |
| Restocking | Ranked | 270 | 753.84 | 33.18 | 41.13 | 7.96 | 41.78 | 2.65 | 10.87 |
| Restocking | Direct | 262 | 756.78 | 35.06 | 42.89 | 7.83 | 43.43 | 2.65 | 10.88 |
| Restocking | JEPA | 261 | 757.18 | 37.66 | 45.64 | 7.98 | 46.15 | 2.65 | 10.84 |

The interval runs from first to last visible text. One observation per cell supports no speed ranking. For example, JEPA finished the parcel answer 5.56 s sooner than ranking. About 5.07 s of that difference preceded the first visible text, before retention could save any rereads. First text still took 32.77–49.56 s. The three modes requested identical prompt payloads of 7.25, 7.63 and 7.46 GiB on the respective tasks. Whole-run host input summed to 33.71 GiB for ranked, 33.69 GiB for direct and 33.49 GiB for JEPA. The file cache can serve expert requests, and the small host-input differences do not establish a reduction in physical reads.

## The three policies

Kimi-VL-A3B-Instruct Q4_K_M in text mode chooses six of 64 experts per routed layer, across 26 layers. All six computations run normally. Once a layer has used those experts, two can stay in its existing work buffers for the next decode step. A wrong prediction costs a buffered read. The cache starts empty after prompt processing. There is no speculative prefetch or model retraining.

* **Ranked** keeps the two most active experts among the current six. At every visit, multiply each integer demand score by 7/8, round down and add 64 to the six just used. This reproduces the [prior live policy](RANKED.md).
* **Direct** learns logistic regression for a single question. Will this expert appear among the next six at this layer? The logit suffices for ranking.
* **JEPA-inspired** learns to predict a compact representation of a candidate's future use. During training, a target encoder compresses three future steps into four coordinates using principal component analysis. For each step the input to that encoder is a reuse flag plus six possible rank indicators. We fit and freeze that encoder on training data. A separate 12-unit tanh context encoder and a linear predictor learn to predict these coordinates by minimizing squared error. The fixed inverse projection for the next reuse flag is folded into the prediction head at export. No future observations are available at inference.

Both learners share the same 12 features including a bias. They see the layer index, current rank, updated demand score and the presence and rank of the candidate at the preceding four visits. Both round their scores to integers at a scale of 100,000. All three break ties in router order. The [trainer](jepa_train.py) learns no representation from private chats. It uses [five earlier lab prompts](jepa_data.py) with 376 decode steps from the pinned GGUF. Three were traced with stock llama.cpp and two with the ranked engine. Deduplicating repeated runs and excluding the last three steps of each sequence yields 56,316 candidate examples. They are highly correlated. There are just five training documents.

This is a small adaptation of the [JEPA idea](https://arxiv.org/abs/2301.08243) to expert histories. The prediction target is a learned embedding of routing behavior. We did not use hidden activations or fine-tune Kimi. The two learned policies differ in model capacity, loss and prediction horizon. This comparison can evaluate these implementations as a whole. It cannot isolate the effect of the embedding objective.

## How we measured

One ordinary mmap answer per task on the host supplied the reference token IDs. Each task then used three fresh User-Mode Linux boots, one per policy. The policy order rotated by task. Each guest had 8 GiB assigned, one vCPU and no swap. The cloud host exposed an Intel Xeon Platinum 8573C with a 16 GiB cgroup limit and four CPUs worth of quota. Desktop load and physical SSD performance on a consumer PC remain untested.

The 10,540,748,320-byte GGUF, executable, greedy decoding, 512-token context, 512-token prompt microbatch, 64-token output cap and single inference thread stayed fixed. All guests had four buffered reader workers, anonymous dense weights and the same 56 work slots spanning 353,239,040 bytes. The host requested eviction of the GGUF before each process with POSIX_FADV_DONTNEED. Each guest started cold. Host and lower-level cache contents remain uncertain.

Times start at engine launch after boot. The first and last visible text are measured by observing progress events. Requested bytes count expert payloads read by the engine, including reads served from memory. Host input covers the entire guest process tree from boot to shutdown. Neither counter measures physical SSD traffic. Process RSS excludes kernel memory and unmapped file cache. The [audit](jepa_summary.py) checks the commands, raw token events, guest memory, swap, policy state and every retained pair. It reconciles actual demand and both expert sizes against the native counters. The perfect-foresight field is a diagnostic lower bound on requested bytes computed after each run by counting at most two overlapping experts between adjacent routes.

### Startup failure and recovery

The first attempt set TMPDIR to the workspace filesystem for the User-Mode Linux memory backing. All three parcel processes exited with signal 11 before producing any tokens. Two boot logs reported exhaustion of host memory or mappings. We observed 65,531 mappings for a UML process during the direct attempt with a host vm.max_map_count of 65,530. The third launch was interrupted and has no terminal host receipt. The host cgroup reported no OOM kills. We kept the [original evidence](../../results/kimi-jepa-startup-failures.json) and the successful host references, then restarted **all** guest measurements in the frozen order with TMPDIR=/dev/shm, an executable tmpfs. This restored the memory backing used in earlier studies. No kernel limit, model, executable, policy, task or scoring rule changed.

## Reproduce the experiment on Linux x86-64

### Offline audit without model weights

From the lab root, use Python 3.12 and NumPy 2.3.5. The audit refits the predictors from the committed traces and verifies the SHA-256 of the generated header. Different BLAS implementations or math libraries may produce a different hash. Treat that as a separate build.

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m unittest discover -s experiments -p 'test_*.py'
python3 -B experiments/guest8/jepa_summary.py --verify results/kimi-jepa-trial.json
```

### Rebuild the research executable

Start with the pinned sources and patches in [the in-place recipe](INPLACE.md#reproduce-on-linux-x86-64) through `kimi-slots.patch`, before CMake configuration. Set `KIT` to the absolute lab path. From the BigMoeOnEdge source directory run the following commands. The export stays local.

```sh
git apply "$KIT/experiments/kimi-ranked.patch"
git apply "$KIT/experiments/kimi-jepa.patch"
export OPENBLAS_NUM_THREADS=1
python3 -B "$KIT/experiments/guest8/jepa_train.py" --header core/src/moe/jepa_model.h
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBMOE_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
  -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF -DGGML_OPENMP=OFF \
  -DGGML_CCACHE=OFF -DGGML_LLAMAFILE=OFF
cmake --build build --target bmoe-cli -j4
export ENGINE="$PWD/build/cli/bmoe-cli"
sha256sum "$ENGINE" core/src/moe/jepa_model.h
```

The measured build used GCC 14.2, CMake 3.31.6, Ninja and the path `/workspace/scratch/kimi-jepa`. For a local build with a different executable digest, use a **copy** of the JSON plan. Record the provenance and new binary hash in it before starting. Preserve the exact GGUF, training header and protocols. Use the copy's path and hash in both commands below.

### Run the three references and nine guest sessions

Prepare an [8 GiB guest](README.md) in `GUEST_BUILD`. Set `MODEL` to the pinned GGUF and `SHARE` to a common directory containing the executable, lab, model and a new output directory. The host needs headroom for ordinary mmap and UML. The successful guest launches used an executable /dev/shm with about 8.8 GiB available. Smaller tmpfs mounts may run out of space. From the lab root run the following.

```sh
export TMPDIR=/dev/shm
export OPENBLAS_NUM_THREADS=1
PLAN=results/kimi-jepa-plan.json
SHA=15e77f4be3eb3d36d788ca886f01bc2fb6cff6e9de4fe0f738ab1c52eaf2407f
python3 -B experiments/guest8/ngram_trial.py run-host --share "$SHARE" \
  --build "$GUEST_BUILD" --engine "$ENGINE" --model "$MODEL" --timeout 1200 \
  --plan "$PLAN" --plan-sha256 "$SHA" --output-dir "$SHARE/jepa-runs"
python3 -B experiments/guest8/jepa_summary.py --plan "$PLAN" --plan-sha256 "$SHA" \
  --raw-dir "$SHARE/jepa-runs" --out ./my-jepa-report.json
```
