# Qwen3.5 2B CPU weight repacking on an 8 GiB guest

19 December 2026 · [Protocol fixed before measurement](https://github.com/Abhishekpundir23/local-model-lab/blob/09fcf578ad514ab6a2df7a9fe7f4fad71460847c/desktop/REPACK-PLAN.md) · [Trial records](../results/desktop-repack) · [Paired analysis](../results/desktop-repack/summary.json)

## Results

All four pairs matched byte for byte, including the 33-token bulletin. The manifest answer was `DU58`. The full public notice matched and excluded the internal note. All eight streams ended normally, all eight guests had zero swap, and no model process remained after quit. Both preregistered targets passed. Neither task exceeded the 10% time regression limit.

The table shows A and B medians across two boots each. Each percentage is the median of the two **paired** reductions. The displayed medians are rounded independently.

| Task | Metric | A · stock | B · no repack | Paired reduction |
|---|---|---:|---:|---:|
| Manifest | Peak server RSS | 1.86 GiB | 1.38 GiB | 25.7% |
| Manifest | Start to ready | 21.97 s | 11.65 s | 46.8% |
| Manifest | Start to first text | 34.18 s | 21.21 s | 37.8% |
| Manifest | Start to completed answer | 34.75 s | 21.76 s | 37.3% |
| Manifest | Submit to first text | 12.20 s | 9.56 s | 21.7% |
| Manifest | Submit to completed answer | 12.77 s | 10.11 s | 20.9% |
| Bulletin | Peak server RSS | 1.84 GiB | 1.36 GiB | 26.1% |
| Bulletin | Start to ready | 29.24 s | 13.73 s | 53.1% |
| Bulletin | Start to first text | 32.61 s | 16.62 s | 49.1% |
| Bulletin | Start to completed answer | 38.50 s | 22.36 s | 42.0% |
| Bulletin | Submit to first text | 3.36 s | 2.88 s | 14.3% |
| Bulletin | Submit to completed answer | 9.25 s | 8.62 s | 6.8% |
| Bulletin | First to last visible text | 5.71 s | 5.56 s | 2.7% |

### Where the difference came from

After the server process appeared, the stock launcher waited 14.7–24.0 seconds for readiness. The candidate waited 5.5–8.0 seconds. The earlier interval, from the first loading indication to process appearance, was only 1.1–2.2 seconds across all runs. Polling blurs these boundaries by a few tenths of a second. The main benefit was getting started. During the longer reply the first-to-last-text interval changed by just 2.7%.

The server used about 491 MiB less peak RSS on both tasks. At the end of the manifest answer anonymous RSS fell from 675 to 185 MiB. File-backed RSS differed by less than 1 MiB. This is consistent with avoiding additional in-memory copies. Launcher peaks ranged from 12.3 to 12.7 MiB. These process peaks exclude the browser and OS.

The launcher recorded about 1.33 GB of logical reads per boot, including verification. The model process recorded 21,966,632 bytes via read calls in each arm. Memory-mapped accesses do not appear in that count. The host recorded zero input blocks for the guest processes after staging. The measurements cannot establish an SSD traffic reduction.

### What ships

The 0.1.1 launcher sets `--no-repack` automatically only for Qwen3.5 2B on Linux x64 with one effective CPU and 7–8 GiB of usable total RAM. This covers the 8 GiB guest after kernel reservations. The `-plan` report exposes `noRepack` when selected. The launcher keeps its existing headroom checks and verifies the same pinned weights. All other profiles keep their previous settings. Setup now distinguishes unpacking the runtime from waiting for the model and shows elapsed engine startup time.

This is a small two-task, two-pair-per-task result on one virtualized Xeon host. Matching text and token counts do not establish identical internal token IDs or general answer quality. We need a separate test on physical hardware and multiple CPU threads before broadening the default.

## What changed

llama.cpp can rearrange quantized weights in memory for CPU kernels. This costs memory and startup time, and may speed up generation. Arm A reproduced the 0.1 Linux x64 launcher byte for byte. Arm B added only `--no-repack` to its llama-server command. Both used the same mmap behavior, warmup, SHA-256 checks, greedy decoding, model and runtime. The harness checked the child process flag at readiness and after the answer.

Every observation used a separate 8 GiB User-Mode Linux boot with a single virtual CPU, loopback only and zero swap on a KVM host. The app selected Qwen3.5 2B Q4_K_M, one inference thread, a 1,024-token context and 128-token microbatches. The browser was outside this comparison. Measurements start at local API Start after planning. The host staged and verified the two cached files before each boot. Guest memory started fresh and the underlying host cache was likely warm.

The manifest task asks for one parcel code from 24 records. The bulletin task asks the model to copy a two-sentence public announcement while excluding an internal note. The second task checks whether a faster start comes at the expense of sustained output. Each row in the raw data preserves the prompt, reference, answer, timing of each stream event, termination, process memory and I/O, plus a separate receipt with model, executable, runner and kernel hashes.

## Packaged app check

These checks are separate from the eight paired observations. The [0.1.1 Linux executable](../results/desktop-repack/preview-0.1.1/receipt.json) chose the new setting on its own in a ninth fresh guest. Its plan and the running model process both confirmed the flag. The [guest log](../results/desktop-repack/preview-0.1.1/result.json) shows distinct loading and engine stages, the exact bulletin, 1.36 GiB peak server RSS, zero swap and a clean exit. A [Chromium test](../results/desktop-repack/preview-0.1.1/browser.json) on the 16 GiB host exercised the unchanged 4B selection, startup timer, offline answer, clearing, cancellation, unloading and quitting. Windows x64 and both Mac launchers were cross-built and inspected only. [ZIP checksums](../results/desktop-repack/preview-0.1.1/SHA256SUMS)

## Reproduce

Use a checkout containing the trial scripts, the 0.1 source commit in Git history and the [preregistered guest harness](https://github.com/Abhishekpundir23/local-model-lab/blob/09fcf578ad514ab6a2df7a9fe7f4fad71460847c/desktop/guest_smoke.py). Use the [desktop instructions](README.md#build-and-check) to prepare a guest and prepopulate the cache. This series used Go 1.27.5 on Linux x64 with CGO disabled. The driver reads the original tracked launcher files from Git into a temporary directory and builds both executables there. It requires an unused output directory and runs the cases serially. No network requests are needed.

```sh
cd desktop
python3 -B repack_trial.py --cache /path/to/app-2b --build /path/to/guest-build --out /path/to/new-trials
python3 -B repack_score.py /path/to/new-trials
```

To replay the published results without a model or guest, run the following commands from the repository root. The scorer checks the hashes, recorded model flags, task text, streamed answers, token counts, timing boundaries and both orders of each pair. It exits on inconsistent records. The report records performance and quality failures separately.

```sh
python3 -B -m unittest desktop.test_repack_score
python3 -B desktop/repack_score.py results/desktop-repack > /path/to/replayed.json
cmp /path/to/replayed.json results/desktop-repack/summary.json
```

The commands below record the paths used on the lab host. Use the corresponding cache, guest and output paths on another system.

```sh
python3 -B desktop/repack_trial.py --cache /workspace/scratch/app-2b --build /workspace/scratch/uml/kit-check --out /workspace/scratch/repack19/trials
python3 -B desktop/package.py /workspace/downloads/0.1.1
unzip /workspace/downloads/0.1.1/Local-Model-Lab-linux-x64.zip -d /workspace/scratch/repack19/shipped
python3 -B desktop/guest_smoke.py --app /workspace/scratch/repack19/shipped/local-model-lab --case bulletin --cache /workspace/scratch/app-2b --build /workspace/scratch/uml/kit-check --out /workspace/scratch/repack19/shipped-test
python3 -B desktop/browser_smoke.py --app /workspace/scratch/repack19/shipped/local-model-lab --cache /workspace/scratch/app-weights --out /workspace/scratch/repack19/browser --chromium /usr/bin/chromium
```
