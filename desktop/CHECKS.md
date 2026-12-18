# Linux 0.1 preview acceptance check

Recorded before running the packaged executable. This is a product check alongside the engine experiments. It covers offline inference after a first download. The separate host browser check covers setup, streaming and cancellation. Neither represents a physical 8 GB laptop.

## Frozen protocol

Use the Linux x64 ZIP from `package.py`. Extract the executable and run `guest_smoke.py` three times in order, each in a fresh 8 GiB, one-vCPU Linux UML guest, swap disabled, loopback only. Stage the Qwen3.5 2B Q4_K_M weights and b12939 runtime archive from the manifest, without extracted binaries. Expect the host file cache to be warm because setup copies and hashes each file. No browser runs inside the guest. Do not count host staging, boot or first download toward launch time.

| Case | Check | Expected after trimming whitespace |
|---|---|---|
| room | Simple extraction, also used to develop the harness | 528 |
| reschedule | Select the updated weekday while ignoring an unrelated event | Friday |
| manifest | Retrieve the collection code for parcel 113 from 24 entries | DU58 |

The last two prompts are new. The exact inputs are in [guest_smoke.py](guest_smoke.py). Keep failures and score every case once. Pass only if all three select 2B, one thread, a 1,024-token context and 128-token microbatch, request zero download bytes, answer exactly, terminate the stream, use zero swap and leave no server after quit. Report first non-whitespace response content and stream completion from both Start and submit, startup to observed readiness, and each process's high-water RSS. Latency is descriptive. These three tasks cannot establish general model quality or a speed ranking.

The Linux kernel exposes logical byte counts. A zero physical read counter through hostfs cannot establish that storage is free. Compare future efficiency changes against the same prompts and executable settings, retaining raw answers, memory and timing under both conditions.

## Results on 18 December 2026

**All three cases passed.** The [frozen app and protocol](https://github.com/Abhishekpundir23/local-model-lab/commit/1416dcd78ec79440d902e35f0b07abc7276c6ca0) used Go 1.27.5 and the [Linux ZIP identified here](../results/desktop-0.1/SHA256SUMS). Each guest chose Qwen3.5 2B Q4_K_M, one thread, 1,024 tokens and a 128-token microbatch. All responses matched after trimming. No guest used swap or left the engine running after Quit.

| Case and raw response | Prompt tokens | Start to ready | Submit to first text | Submit to done | Start to first text | Start to done | Server peak RSS | Launcher peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Room](../results/desktop-0.1/room/result.json) · 528 | 32 | 26.12 s | 1.84 s | 2.40 s | 27.99 s | 28.55 s | 1.83 GiB | 12.50 MiB |
| [Reschedule](../results/desktop-0.1/reschedule/result.json) · Friday | 54 | 26.68 s | 2.32 s | 2.52 s | 29.02 s | 29.22 s | 1.84 GiB | 12.55 MiB |
| [Manifest](../results/desktop-0.1/manifest/result.json) · DU58 | 480 | 26.36 s | 12.06 s | 12.60 s | 38.42 s | 38.97 s | 1.86 GiB | 12.63 MiB |

Readiness was polled at 100 ms intervals. The client submitted as soon as it had captured resource readings. Completion is the end of the response stream. RSS figures are separate process high-water marks through the answer, excluding the browser, kernel and filesystem cache. The Linux host was a virtualized Intel Xeon Platinum 8573C. The three [room](../results/desktop-0.1/room/receipt.json), [reschedule](../results/desktop-0.1/reschedule/receipt.json) and [manifest](../results/desktop-0.1/manifest/receipt.json) receipts identify the launcher, weights, runtime and guest build by digest.

The launcher read about 1.33 GB of logical data per boot, including both SHA-256 checks. The host recorded zero input blocks for the guest processes after staging. This setup says little about a cold SSD. In all three runs the app entered the loading phase within five seconds of launch. The remaining 21–22 seconds included archive extraction and engine startup. Future changes should time those separately and check the entire path through first visible text so that delaying work until the first prompt cannot count as a win.

## Browser and packaging checks

The [browser test](../results/desktop-0.1/browser.json) ran on the Linux host under a 16 GiB cgroup limit with a four-CPU quota. The app chose Qwen3.5 4B, three inference threads, 2,048 tokens and a 256-token microbatch. Chromium showed the correct room number. The test blocked nonlocal page requests, cleared the conversation, interrupted a second response, stopped the model and quit. Browser automation polling adds delay. The host and guest timings are unsuitable for a model speed comparison.

In a separate recovery check we copied the 4B model and Linux archive to an empty cache with a `.part` suffix on each, shortened each copy by 4 MiB and started the packaged launcher online. It reported 8 MiB remaining, verified the completed files and returned 528. This checked the estimate and recovery. We did not measure network traffic on the wire.

All four ZIPs reproduced byte for byte in a second build on the same toolchain. The runtime archives for all targets were hash checked and extracted on Linux. Only Linux was executed. [Reproduction instructions](README.md#build-and-check)
