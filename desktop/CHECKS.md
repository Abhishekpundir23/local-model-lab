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
