# Local Model Lab desktop preview

The app opens a private chat in your default browser. A small Go launcher checks your computer and a pinned llama.cpp server runs the model on the CPU. Both listen on the loopback interface. The interface, icons and code are embedded in the executable. The computer needs a browser, disk space and internet for the initial model and runtime download. There is no account, API key or subscription.

## First use

1. Extract the ZIP for your system. On macOS open **Local Model Lab.app**. On Windows open **Local Model Lab.exe**. On compatible Linux x64 systems run `./local-model-lab` in a terminal.
2. Review your computer's available resources, the recommended model and the transfer size. Select **Download & start chat**. Cancel leaves a partial file so you can resume. The app verifies both files before loading the model.
3. Try a short request with an answer you can check. For example, paste a notice and ask for the date. Press Enter to send or Shift+Enter for another line. Select the square to interrupt an answer.
4. **New chat** clears the visible conversation. **Stop model** releases the model and returns to setup. **Quit** shuts down both processes. Reopen and choose **Start chat** for the same cached model offline.

Preview builds are unsigned and may be blocked by your OS. Use only builds you trust. The Linux app has run on x86-64 Debian 13. The Linux runtime needs compatible system libraries. Windows x64, macOS Intel and macOS Apple silicon have cross-build and runtime archive checks only. Native launches, permissions and sustained performance on those machines still need testing. On both Mac architectures the pinned runtime declares **macOS 13.3 or newer**. The [Mac check kit](cmd/mac-check/README.md) can exercise offline startup, a fixed question and shutdown locally. See [the checks completed on Linux](../results/desktop-0.1.3/mac-check/README.md). No app store or automatic binary updates are configured.

## How the recommendation works

Setup shows when it unpacks the runtime and how many seconds the engine has spent starting. The [paired 8 GiB test](REPACK.md) found that most of the previous wait came after the engine process appeared.

The thresholds below are conservative starting points informed by [the lab measurements](../RESEARCH.md). They estimate headroom. They do not limit the process's memory use or guarantee that an answer will be correct.

| Input | Decision |
|---|---|
| Less than 7 GiB usable total, less than 3.5 GiB available, missing resource readings or unsupported platform | Pause setup and explain what to check. The target is an 8–16 GB computer. |
| At least 11 GiB total, 6 GiB available and two logical CPUs | Prefer Qwen3.5 4B Q4_K_M. The weight file is 2.74 GB. |
| Other eligible systems or insufficient space for 4B | Prefer Qwen3.5 2B Q4_K_M. The weight file is 1.28 GB. |
| A compatible model is already present | Prefer it to a new transfer. Choose 4B when both are cached and eligible. Check file sizes during planning, then SHA-256 at start. |
| Disk | Allow for remaining bytes of weights and the 13–26 MB runtime archive, 384 MiB temporary extraction and 512 MiB spare. A server ignoring Range may restart a download. |
| CPU | Use up to four inference threads. Leave at least one logical thread out of the inference pool on systems with four or more. |
| Linux x64, one effective CPU, 7–8 GiB usable total RAM and Qwen3.5 2B | Skip CPU weight repacking. The JSON plan includes `noRepack` when this setting is active. |
| One available CPU or less than 5 GiB available RAM | Use a 1,024-token context and 128-token microbatches. Otherwise use 2,048 and 256. One chat slot, up to 384 new tokens per answer. |

Linux checks affinity and visible cgroup limits. macOS estimates available RAM from free and inactive pages. Windows checks available physical memory. The launcher checks again before setup and before loading. A change of model or an increase in estimated download size requires another click. Long conversations can run out of context. Start a new chat or shorten the input. The [Python launcher](../README.md) retains manual model selection. Experimental Kimi streaming uses a separate engine.

### Resources can change while setup runs

Preview 0.1.3 checks CPU availability, RAM and free storage again after verifying the model and runtime. It sets the thread count, context length, microbatch size and weight repacking from the new readings. It keeps the approved model and offline setting. If the model no longer fits, the app pauses setup so you can review the recommendation.

In [13 simulated launch cases](../results/desktop-0.1.3/launch.txt), the old checks passed six and the new checks passed all 13. For example, an 8 GiB Linux x64 setup went from four available CPUs and 6 GiB free RAM to one CPU and 4 GiB. The old launch used three threads and a 2,048-token context. The updated launch uses one thread, 1,024 tokens, a 128-token microbatch and no repacking. The test checks actual server arguments against simulated inputs. It does not measure a speedup or a real laptop losing resources mid-download.

The packaged Linux app also [passed offline chat and shutdown checks](../results/desktop-0.1.3/README.md) with both Qwen sizes. To repeat the resource tests from `desktop/`, run `go test -count=1 -v -run '^TestLaunchPlan' .`. For the comparison use a disposable tree at `9e31f8c`, copy the new `planner_test.go` into it, and append the short adapter at the top of the log to `planner.go`. That adapter exposes the old launch checks to the tests. It leaves the original plan unchanged, as the old launcher did.

## Recovering an interrupted download

In preview 0.1.2, if the server closes a response early and the app has saved new bytes, setup automatically tries to resume that file up to twice. The waits are 250 ms and 500 ms. Cancel still works during either wait. The app asks for the missing range and verifies the completed file against the pinned SHA-256 before loading it.

If the connection keeps dropping, progress stalls, or the server ignores the requested range, the automatic retries stop. A saved partial file is available on the next manual attempt. A server that ignores Range on a manual attempt can restart the download. A failed checksum discards the corrupt download. Offline mode makes no network requests.

The [original failure](../results/desktop-0.1.2/retry-baseline.txt) and [recovery tests](../results/desktop-0.1.2/retry-tests.txt) use a local HTTP server. A six-byte transfer cut short after three bytes now completes in two requests with one call to the downloader and reopens offline without a third request. A separate 32 MiB plus ten-byte transfer resumed at byte four and crossed a normal chunk boundary. These tests cover premature end of response bodies. Other network errors can still need manual recovery.

To repeat the download tests from `desktop/`, run `go test -count=1 -v -run '^TestAssetAutomaticResume' .`. For the baseline, replace `desktop/assets_test.go` with the new test file in a disposable checkout at `442495f3b6bc39ddfca472f64f6838302158d0f1` and run `go test -count=1 -run '^TestAssetAutomaticResume$' .`. The [packaged Linux browser check](../results/desktop-0.1.2/browser.json) used cached 4B files, exercised an offline answer, cleared and canceled a chat, stopped the model and quit. The [other archives](../results/desktop-0.1.2/SHA256SUMS) were cross-built and inspected.

## Privacy and storage

Setup fetches the [pinned files](manifest.json) from GitHub and Hugging Face and their download hosts. They can observe the request for a particular file. Chat sends text only to the local engine. The launcher does not save a conversation file or send analytics. The browser holds the conversation in memory. Browser extensions, session recovery and OS memory management remain under the computer owner's control. Keep the local session link private.

The default cache is `~/.cache/local-model-lab`, shared with `start.py`. Move a corrupt file aside before retrying. To reclaim space after quitting, remove unneeded weights and runtime archives from this directory. Fully extracted runtime files are private to a session and removed on normal exit. If you close the tab without quitting, the normal launcher exits after about ten minutes without browser contact. A suspended tab may lose its session. The following options are available on the executable.

| Flag | Behavior |
|---|---|
| `-plan` | Print the recommendation as JSON without writing to the cache, downloading or starting the server. |
| `-cache-dir PATH` | Place downloads on another drive. Use a private, writable directory that permits execution. |
| `-offline` | Require cached weights and the matching runtime archive. Never fetch missing files. |
| `-no-browser` | Print the local address. Use Quit or interrupt the terminal to stop. Automatic tab timeout is disabled. |

## Build and check

Use a current Go toolchain (module language level 1.22). No third-party Go modules or JavaScript dependencies are needed. Run these commands from `desktop/`. The ZIP builder also needs Python 3.9+.

```sh
go test ./...
go vet ./...
go build -trimpath -o local-model-lab .
./local-model-lab -plan
python3 -B package.py dist
(cd dist && sha256sum -c SHA256SUMS)
```

The builder writes four ZIPs and checksums. Rebuilding with a different toolchain can change the binaries. Keep outputs outside version control. The app sources use the [lab's MIT license](../LICENSE). The models, runtime and Go distribution have separate terms. The ZIPs contain no weights or llama.cpp binaries.

On Linux, set `LAB_RUNTIME_TEST_CACHE` to a directory containing the runtime archives for optional verification and extraction tests. With a C compiler installed, run `CGO_ENABLED=1 go test -race ./...`. For the optional browser test install Python Playwright and Chromium in a separate development environment. The following command assumes an existing eligible cache and a new output directory. It checks fresh planning without starting a download, then actually chats offline, interrupts an answer, unloads the model and quits.

```sh
python3 -B browser_smoke.py --app ./local-model-lab --cache "$HOME/.cache/local-model-lab" \
  --out /path/to/new-browser-output --chromium /usr/bin/chromium
```

For the [8 GiB acceptance check](CHECKS.md) use a Debian 13 x64 host with Python 3.13 and the [guest8 prerequisites](../experiments/guest8/README.md). Prepare the guest with the unpacked b12939 Linux x64 runtime. The cache must contain the exact 2B model and Linux runtime archive specified in `manifest.json`. The harness verifies hashes, boots a fresh guest for each invocation and removes the staged copies. Keep the output directories outside the repository.

```sh
unzip dist/Local-Model-Lab-linux-x64.zip -d dist/linux
python3 -B ../experiments/guest8/guest8.py prepare --build /path/to/guest-build --llama-dir /path/to/llama
for task in room reschedule manifest; do
  python3 -B guest_smoke.py --app dist/linux/local-model-lab --case "$task" \
    --build /path/to/guest-build --cache "$HOME/.cache/local-model-lab" \
    --out "/path/to/new-results/$task"
done
```
