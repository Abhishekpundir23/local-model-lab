# Desktop preview 0.1.3 checks

The [launch tests](launch.txt) compare synthetic resource changes with the old checks at `9e31f8c`. The updated planner passed 13 of 13 cases versus 6 of 13 with the original guards. The [recipe](../../desktop/README.md#resources-can-change-while-setup-runs) describes the baseline adapter. These tests cover changed conditions. The following Linux launch checks used stable resources.

* In the [8 GiB offline guest](guest/result.json), the packaged launcher selected Qwen3.5 2B on one CPU, a 1,024-token context, 128-token microbatches and no CPU weight repacking. With the archive and weights already present, first text appeared 19.66 seconds after Start and 2.67 seconds after submission. The exact bulletin answer completed 25.42 seconds after Start. The largest child peak was 1,426,200 KiB. The guest had only loopback and no swap. Quit left no running model or launcher. [Host receipt](guest/receipt.json)
* In [Chromium on the cloud Linux host](browser.json), the offline Qwen3.5 4B app answered the room question correctly. Clear, cancel and stop worked. The page made zero external requests.
* The [four ZIPs](SHA256SUMS) passed checksum, archive integrity, executable permission and architecture checks. Both Mac packages reported version 0.1.3. Windows and macOS were cross-built only. The unsigned builds exclude model files.

## Commands

From the lab root, set `LAB_RUNTIME_TEST_CACHE` to a local cache with the four pinned runtime archives. Provide separate preseeded 2B and 4B caches and a [prepared guest](../../experiments/guest8/README.md). Use an empty output directory outside the repo. The browser check needs Playwright and Chromium. The build used Go 1.27.5 on Linux x64.

```sh
cd desktop
export GOMAXPROCS=2 GOPROXY=off GOTOOLCHAIN=local
go test -count=1 ./...
go vet ./...
CGO_ENABLED=1 go test -race -count=1 ./...
python3 -B package.py "$OUT/packages"
(cd "$OUT/packages" && sha256sum -c SHA256SUMS)
unzip -q "$OUT/packages/Local-Model-Lab-linux-x64.zip" -d "$OUT/linux"
python3 -B browser_smoke.py --app "$OUT/linux/local-model-lab" --cache "$CACHE_4B" \
  --out "$OUT/browser" --chromium /usr/bin/chromium
TMPDIR=/dev/shm python3 -B guest_smoke.py --app "$OUT/linux/local-model-lab" --case bulletin \
  --cache "$CACHE_2B" --build "$GUEST_BUILD" --out "$OUT/guest"
```
