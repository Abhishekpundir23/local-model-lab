# Mac package checks for 0.1.3

**No native macOS execution was available.** The host was Linux x86-64. Both original ZIPs and the GitHub llama.cpp b12939 Mac archives matched their SHA-256 pins. The [Mach-O metadata](macho.json) covers the launcher, server and transitive local library dependencies. The [kit checks and Linux controls](checks.json) record the separate checker binaries and their validation status.

| Target | Launcher minimum | Server minimum | Linked local libraries | Native Mac result |
|---|---|---|---:|---|
| Apple silicon | 13.0 | 13.3 | 10 | Pending |
| Intel | 13.0 | 13.3 | 9 | Pending |

All listed library slices matched the target CPU and declared macOS 13.3 as their deployment target. Both app bundles identified version 0.1.3, build 4. Archive integrity, execution permissions and every original archived file were checked against the corresponding kit entries. There is no Apple Developer ID or notarization claim. The platform version is a lower bound from binary metadata. Dynamic loading, Mac permissions, Finder and physical hardware performance remain untested.

## Reproduce

Build the [kit](../../../desktop/cmd/mac-check/README.md) using the verified ZIPs. On macOS, extract it, run the command and retain the local report for review. For a metadata cross-check on a Mac with developer tools, run `otool -l` on the launcher, the extracted `llama-server` and its libraries and inspect the `minos` or `LC_VERSION_MIN_MACOSX` entries. Use `otool -L` for direct dependencies and `file` for CPU architecture. Use the pinned archives from [the app manifest](../../../desktop/manifest.json).

On Linux, the checker itself ran twice against the original packaged Linux launcher and the two preseeded caches. Both selected the intended Qwen model, streamed the exact answer 528 and exited with no remaining engine child. An empty-cache run with closed standard input declined setup without creating any cache files. The Linux controls do not test the first download or the Mac binaries. The desktop and checker test binaries also cross-compiled for both Mac targets. The existing macOS page-size parser test ran on Linux with the unmodified Darwin source and test copied under neutral filenames in an isolated Go module.

From `desktop/` on Linux with Go 1.27.5, use the following with a directory containing the extracted Linux 0.1.3 launcher. Set `CONTROL` and the two cache paths to absolute paths. The checker refuses a launcher with a different hash.

```sh
go test -count=1 ./...
go vet ./...
CGO_ENABLED=1 go test -race -count=1 ./cmd/mac-check
CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags="-s -w" -o "$CONTROL/check" ./cmd/mac-check
cd "$CONTROL"
./check -cache-dir "$CACHE_2B"
./check -cache-dir "$CACHE_4B"
```
