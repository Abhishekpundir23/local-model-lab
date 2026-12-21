# Local Model Lab 0.1.3 Mac check

This kit contains both Apple silicon and Intel launchers. It requires macOS 13.3 or later. The app and checker are developer previews without Apple notarization. macOS may prevent them from opening. Keep your normal security settings in place.

1. Extract the whole ZIP into a writable folder and quit any running copy of Local Model Lab.
2. Double-click **Run Mac Check.command**. The command selects the matching CPU architecture. No Python or Go installation is needed.
3. If the local cache lacks files, the checker shows a download estimate. Type **yes** to let the app fetch the selected Qwen model and llama.cpp runtime, or press Return to stop. First setup uses GitHub and Hugging Face, roughly 1.3 GB or 2.8 GB, and keeps files in `~/.cache/local-model-lab`. Slow connections may need a retry. Cached runs use offline mode.
4. Look for **"Passed": true** in Terminal. A new **lab-check-*.json** file in this folder contains the outcome. It stays local. It includes OS version, architecture, CPU count, RAM, model settings, startup and response times, the test answer and shutdown checks. It omits personal chats, paths, device identifiers and local session links. Review it before sharing.

The checker verifies the packaged launcher hash, then starts it directly without opening a browser. If setup was requested, the checker waits for readiness, shuts the app down and starts it again offline. It sends a fixed question about a delivery in room 528 over loopback. A pass requires the exact answer 528, a completed stream and confirmed exit of both the launcher and its llama-server child. ReadyMS is measured from launch. FirstTextMS and CompleteMS start when the question is submitted. A successful result covers the app backend. Finder integration, browser rendering, Gatekeeper behavior, long chats and sustained performance need their own checks.

## Rebuild from source

With the original Mac ZIPs matching the checksums in results/desktop-0.1.3, Python 3.9+ and Go 1.22+, run the following from the repository root. Pass an unused output filename.

```sh
python3 -B desktop/cmd/mac-check/pack.py /path/to/original-zips /path/to/mac-check.zip
```

Code and license at https://github.com/Abhishekpundir23/local-model-lab
