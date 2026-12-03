#!/usr/bin/env python3
"""Evaluate a fixed, article-disjoint 24-question sample from Stanford SQuAD 2.0."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import socket
import statistics
import string
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench

HOME = "https://rajpurkar.github.io/SQuAD-explorer/"
DATA_URL = HOME + "dataset/dev-v2.0.json"
SHA256 = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
SAMPLE_SEED = "local-model-lab/squad-v2/24/v1"
PROMPT = ("Answer the question using only the passage. If the passage does not answer the question, "
          "reply exactly UNKNOWN. Otherwise copy the shortest answer span from the passage. "
          "Give only the answer, without explanation.\n\nPassage:\n{context}\n\nQuestion: {question}")
PUNCT = str.maketrans("", "", string.punctuation)


def load_sample(path):
    if path:
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            payload = r.read(4370529)
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Expected the pinned Stanford SQuAD 2.0 dev JSON; SHA-256 mismatch.")
    items = []
    for article in json.loads(payload)["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                rank = hashlib.sha256((SAMPLE_SEED + ":" + qa["id"]).encode("utf-8")).hexdigest()
                items.append((rank, qa["id"], article["title"], paragraph["context"], qa))
    # Walk the same model-independent ranking for both strata, reserving one item per article.
    selected, titles, counts = [], set(), Counter()
    for _, _, title, context, qa in sorted(items, key=lambda q: (q[0], q[1])):
        impossible = qa["is_impossible"]
        if counts[impossible] == 12 or title in titles:
            continue
        selected.append((title, context, qa))
        counts[impossible] += 1
        titles.add(title)
        if len(selected) == 24:
            return selected
    raise ValueError("Could not fill both answerability strata from distinct articles.")


def normalize(text):
    stripped = text.lower().translate(PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", stripped).split())


def em_f1(response, references):
    # Official SQuAD v2 normalization and multiset token F1; maximize each
    # metric independently over all annotated spans. Map the prompted sentinel to "".
    prediction = normalize("" if response.strip() == "UNKNOWN" else response)
    pred_tokens = prediction.split()
    references = [normalize(ref) for ref in references if normalize(ref)] or [""]
    best_f1 = 0.0
    for ref in references:
        gold_tokens = ref.split()
        if not gold_tokens or not pred_tokens:
            f1 = float(gold_tokens == pred_tokens)
        else:
            overlap = sum((Counter(gold_tokens) & Counter(pred_tokens)).values())
            f1 = 2 * overlap / (len(gold_tokens) + len(pred_tokens))
        best_f1 = max(best_f1, f1)
    return int(prediction in references), best_f1


def summarize(rows):
    answerable = [r for r in rows if not r["unanswerable"]]
    unanswerable = [r for r in rows if r["unanswerable"]]
    def metrics(group):
        return {k + "_percent": 100 * statistics.mean(r[k] for r in group) for k in ("em", "f1")}
    visible = [r["first_visible_text_s"] for r in rows if r["first_visible_text_s"] is not None]
    return {"items": len(rows), "overall": metrics(rows),
            "answerable": {**metrics(answerable), "items": len(answerable),
                           "correctly_attempted": sum(r["abstention_decision_correct"] for r in answerable),
                           "abstention_decision_accuracy_percent": 100 * statistics.mean(r["abstention_decision_correct"] for r in answerable)},
            "unanswerable": {**metrics(unanswerable), "items": len(unanswerable),
                             "correctly_abstained": sum(r["abstention_decision_correct"] for r in unanswerable),
                             "abstention_decision_accuracy_percent": 100 * statistics.mean(r["abstention_decision_correct"] for r in unanswerable)},
            "median_first_visible_s": statistics.median(visible) if visible else None,
            "visible_timing_items": len(visible), "median_request_wall_s": statistics.median(r["wall_s"] for r in rows),
            "scored_request_wall_s": sum(r["wall_s"] for r in rows),
            "truncated_responses": sum(r["truncated"] for r in rows)}


def evaluate(args, sample, report):
    server = shutil.which(args.server)
    if not server:
        raise ValueError(f"Could not find llama-server: {args.server}")
    model = args.model.resolve(strict=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    alias = "local-squad-" + uuid.uuid4().hex[:12]
    base = f"http://127.0.0.1:{port}"
    cmd = [server, "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
           "--alias", alias, "--device", "none", "-ngl", "0", "--parallel", "1", "--jinja",
           "--ctx-size", str(args.context), "--threads", str(args.threads), "--threads-batch", str(args.threads)]
    report.update(command=cmd, model_bytes=model.stat().st_size, host=bench.host_info())
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL) as proc:
        try:
            started = time.monotonic()
            bench.await_ready(base, proc, args.timeout)
            report["startup_s"] = time.monotonic() - started
            with bench.HTTP.open(base + "/v1/models", timeout=5) as r:
                if alias not in [m["id"] for m in json.load(r)["data"]]:
                    raise RuntimeError("Unexpected model ID on the local server")
            with bench.HTTP.open(base + "/props", timeout=5) as r:
                report["server_build"] = json.load(r).get("build_info")
            warmup = bench.stream_chat(base, alias, "Reply with the single word Ready.", 16, args.timeout)
            if warmup["error"]:
                raise RuntimeError("Warmup failed: " + warmup["error"])
            for title, context, qa in sample:
                prompt = PROMPT.format(context=context, question=qa["question"])
                res = bench.stream_chat(base, alias, prompt, args.max_tokens, args.timeout)
                refs = [a["text"] for a in qa["answers"]]
                raw = res["answer"].strip()
                abstained = raw == "UNKNOWN"
                exact, f1 = em_f1(raw, refs)
                row = {"id": qa["id"], "title": title, "question": qa["question"],
                       "reference_answers": refs, "unanswerable": qa["is_impossible"],
                       "abstained": abstained, "abstention_decision_correct":
                           abstained if qa["is_impossible"] else bool(normalize(raw)) and not abstained,
                       "em": exact, "f1": f1,
                       **{k: res[k] for k in ("answer", "finish_reason", "truncated", "first_visible_text_s",
                                              "wall_s", "usage", "error")}}
                report["rows"].append(row)
                if res["error"]:
                    raise RuntimeError(f"Request {qa['id']} failed: {res['error']}")
                print(f"{len(report['rows']):2d}/24  {qa['id']}  EM {exact}  F1 {f1:.2f}", flush=True)
        except (RuntimeError, TimeoutError) as exc:
            # The server log can include rendered prompts; avoid serializing it in results.
            raise RuntimeError(f"Local evaluation failed: {exc}") from exc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
    report["summary"] = summarize(report["rows"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, help="exact dev-v2.0.json; otherwise download the pinned public file")
    p.add_argument("--list-only", action="store_true", help="print selected question IDs and answerability without inference")
    p.add_argument("--model", type=Path, help="local GGUF weights")
    p.add_argument("--server", default="llama-server", help="llama-server executable")
    p.add_argument("--out", type=Path, help="new JSON result path")
    p.add_argument("--threads", type=bench.positive, default=4)
    p.add_argument("--context", type=bench.positive, default=2048)
    p.add_argument("--max-tokens", type=bench.positive, default=64)
    p.add_argument("--timeout", type=bench.positive, default=180)
    args = p.parse_args()
    if not args.list_only and not (args.model and args.out):
        p.error("--model and --out are required for inference")
    sample = load_sample(args.dataset)
    if args.list_only:
        for title, _, qa in sample:
            print(qa["id"], "unanswerable" if qa["is_impossible"] else "answerable", title, sep="\t")
        return
    report = {"schema_version": 1, "status": "running", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": {"name": "Stanford Question Answering Dataset 2.0 development set",
                          "authors": "Pranav Rajpurkar, Robin Jia, and Percy Liang (2018)",
                          "homepage": HOME, "source": DATA_URL, "sha256": SHA256,
                          "license": "CC BY-SA 4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                          "changes": "Selected 24 questions and their reference spans; attached predictions and scores.",
                          "limitation": "Small public dev slice; pretraining overlap possible. No leaderboard inference."},
              "method": {"selection_seed": SAMPLE_SEED, "selection": "Ascending SHA-256(seed + ':' + question ID); skip used articles and full strata; 12 per stratum.",
                         "prompt": PROMPT, "settings": {"temperature": 0, "seed": 42, "enable_thinking": False,
                                                       "cache_prompt": False, "max_tokens": args.max_tokens},
                         "scoring": "SQuAD EM and token F1 after mapping stripped exact UNKNOWN to empty. Each metric takes the best over normalized reference spans. Strict abstention is a separate decision metric: only exact UNKNOWN after whitespace trimming counts as abstaining. Empty/article-only answers are not correct attempts. Length-limited answers are scored as returned.",
                         "timing": "One warmup before 24 serial fresh requests. First visible text and wall time exclude startup and warmup."},
              "rows": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        try:
            evaluate(args, sample, report)
            report["status"] = "complete"
        except (Exception, KeyboardInterrupt) as exc:
            report.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as e:
        raise SystemExit(str(e))
