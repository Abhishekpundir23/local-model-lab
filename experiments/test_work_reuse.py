"""No models, network or guest needed for the queued-request checks."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import work_reuse as trial


def event(text, tokens, **fields):
    obj = dict(content=text, tokens=tokens, stop="timings" in fields, **fields)
    return b"data: " + json.dumps(obj).encode() + b"\n"


class WorkReuseTests(unittest.TestCase):
    def test_exact_prefix_only_and_stable_ties(self):
        inputs = {"k": [0, 7], "b": [1, 5, 7], "z": [0, 7, 3], "a": [0, 7, 4]}
        self.assertEqual(trial.schedule(inputs, "fifo"), ["k", "b", "z", "a"])
        self.assertEqual(trial.schedule(inputs, "grouped"), ["k", "z", "a", "b"])
        self.assertEqual(trial.prefix([4, 1, 3, 5], [4, 2, 3, 5]), 1)

    def test_first_visible_does_not_count_spaces_and_ids_include_end_token(self):
        stream = [event(" ", [8]), event("N", [9]), event("o", [10]), event("", [20]),
                  event("", [], timings={"prompt_n": 5, "cache_n": 3}, tokens_predicted=4)]
        with patch.object(trial.time, "perf_counter", side_effect=range(11, 17)):
            row = trial.completion(stream, 10)
        self.assertEqual(row["token_ids"], [8, 9, 10, 20])
        self.assertTrue(row["ids_complete"])
        self.assertEqual(row["answer"], " No")
        self.assertEqual((row["first_visible_s"], row["last_visible_s"], row["done_s"]), (2, 3, 6))

    def test_rejects_truncation_and_flags_missing_ids(self):
        with self.assertRaises(ValueError):
            trial.completion([event("abc", [1]), b"data: [DONE]"], 0)
        row = trial.completion([event("abc", [1]), event("", [], timings={}, tokens_predicted=2)], 0)
        self.assertFalse(row["ids_complete"])

    def test_same_inputs_different_execution_order_and_correct_association(self):
        prompts = {"x": [4, 0], "y": [6, 0], "z": [4, 1], "w": [6, 1]}
        requests = {key: dict(prompt=key, expected=str(sum(ids))) for key, ids in prompts.items()}
        executed = []

        def fake_post(port, path, body, consume):
            if path == "/tokenize":
                self.assertTrue(body["parse_special"] and body["add_special"])
                return consume(io.BytesIO(json.dumps({"tokens": prompts[body["content"]]}).encode()))
            self.assertEqual(path, "/completion")
            self.assertTrue(body["cache_prompt"] and body["return_tokens"])
            self.assertEqual(body["n_predict"], 24)
            executed.append(body["prompt"])
            code = sum(body["prompt"])
            return consume([event(str(code) + "\n", [code]), event("", [], timings={}, tokens_predicted=1)])

        for arm, order in (("fifo", "xyzw"), ("grouped", "xzyw")):
            executed.clear()
            report = {"arm": arm}
            sample = {"VmHWM_kib": 42, "user_s": 0, "system_s": 0}
            with patch.object(trial, "post", fake_post), patch.object(trial, "counters", return_value=sample):
                trial.batch(report, requests, 123, 0)
            self.assertEqual(executed, [prompts[key] for key in order])
            self.assertEqual([r["id"] for r in report["results"]], list(prompts))
            self.assertTrue(all(r["exact"] for r in report["results"]))
            self.assertEqual([r["input_ids"] for r in report["results"]], list(prompts.values()))
