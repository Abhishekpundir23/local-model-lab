"""Small deterministic policy and stream checks independent of the model."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import queue_policy as policy
    import queue_slots as trial


class QueuePolicyTests(unittest.TestCase):
    def test_interrupt_preserves_best_remaining_prefix_only_when_pending(self):
        for length in (127, 128, 400):
            # A, B, A, C. At C, the oldest slot holds B. If B is already
            # pending and its prefix is long enough, keep it instead.
            order = [0, 1, 0, 2, 1]
            inputs = {i: [n] * length + [10+i] for i, n in enumerate(order)}
            original = {k: v.copy() for k, v in inputs.items()}
            for arm in ("fifo", "lru", "ahead"):
                self.assertEqual([i for i, slot in policy.assign(inputs, arm)], list(inputs))
            self.assertEqual([s for i, s in policy.assign(inputs, "lru")], [0, 1, 0, 1, 0])
            expected = [0, 1, 0, 0, 1] if length >= 128 else [0, 1, 0, 1, 0]
            self.assertEqual([s for i, s in policy.assign(inputs, "ahead")], expected)
            self.assertEqual(inputs, original)
            del inputs[4]
            self.assertEqual(policy.assign(inputs, "ahead"), policy.assign(inputs, "lru"))

    def test_longest_prefix_wins_even_when_shorter_match_is_sooner(self):
        a = [0] * 129
        b = [1] * 220
        inputs = dict(b=b, a=a, c=[2], d=a + [1], e=b + [1])
        self.assertEqual(policy.assign(inputs, "lru")[2], ("c", 0))
        self.assertEqual(policy.assign(inputs, "ahead")[2], ("c", 1))
        # Equal projected length falls back to recency.
        inputs["b"] = b[:129]
        self.assertEqual(policy.assign(inputs, "ahead")[2], ("c", 0))

    def test_unknown_arm_fails_even_with_empty_inputs(self):
        with self.assertRaises(ValueError):
            policy.assign({}, "other")
        self.assertEqual(policy.assign({}, "grouped"), [])

    def test_only_terminal_event_can_attest_slot(self):
        content = dict(content="hello", tokens=[9], stop=False, id_slot=-1)
        terminal = dict(content="", tokens=[11], stop=True, id_slot=1, tokens_predicted=2, timings={})

        def read(events):
            stream = io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events))
            return trial.measured_completion(stream, trial.time.perf_counter())

        row = read([content, terminal])
        self.assertEqual((row["observed_slot"], row["answer"], row["token_ids"]), (1, "hello", [9, 11]))
        with self.assertRaises(ValueError):
            read([content])
        del terminal["id_slot"]
        with self.assertRaises(KeyError):
            read([content, terminal])
