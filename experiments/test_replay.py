"""Run with python -m unittest discover -s experiments -p test_replay.py."""
from collections import Counter
import json
from pathlib import Path
import struct
import tempfile
import unittest

import replay


def fixture(path):
    def name(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    metadata = (name("general.architecture") + struct.pack("<I", 8) + name("test")
                + name("test.expert_count") + struct.pack("<II", 4, 3)
                + name("test.expert_used_count") + struct.pack("<II", 4, 1))
    tensors = [
        ("token_embd.weight", [1], 0, 4),  # Resident F32.
        ("blk.1.ffn_gate_up_exps.weight", [32, 2, 3], 2, 108),  # Fused Q4_0.
        ("blk.1.ffn_down_exps.weight", [32, 1, 3], 8, 102),  # Q8_0.
        ("blk.2.ffn_gate_exps.weight", [256, 1, 3], 12, 432),  # Q4_K.
        ("blk.2.ffn_up_exps.weight", [32, 1, 3], 2, 54),
        ("blk.2.ffn_down_exps.weight", [32, 1, 3], 6, 66),
    ]
    table = bytearray()
    payload = bytearray()
    for i, (key, dims, quant, size) in enumerate(tensors):
        payload.extend(b"\x00" * (-len(payload) % 32))
        table += name(key) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
        table += struct.pack("<IQ", quant, len(payload))
        payload += bytes([i + 1]) * size
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 3) + metadata + table
    path.write_bytes(header + b"\x00" * (-len(header) % 32) + payload)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "fixture.gguf"
        fixture(self.path)
        self.model = replay.inspect_model(self.path)

    def test_real_quant_block_sizes_and_expert_axis_offsets(self):
        self.assertEqual(4, self.model["resident_non_routed_tensor_bytes"])
        self.assertEqual(762, self.model["routed_tensor_bytes"])
        self.assertEqual(70, self.model["layers"][1]["bytes_per_expert"])
        self.assertEqual(184, self.model["layers"][2]["bytes_per_expert"])
        slices = replay.expert_slices(self.model, 1, 2)
        self.assertEqual([36, 34], [size for _, size in slices])
        with self.path.open("rb") as handle:
            for i, (offset, size) in enumerate(slices, start=2):
                handle.seek(offset)
                self.assertEqual(bytes([i]) * size, handle.read(size))
        first = replay.expert_slices(self.model, 1, 0)
        self.assertEqual([2 * length for _, length in first],
                         [last[0] - base[0] for last, base in zip(slices, first)])
        with self.assertRaises(ValueError):
            replay.expert_slices(self.model, 1, 3)

    def test_rejects_truncated_data_without_reading_payload(self):
        with self.path.open("r+b") as f:
            f.truncate(self.path.stat().st_size - 1)
        with self.assertRaisesRegex(ValueError, "extends beyond"):
            replay.inspect_model(self.path)

    def trace(self, events):
        path = self.path.with_suffix(".jsonl")
        rows = [dict(phase=p, token_index=t, layer=l, experts=e) for p, t, l, e in events]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return replay.read_trace(path, self.model)

    def test_trace_order_counts_and_floor(self):
        events = [("prompt", 0, 1, [1]), ("prompt", 0, 2, [0]),
                  ("decode", 0, 1, [1]), ("decode", 0, 2, [0]),
                  ("decode", 1, 1, [1]), ("decode", 1, 2, [0])]
        routes, counts, digest = self.trace(events)
        self.assertEqual({"prompt": 1, "decode": 2}, counts)
        self.assertEqual(64, len(digest))
        for policy in ["decode_lru", "decode_prompt_trained_static", "decode_segmented_lru"]:
            report = replay.replay_budget(258 / replay.GIB, 0, 0, 1.0, self.model, routes, counts)
            self.assertEqual(0, report[policy]["modeled_read_bytes"])
            report = replay.replay_budget(4 / replay.GIB, 0, 0, 1.0, self.model, routes, counts)
            self.assertEqual(254, report[policy]["modeled_read_bytes_per_forward_token"])
            self.assertEqual(508, report["decode_any_policy_read_lower_bound_bytes"])
            self.assertEqual(1e9 / 254, report[policy]["io_only_upper_bound_tokens_per_second"])
        self.assertIn("exceed", replay.replay_budget(1 / replay.GIB, 0, 0, None, self.model,
                                                    routes, counts)["status"])
        for bad in (events[:-1], events[1:], [*events[:4], *events[:2]],
                    [("decode", 0, 1, [3])], [("decode", 0, 1, [0, 0])],
                    [*events[:4], ("decode", 3, 1, [0]), ("decode", 3, 2, [1])]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.trace(bad)

    def test_static_cache_charges_prompts_evicted_before_decode(self):
        # Top prompt entry is evicted by its final distinct entry. Training on the
        # prompt does not make a cold selected expert free to fetch at decode.
        model = {"layers": {1: {"bytes_per_expert": 64, "expert_count": 2}}, "resident_non_routed_tensor_bytes": 0}
        routes = {"prompt": [(1, 0), (1, 0), (1, 1)], "decode": [(1, 0), (1, 0)]}
        report = replay.replay_budget(64 / replay.GIB, 0, 0, None, model, routes, Counter(prompt=3, decode=2))
        self.assertEqual(64, report["decode_prompt_trained_static"]["modeled_read_bytes"])

    def test_interval_bound_accounts_for_working_set_and_cold_novelty(self):
        # Every 2-token window references four different experts. Even with future
        # knowledge and a warm 2-expert cache, at least two must be read per window.
        model = {"layers": {1: {"bytes_per_expert": 12, "expert_count": 4}}, "resident_non_routed_tensor_bytes": 0}
        passes = [(1, i) for i in range(4)]
        routes = {"prompt": passes, "decode": passes * 2}
        counts = Counter(prompt=2, decode=4)
        report = replay.replay_budget(24 / replay.GIB, 0, 0, None, model, routes, counts)
        self.assertEqual(48, report["decode_any_policy_read_lower_bound_bytes"])
        routes["prompt"] = []
        counts["prompt"] = 0
        report = replay.replay_budget(24 / replay.GIB, 0, 0, None, model, routes, counts)
        self.assertEqual(72, report["decode_any_policy_read_lower_bound_bytes"])

    def test_lru_and_segmented_resist_different_patterns(self):
        keys = [(0, i) for i in [1, 1, 2, 3, 1, 2]]
        lru = replay.ByteLRU(40, {0: 20})
        seg = replay.SegmentedLRU(40, {0: 20})
        self.assertEqual([20, 0, 20, 20, 20, 20], [lru.access(k) for k in keys])
        self.assertEqual([20, 0, 20, 20, 0, 20], [seg.access(k) for k in keys])


if __name__ == "__main__":
    unittest.main()
