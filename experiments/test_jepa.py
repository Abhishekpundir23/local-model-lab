"""Kimi retention controls and causal replay. No model file or guest required."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("JEPA experiments need NumPy")

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import jepa_summary as audit
    import jepa_train as model
    from jepa_data import training


class TrainingTests(unittest.TestCase):
    def test_frozen_train_split(self):
        traces = training()
        self.assertEqual([len(t) for _, t in traces], [96, 96, 96, 42, 46])
        self.assertTrue(set(n for n, _ in traces).isdisjoint({"parcel", "trail", "restock"}))
        x, y = model.examples(traces)
        self.assertEqual(x.shape, (56316, 12))
        self.assertEqual(y.shape, (56316, 21))

    def test_future_changes_targets_only(self):
        steps = [[[0, 1, 2, 3, 4, 5]] for _ in range(4)]
        x, y = model.examples([("a", steps)])
        steps[1][0] = [6, 7, 8, 9, 10, 11]
        z, w = model.examples([("a", steps)])
        np.testing.assert_array_equal(x, z)
        self.assertTrue(np.all(y[:, 0] == 1) and np.all(w[:, 0] == 0))
        # Separate conversations must never create cross-boundary examples.
        combined, _ = model.examples([("a", steps), ("b", steps)])
        np.testing.assert_array_equal(combined, np.vstack([x, x]))

    def test_feature_order_and_recent_use(self):
        self.assertEqual(model.features(13, 1, 128, [1, 0, 6, 4]),
                         [1., .5, 1., .25, 1., 0., 1., 1., 1., 0., 1/6, .5])


class AuditTests(unittest.TestCase):
    def setUp(self):
        # Toy models favor a prior hit one step ago. Otherwise break ties by gate rank.
        direct, net, head = np.zeros(12), np.zeros((12, 12)), np.zeros(12)
        direct[4] = net[4, 0] = head[0] = 1.
        self.params = direct, net, head

    def fixture(self, mode):
        policy = audit.POLICIES[mode]
        history = 3456 if mode == "ranked" else 10368
        stderr = f"""bmoe: predictor policy={policy} calls=3 cpu_ns=0 history_bytes={history}
bmoe: predictor_wall_ns=10
bmoe: retention_trace policy={policy} rows=3
bmoe: retention step=1 layer=1 ids=0,1,2,3,4,5 keep=0,1
bmoe: retention step=2 layer=1 ids=6,7,8,9,5,0 keep=5,0
bmoe: retention step=3 layer=1 ids=10,11,12,13,0,5 keep=0,5"""
        g = dict(engine_raw={"stderr": stderr}, measurement={"retention_trace": dict(policy=policy, rows=3)})
        r = dict(mode=mode, output_tokens=3, cache_hits_by_step=[0, 1, 2], reader_bytes_by_step=[60, 50, 40])
        return r, g

    def test_uses_last_pair_and_preserves_ties(self):
        for mode in audit.POLICIES:
            with self.subTest(mode=mode):
                r, g = self.fixture(mode)
                audit.replay(r, g, self.params, {1: 10})
                self.assertEqual(r["perfect_foresight_min_bytes"], 140)
                self.assertEqual(r["predictor_calls"], 3)
                self.assertEqual(r["exploratory_vs_ranked"]["saved_bytes"], 0)

    def test_different_pair_spends_two_more_requests(self):
        r, g = self.fixture("direct")
        # With no signal, the direct model ties and retains the first two.
        self.params[0].fill(0.)
        g["engine_raw"]["stderr"] = (g["engine_raw"]["stderr"].replace("keep=5,0", "keep=6,7")
                                     .replace("keep=0,5", "keep=10,11"))
        r.update(cache_hits_by_step=[0, 1, 0], reader_bytes_by_step=[60, 50, 60])
        audit.replay(r, g, self.params, {1: 10})
        self.assertEqual(r["exploratory_vs_ranked"], dict(gained_hits=0, lost_hits=2,
                                                          saved_bytes=-20, different_incoming_pairs=1))

    def test_wrong_choice_and_reader_accounting(self):
        r, g = self.fixture("jepa")
        g["engine_raw"]["stderr"] = g["engine_raw"]["stderr"].replace("keep=5,0", "keep=0,5")
        with self.assertRaisesRegex(ValueError, "pair"):
            audit.replay(r, g, self.params, {1: 10})
        r, g = self.fixture("direct")
        r["reader_bytes_by_step"][0] -= 1
        with self.assertRaisesRegex(ValueError, "bytes"):
            audit.replay(r, g, self.params, {1: 10})

    def test_primary_requires_both_controls_and_no_regression(self):
        rows = []
        for name in ("x", "y", "z"):
            base = dict(issues=[], timing_issues=[], io_issues=[], id=name, prompt=name,
                        output_ids=[10], output_tokens=1, exact_gold=False)
            rows.append(dict(base, kind="native", mode="plain"))
            for mode in audit.POLICIES:
                rows.append(dict(base, kind="guest", mode=mode, route_sha256="r",
                                 prefill_bytes=123, process_swap_kib=0,
                                 decode_bytes=99 if mode == "jepa" else 100))
        self.assertTrue(audit.compare(rows)["primary"])  # Exactly 1%.
        regressed = deepcopy(rows)
        regressed[3]["decode_bytes"] = 101
        regressed[7]["decode_bytes"] = 90
        self.assertFalse(audit.compare(regressed)["primary"])
        rows[2]["decode_bytes"] = 99
        self.assertFalse(audit.compare(rows)["primary"])
        rows[-1]["output_ids"] = [11]
        self.assertIsNone(audit.compare(rows)["primary"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit.compare(rows[:-1])
