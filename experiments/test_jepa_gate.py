"""Calibration, retained-pair audit and replay control for the gated policies."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("JEPA experiments need NumPy")

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import jepa_gate as gate
    import jepa_summary as audit


class TestGate(unittest.TestCase):
    def test_threshold_ignores_zero_and_counts_all_ties(self):
        self.assertEqual(gate.threshold([0, 5, 0, 4, 1, 5]), dict(cutoff=5, positive=4, accepted=2))
        self.assertEqual(gate.threshold([3, 2, 7, 1, 6])["cutoff"], 6)
        with self.assertRaises(ValueError):
            gate.threshold([0, 0])

    def test_indices_retain_router_ties_and_use_pair_gain(self):
        self.assertEqual(gate.candidates([3, 4, 3, 3, 1, 2], [0, 4, 4, 3, 2, 0]),
                         ([1, 0], [1, 2], 4))

    def test_only_previous_pair_is_credited(self):
        # A gap of four should pass exactly at four. When rejected, the
        # lost ranked hit from the first proposal appears only in replay.
        for cutoff, pair, hits in [(4, "2,3", 0), (5, "0,1", 1)]:
            stderr = f"""bmoe: predictor policy=jepa calls=2 cpu_ns=1 history_bytes=10368
bmoe: predictor_wall_ns=2
bmoe: retention_trace policy=jepa rows=2
bmoe: retention step=1 layer=1 ids=0,1,2,3,4,5 keep={pair}
bmoe: retention step=2 layer=1 ids=0,6,7,8,9,10 keep=0,6"""
            guest = dict(engine_raw={"stderr": stderr}, measurement={"retention_trace": dict(policy="jepa", rows=2)})
            row = dict(mode="jepa", output_tokens=2, cache_hits_by_step=[0, hits],
                       reader_bytes_by_step=[60, 60-10*hits])
            predict = unittest.mock.Mock(side_effect=[np.array([0, 0, 2, 2, 0, 0]), np.zeros(6)])
            audit.replay(row, guest, None, {1: 10}, predict, {"jepa": dict(cutoff=cutoff)})
            self.assertEqual(row["ungated_replay"], dict(hits=0, decode_bytes=120, gained_hits=0,
                                                        lost_hits=1, different_incoming_pairs=1))
            self.assertEqual(row["exploratory_vs_ranked"]["lost_hits"], 1-hits)

    def test_secondary_requires_lower_demand_and_half_as_many_losses(self):
        rows = [dict(mode="ranked", hits=3)]
        for mode in ("jepa", "direct"):
            rows.append(dict(mode=mode, hits=2, decode_bytes=100,
                             exploratory_vs_ranked=dict(lost_hits=1, gained_hits=0, different_incoming_pairs=1),
                             ungated_replay=dict(hits=1, decode_bytes=110, lost_hits=2, gained_hits=0,
                                                 different_incoming_pairs=2)))
        self.assertTrue(audit.score_gate(rows)["jepa"]["secondary"])
        rows[1]["decode_bytes"] = 110
        self.assertFalse(audit.score_gate(rows)["jepa"]["secondary"])
        self.assertTrue(audit.score_gate(rows)["direct"]["secondary"])
