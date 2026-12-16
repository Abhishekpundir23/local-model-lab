"""Small deterministic checks for the Kimi live ranking analysis."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import ranked_summary as ranked
    from layer2_summary import PLAIN_STEP, SMALL_BYTES, LARGE_BYTES


class RetentionTraceTests(unittest.TestCase):
    def setUp(self):
        self.sizes = ranked.layer_sizes()
        # The first pair is cold. Step 2 scores two previously requested IDs
        # highest, breaking their tie in router order. Only layer 1 reuses one.
        lines = ["bmoe: retention_trace policy=current_only rows=78"]
        for step, ids, keep in [(1, "0,1,2,3,4,5", "0,1"),
                                (2, "6,7,8,9,5,3", "5,3"),
                                (3, "10,11,12,13,14,15", "10,11")]:
            for layer in self.sizes:
                if step == 3 and layer == 1:
                    choice, pair = "10,11,12,13,14,5", "5,10"
                else:
                    choice, pair = ids, keep
                lines.append(f"bmoe: retention step={step} layer={layer} ids={choice} keep={pair}")
        self.guest = {"engine_raw": {"stderr": "\n".join(lines)},
                      "measurement": {"retention_trace": {"policy": "current_only", "rows": 78}}}
        self.row = {"mode": "ranked", "output_tokens": 3, "cache_hits_by_step": [0, 0, 1],
                    "reader_bytes_by_step": [PLAIN_STEP, PLAIN_STEP, PLAIN_STEP - LARGE_BYTES]}

    def test_causal_retention_and_ties(self):
        ranked.verify_trace(self.row, self.guest, self.sizes)
        self.assertEqual(self.row["different_pair_from_first_two"], 27)
        self.assertEqual(self.row["verified_layer_visits"], 78)
        self.assertEqual(self.row["exploratory_vs_first_two"],
                         dict(gained_hits=1, lost_hits=0, net_reader_bytes_saved=LARGE_BYTES))

    def test_displaced_hits_count_against_ranked_even_if_other_layers_gain(self):
        raw = self.guest["engine_raw"]
        raw["stderr"] = raw["stderr"].replace("layer=2 ids=10,11,12,13,14,15 keep=10,11",
                                              "layer=2 ids=6,7,12,13,14,15 keep=6,7")
        ranked.verify_trace(self.row, self.guest, self.sizes)
        self.assertEqual(self.row["exploratory_vs_first_two"],
                         dict(gained_hits=1, lost_hits=2, net_reader_bytes_saved=LARGE_BYTES - 2 * self.sizes[2]))

    def test_first_two_with_identical_routes_and_different_reads(self):
        ranked.verify_trace(self.row, self.guest, self.sizes)
        stderr = self.guest["engine_raw"]["stderr"].replace("current_only", "first_two")
        stderr = stderr.replace("keep=5,3", "keep=6,7").replace("keep=5,10", "keep=10,11")
        self.guest["engine_raw"]["stderr"] = stderr
        self.guest["measurement"]["retention_trace"]["policy"] = "first_two"
        row = dict(mode="inplace", output_tokens=3, cache_hits_by_step=[0] * 3,
                   reader_bytes_by_step=[PLAIN_STEP] * 3)
        ranked.verify_trace(row, self.guest, self.sizes)
        self.assertEqual(row["route_sha256"], self.row["route_sha256"])

    def test_matching_hit_counts_cannot_mask_the_wrong_expert_size(self):
        self.row["reader_bytes_by_step"][-1] = PLAIN_STEP - SMALL_BYTES
        with self.assertRaisesRegex(ValueError, "hits or reads"):
            ranked.verify_trace(self.row, self.guest, self.sizes)

    def test_wrong_choice_or_corrupt_router_order_is_invalid(self):
        stderr = self.guest["engine_raw"]["stderr"]
        for before, after in (("keep=5,3", "keep=3,5"), ("keep=5,3", "keep=6,7"),
                              ("layer=1 ", "layer=2 "), ("ids=0,1", "ids=1,1")):
            with self.subTest(after=after), self.assertRaises(ValueError):
                self.guest["engine_raw"]["stderr"] = stderr.replace(before, after, 1)
                ranked.verify_trace(self.row, self.guest, self.sizes)


class RankedPairTests(unittest.TestCase):
    def setUp(self):
        self.rows = {}
        for rep in (0, 1, 2):
            for mode in (ranked.MODES if rep else ("plain",)):
                self.rows[rep, mode] = dict(
                    id=f"{mode}-{rep}", kind="guest" if rep else "native", mode=mode, repeat=rep,
                    issues=[], io_issues=[], timing_issues=[], output_ids=[1, 2], output_tokens=2,
                    exact_gold=False, nonempty=True, natural_stop=True, route_sha256="same",
                    prefill_bytes=500, decode_bytes={"plain": 150, "inplace": 100, "ranked": 96}[mode],
                    peak_rss_kib=3 * 2**20, process_swap_kib=0,
                    first_visible_s=2, last_visible_s=21 if mode == "ranked" else 22)

    def score(self):
        return ranked.score_prompt(list(self.rows.values()))

    def test_speed_and_bytes_have_independent_inclusive_cutoffs(self):
        result = self.score()
        self.assertIs(result["primary"], True)
        self.assertIs(result["secondary"], True)
        self.assertIs(result["all_exact_gold"], False)
        self.rows[2, "ranked"]["peak_rss_kib"] += 1
        self.assertIs(self.score()["primary"], False)
        self.assertIs(self.score()["secondary"], True)

    def test_route_parity_across_repeats_required(self):
        for mode in ("inplace", "ranked"):
            self.rows[2, mode]["route_sha256"] = "different"
        self.assertIs(self.score()["primary"], False)

    def test_missing_counters_and_missing_clocks(self):
        self.rows[1, "ranked"]["io_issues"].append("Missing retention header")
        self.assertIsNone(self.score()["primary"])
        self.assertIs(self.score()["secondary"], True)
        self.rows[2, "plain"]["timing_issues"].append("No visible token")
        self.assertIsNone(self.score()["secondary"])

    def test_reductions_are_paired_before_taking_the_median(self):
        # -4% and +10% miss the 4% goal despite an 8.7% reduction on pooled bytes.
        self.rows[1, "ranked"]["decode_bytes"] = 104
        self.rows[2, "ranked"]["decode_bytes"] = 900
        self.rows[2, "inplace"]["decode_bytes"] = 1000
        result = self.score()
        self.assertEqual(result["median_paired_decode_reduction_vs_inplace_percent"], 3)
        self.assertIs(result["primary"], False)
