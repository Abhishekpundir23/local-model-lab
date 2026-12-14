"""Check paired single-pass scoring without a model or guest."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    from onepass_summary import FULL_PASS, PLAN, analyze, annotate


class OnePassTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(PLAN.read_bytes())
        self.rows = {}
        for c in self.plan["order"]:
            row = dict(c, issues=[], timing_issues=[], io_issues=[], output_ids=[3], output_tokens=1,
                       prompt_tokens=300, nonempty=True, natural_stop=True, exact_gold=True,
                       first_visible_s=80 if c["mode"] == "stream512" else 100, last_visible_s=110,
                       peak_rss_kib=3 * 2**20, process_swap_kib=0)
            if c["mode"].startswith("stream"):
                row["prefill_bytes"] = FULL_PASS * (4 if c["ubatch"] == 64 else 1)
                row["decode_bytes"] = 893_190_144
                row["groups"] = [{"aligned_reader_bytes": 893_190_144}]
            self.rows[c["id"]] = row

    def score(self):
        rows = list(self.rows.values())
        study = self.plan, {}, rows, {name: [] for name in self.rows}
        with patch("onepass_summary.read_study", return_value=study):
            return analyze(None, None, None)["registered"]

    def test_full_payload_and_exact_rss_limit_are_allowed(self):
        result = self.score()
        for endpoint in ("primary", "secondary", "mmap"):
            self.assertIs(result[endpoint], True)

    def test_a_single_extra_payload_fails_despite_a_good_median_reduction(self):
        self.rows["guest-tool_return-r2-stream512"]["prefill_bytes"] += 5_226_496
        result = self.score()
        self.assertIs(result["both_prefill_reductions_at_least_70_percent"], True)
        self.assertIs(result["primary"], False)
        self.assertIs(result["secondary"], True)

    def test_a_missing_timing_does_not_erase_the_bytes_result(self):
        self.rows["guest-tool_return-r2-stream64"]["timing_issues"].append("Missing clock")
        result = self.score()
        self.assertIs(result["primary"], True)
        self.assertIsNone(result["secondary"])
        self.assertIs(result["mmap"], True)

    def test_failed_mmap_excluded_even_with_a_partial_clock(self):
        row = self.rows["guest-seed_library-r1-mmap512"]
        row["issues"] = ["Measurement did not finish"]
        failure = {"returncode": -11, "wall_process_s": 15, "peak_process_rss_kib": 8_001_000,
                   "filesystem_input_blocks_512b": 0, "max_observed_process_swap_kib_at_token_event": None,
                   "output_token_ids": [], "visible_answer": "", "wall_to_first_visible_text_s": None,
                   "wall_to_last_visible_text_update_s": None}
        annotate(row, [{"receipt": {}, "guest": {"engine_raw": {"failure": json.dumps(failure)}}}])
        self.assertEqual(row["peak_rss_kib"], failure["peak_process_rss_kib"])
        result = self.score()
        self.assertIsNone(result["mmap"])
        self.assertIs(result["primary"], True)
        self.assertIs(result["secondary"], True)

    def test_matching_each_reference_does_not_guarantee_cross_width_parity(self):
        for r in self.rows.values():
            if r["ubatch"] == 512:
                r["output_ids"] = [2]
        result = self.score()
        self.assertIs(result["all_eight_stream_ids_match_native"], True)
        self.assertIs(result["primary"], False)
        self.assertIs(result["mmap"], True)

    def test_latency_uses_paired_percentages_on_each_prompt(self):
        # -20% and +40% miss the 15% target, despite a 34.5% reduction in summed times.
        self.rows["guest-tool_return-r1-stream64"]["first_visible_s"] = 10
        self.rows["guest-tool_return-r1-stream512"]["first_visible_s"] = 12
        self.rows["guest-tool_return-r2-stream512"]["first_visible_s"] = 60
        result = self.score()
        self.assertIs(result["primary"], True)
        self.assertIs(result["secondary"], False)
        self.assertIs(result["mmap"], True)
