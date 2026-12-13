"""In-memory regression tests for the two-prompt Kimi slot comparison."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import slots_summary
    from layer2_summary import inplace_counters


class SlotsSummaryTests(unittest.TestCase):
    def setUp(self):
        self.plan = {"settings": {"inplace": True}, "prompts": {"a": {}, "b": {}}}
        self.rows = {}
        for prompt in self.plan["prompts"]:
            for rep in (0, 1, 2):
                for mode in (("plain", "layer2", "inplace") if rep else ("plain",)):
                    reads = [100, 80, 90] if mode != "plain" else [100] * 3
                    packed_ms = 10 if rep == 1 else 100
                    self.rows[prompt, rep, mode] = dict(
                        id=f"{prompt}-{rep}-{mode}", kind="guest" if rep else "native",
                        prompt=prompt, repeat=rep, mode=mode, issues=[], io_issues=[],
                        output_ids=[1, 2, 3], output_tokens=3, prefill_bytes=500,
                        decode_bytes=sum(reads), reader_bytes_by_step=reads,
                        cache_hits_by_step=[0, 2, 1] if mode != "plain" else [0] * 3,
                        first_step_mgmt_ms=packed_ms / 20 if mode == "inplace" else packed_ms,
                        first_to_last_visible_s=9 if mode == "inplace" else 10)

    def score(self):
        study = self.plan, {}, list(self.rows.values()), {}
        with patch.object(slots_summary, "read_cache_study", return_value=study):
            return slots_summary.analyze(None, None, None)

    def test_each_prompt_must_pass_within_repeat_reductions(self):
        self.assertIs(self.score()["registered"]["primary"], True)
        # 75% and 99% reductions fail on A, though totals and pooling with B both pass.
        self.rows["a", 1, "inplace"]["first_step_mgmt_ms"] = 2.5
        self.rows["a", 2, "inplace"]["first_step_mgmt_ms"] = 1
        result = self.score()
        a = result["by_prompt"]["a"]
        self.assertEqual(a["median_paired_first_step_mgmt_reduction_vs_packed_percent"], 87)
        self.assertIs(result["registered"]["primary"], False)
        self.assertIs(result["registered"]["both_at_least_5_percent_shorter_visible_interval"], True)

    def test_matching_totals_cannot_hide_per_step_disagreement(self):
        row = self.rows["b", 2, "layer2"]
        for field in ("cache_hits_by_step", "reader_bytes_by_step", "output_ids"):
            first, second, third = row[field]
            with self.subTest(field=field), patch.dict(row, {field: [first, third, second]}):
                self.assertIs(self.score()["registered"]["primary"], False)

    def test_missing_guest_cannot_be_averaged_away(self):
        self.rows["b", 2, "inplace"]["issues"].append("Missing receipt")
        self.assertIsNone(self.score()["registered"]["primary"])

    def test_agreement_with_observer_does_not_prove_mapping_or_zero_copies(self):
        def audit(**changes):
            cache = dict(slots=2, pool_slots=56, pool_bytes=353239040, lookups=156,
                         hits=0, reused_bytes=0, mapped_slices=468, copied_bytes=0)
            cache.update(changes)
            stderr = "bmoe: inplace " + " ".join(f"{k}={v}" for k, v in cache.items())
            inplace_counters(stderr, cache, 1)

        audit()
        for change in ({"mapped_slices": 467}, {"copied_bytes": 1}, {"pool_slots": 57}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit(**change)
