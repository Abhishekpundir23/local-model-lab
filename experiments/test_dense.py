"""Check matched dense-weight and mmap comparisons without a model or guest."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import dense_summary as scoring
    from layer2_summary import ONE_PER_LAYER, PLAIN_STEP
    from ngram_summary import audit_dense_mode


class DenseModeTests(unittest.TestCase):
    log = "load_tensors: loading model tensors (mmap = true, direct_io = false)\n"
    copy = "bmoe: dense-weights=anon — 959 MiB in 352 anon buffers\n"

    def test_anon_requires_evidence_of_copy(self):
        cell = dict(kind="guest", mode="load")
        args = ["--dense-weights", "anon"]
        with self.assertRaisesRegex(ValueError, "did not activate"):
            audit_dense_mode(cell, args, self.log)
        self.assertEqual(audit_dense_mode(cell, args, self.log + self.copy)["dense_weights"], "anon")

    def test_mapping_shared_weights_is_distinct_from_ordinary_mmap(self):
        cell = dict(kind="guest", mode="mapped")
        args = ["--dense-weights", "mmap"]
        self.assertEqual(audit_dense_mode(cell, args, self.log)["dense_weights"], "mmap")
        with self.assertRaisesRegex(ValueError, "Unexpected anonymous"):
            audit_dense_mode(cell, args, self.log + self.copy)
        with self.assertRaisesRegex(ValueError, "Wrong observer"):
            audit_dense_mode(cell, [], self.log)
        whole_model = dict(kind="guest", mode="mmap512")
        with self.assertRaisesRegex(ValueError, "ordinary mmap"):
            audit_dense_mode(whole_model, args, self.log)
        self.assertEqual(audit_dense_mode(whole_model, [], self.log)["predict_spec_max"], "0")


class DenseTests(unittest.TestCase):
    def setUp(self):
        self.doc = {"prior": "old", "reopen": "new"}
        self.rows = {}
        for mode, rep in [("prior", 0), ("reopen", 0), ("save", 1)] + [
                (m, r) for m in scoring.RESTORES for r in (1, 2)]:
            new = mode not in ("prior", "save")
            restored = mode in scoring.RESTORES
            name = f"{mode}-{rep}"
            first = {"load": 110, "mapped": 99, "mmap512": 90}.get(mode, 90)
            row = dict(id=name, prompt="new" if new else "old", repeat=rep,
                       mode=mode if rep else "plain", kind="guest" if rep else "native",
                       issues=[], io_issues=[], timing_issues=[], output_ids=[5, 7], output_tokens=2,
                       nonempty=True, natural_stop=True, exact_gold=False, process_swap_kib=0,
                       first_visible_s=first, last_visible_s=120, process_exit_s=121,
                       load_s=10, prefill_s=60, load_plus_prefill_s=70,
                       peak_rss_kib=(5 if mode == "mmap512" else 3) * 2**20,
                       input_ids=[1, 2, 3, 9 if new else 4], prompt_tokens=4,
                       reused_tokens=3 if restored else 0, evaluated_tokens=1 if restored else 4,
                       snapshot_attempt="attempt-01", snapshot_bytes=20000, snapshot_sha256="a" * 64,
                       stored_tokens=4, prefill_bytes=PLAIN_STEP if mode != "mmap512" else None)
            if restored:
                row["source"] = "save-1"
            self.rows[name] = row

    def score(self):
        return scoring.score_document(self.doc, deepcopy(list(self.rows.values())))

    def test_design_binds_the_three_arms_to_their_own_save(self):
        plan = dict(settings=dict(context=512, generate=64, ubatch=512, threads=1, cache_mib=0,
                                  io_threads=4, resume_kv=True, dense_trial=True),
                    documents={}, prompts={}, order=[])
        for doc in ("a", "b"):
            plan["documents"][doc] = dict(prior=doc+"old", reopen=doc+"new")
            for row in self.rows.values():
                cell = {k: row[k] for k in ("mode", "repeat", "kind")}
                cell.update(id=doc+row["id"], prompt=doc+row["prompt"], ubatch=512)
                if "source" in row:
                    cell["source"] = doc + row["source"]
                plan["order"].append(cell)
                plan["prompts"][cell["prompt"]] = {}
        scoring.validate_design(plan)
        plan["order"][-1]["source"] = "asave-1"
        with self.assertRaisesRegex(ValueError, "earlier save"):
            scoring.validate_design(plan)
        plan["order"].pop()
        with self.assertRaisesRegex(ValueError, "twelve restores"):
            scoring.validate_design(plan)

    def test_inclusive_thresholds_and_independent_quality(self):
        result = self.score()
        self.assertTrue(result["primary"])
        self.assertTrue(result["secondary"])
        self.assertFalse(result["all_exact_gold"])
        pair = result["pairs"][0]
        self.assertEqual(pair["first_visible_vs_load_reduction_percent"], 10)
        self.assertEqual(pair["first_visible_vs_mmap512_reduction_percent"], -10)
        self.assertEqual(pair["last_visible_vs_load_reduction_percent"], 0)
        self.assertEqual(pair["peak_rss_vs_mmap512_reduction_percent"], 40)

    def test_accelerating_model_load_alone_is_insufficient(self):
        for rep in (1, 2):
            self.rows[f"mapped-{rep}"].update(load_s=5, prefill_s=67, load_plus_prefill_s=72, last_visible_s=121)
        result = self.score()
        self.assertEqual(result["median_paired_load_vs_load_reduction_percent"], 50)
        self.assertEqual(result["median_paired_load_plus_prefill_vs_load_saved_s"], -2)
        self.assertEqual(result["median_paired_last_visible_vs_load_saved_s"], -1)
        self.assertFalse(result["primary"])
        self.assertTrue(result["secondary"])

    def test_reductions_are_paired_before_taking_median(self):
        # 10% in the first pair and 5% in the second.
        self.rows["load-2"]["first_visible_s"] = 20
        self.rows["mapped-2"]["first_visible_s"] = 19
        result = self.score()
        self.assertEqual(result["median_paired_first_visible_vs_load_reduction_percent"], 7.5)
        self.assertFalse(result["primary"])

    def test_stream_checks_include_initial_answer_and_both_repetitions(self):
        for name, key, value in (("save-1", "output_ids", [5]), ("save-1", "process_swap_kib", 1),
                                 ("load-2", "peak_rss_kib", 3 * 2**20 + 1),
                                 ("load-1", "prefill_bytes", PLAIN_STEP + ONE_PER_LAYER)):
            with self.subTest(name=name, key=key), patch.dict(self.rows[name], {key: value}):
                result = self.score()
                self.assertFalse(result["primary"])
                self.assertTrue(result["secondary"])

    def test_mmap_failures_keep_the_streaming_comparison(self):
        row = self.rows["mmap512-2"]
        row["issues"].append("Failed launch")
        failed = dict(returncode=-11, wall_process_s=100, peak_process_rss_kib=7 * 2**20,
                      filesystem_input_blocks_512b=50, max_observed_process_swap_kib_at_token_event=0,
                      visible_answer="Part", output_token_ids=[5], wall_to_first_visible_text_s=99,
                      wall_to_last_visible_text_update_s=99, major_page_faults=3, minor_page_faults=5)
        scoring.annotate(row, [{"receipt": {}, "guest": {"engine_raw": {"failure": json.dumps(failed)}}}])
        self.assertEqual(row["partial_ids"], [5])
        self.assertEqual(row["major_page_faults"], 3)
        result = self.score()
        self.assertTrue(result["primary"])
        self.assertIsNone(result["secondary"])
        self.assertIsNone(result["median_paired_peak_rss_vs_mmap512_reduction_percent"])
        self.assertEqual(result["arms"]["mmap512"]["valid_runs"], 1)
        self.assertIsNone(result["arms"]["mmap512"]["median_first_visible_s"])

    def test_wrong_snapshot_or_prefix_cannot_supply_scores(self):
        for key, value in (("snapshot_sha256", "b" * 64), ("snapshot_attempt", "attempt-02"),
                           ("reused_tokens", 2), ("input_ids", [1, 2, 8, 9])):
            with self.subTest(key=key), patch.dict(self.rows["mmap512-1"], {key: value}):
                result = self.score()
                self.assertIsNone(result["secondary"])
                self.assertTrue(result["primary"])
        self.rows["mapped-1"]["reused_tokens"] = 2
        result = self.score()
        self.assertIsNone(result["primary"])
        self.assertIsNone(result["secondary"])

    def test_mmap_speed_memory_and_output_are_independent_gates(self):
        for key, value in (("first_visible_s", 89), ("peak_rss_kib", 5 * 2**20 - 1), ("output_ids", [5])):
            with self.subTest(key=key), patch.dict(self.rows["mmap512-2"], {key: value}):
                result = self.score()
                self.assertFalse(result["secondary"])
                self.assertTrue(result["primary"])

    def test_decode_samples_are_separate_from_process_page_faults(self):
        row = self.rows["mapped-1"]
        row.update(groups=[{"aligned_reader_bytes": PLAIN_STEP}] * 2, decode_bytes=2 * PLAIN_STEP)
        kv = dict(file_bytes=20000, sha256="a" * 64, path="/host/save-1/attempt-01/prompt.kv",
                  stored_tokens=4, verify_s=.03, seal_s=0)
        csv = ("rss_anon_mib,rss_file_mib,majflt\n21.2,200.0,1\n30.8,198.6,2\n"
               "# summary load_s=10 prefill_s=60\n")
        guest = dict(measurement=dict(major_page_faults=15, minor_page_faults=100, kv_file=kv),
                     engine_raw={"csv": csv})
        scoring.annotate(row, [{"name": "attempt-01", "receipt": {}, "guest": guest}])
        self.assertEqual(row["max_sampled_decode_anon_mib"], 30.8)
        self.assertEqual(row["first_sampled_decode_file_mib"], 200)
        self.assertEqual(row["major_page_faults"], 15)
        self.assertEqual(row["decode_major_faults"], 3)
        self.assertEqual(row["load_plus_prefill_s"], 70)
        self.assertEqual(row["snapshot_attempt"], "attempt-01")
