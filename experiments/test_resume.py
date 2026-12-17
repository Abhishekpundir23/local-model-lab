"""Check Kimi snapshot identity, exact prefix boundaries and paired costs offline."""
from copy import deepcopy
import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import resume_summary as scoring
    from layer2_summary import ONE_PER_LAYER, PLAIN_STEP
    from ngram_summary import audit_prompt_state
    from measure_stream import snapshot_identity


class SnapshotTests(unittest.TestCase):
    def test_snapshot_positions_match_the_saved_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompt.kv"
            data = struct.pack("<IIIiIIiIi", 0x67677371, 2, 1, 7, 1, 1, 0, 1, 0) + b"state"
            path.write_bytes(data)
            path.chmod(0o600)
            row = dict(snapshot_bytes=len(data), snapshot_sha256=hashlib.sha256(data).hexdigest(), input_ids=[7])
            scoring.check_snapshot(path, row)
            changed = data[:24] + struct.pack("<i", 1) + data[28:]
            path.write_bytes(changed)
            row["snapshot_sha256"] = hashlib.sha256(changed).hexdigest()
            with self.assertRaisesRegex(ValueError, "positions"):
                scoring.check_snapshot(path, row)

    def test_private_file_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompt.kv"
            data = struct.pack("<IIIii", 0x67677371, 2, 2, 7, 12) + b"state"
            digest = hashlib.sha256(data).hexdigest()
            path.write_bytes(data)
            path.chmod(0o600)
            self.assertEqual(snapshot_identity(path, digest), ([7, 12], digest, len(data)))
            path.write_bytes(data[:-1] + b"x")
            with self.assertRaisesRegex(ValueError, "differs"):
                snapshot_identity(path, digest)
            path.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "private"):
                snapshot_identity(path)

    def test_input_trace_and_origin(self):
        path = "/host/runs/old-save/attempt-01/prompt.kv"
        cli = ["--kv-load", path]
        cell = {"mode": "load", "source": "old-save"}
        receipt = dict(command=["--saved-result", path.replace("prompt.kv", "guest.json")],
                       host_kv_fadvise={"ok": True})
        kv = dict(action="load", path=path, stored_tokens=2, evaluated_tokens=1, reused_tokens=1,
                  file_bytes=100, sha256="1"*64, verify_s=.05, seal_s=0)
        m = dict(input_ids=[3, 1], prompt_tokens=2, reused_tokens=1, evaluated_tokens=1,
                 kv_file=kv, engine_argv=cli, wall_to_first_token_event_s=2)
        log = ("bmoe: kv_input full_tokens=2 reused_tokens=1 ids=3,1\n"
               "bmoe: kv_file action=load stored_tokens=2 reused_tokens=1 evaluated_tokens=1 file_bytes=100\n")
        guest = dict(measurement=m, command=cli + ["--kv-sha256", kv["sha256"]], engine_raw={"stderr": log})
        audit_prompt_state({}, cell, receipt, guest)
        with self.assertRaisesRegex(ValueError, "source"):
            audit_prompt_state({}, dict(cell, source="other"), receipt, guest)
        m["input_ids"][0] = 4
        with self.assertRaisesRegex(ValueError, "trace"):
            audit_prompt_state({}, cell, receipt, guest)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.doc = {"prior": "old", "reopen": "new"}
        self.rows, self.files = {}, {}
        for prompt, kind, mode, rep in (
                ("old", "native", "plain", 0), ("new", "native", "plain", 0),
                ("old", "guest", "plain", 1), ("old", "guest", "save", 1),
                ("new", "guest", "plain", 1), ("new", "guest", "load", 1),
                ("new", "guest", "load", 2), ("new", "guest", "plain", 2)):
            name = f"{prompt}-{mode}-{rep}"
            load = mode == "load"
            reused = 80 if load else 0
            ids = list(range(100))
            if prompt == "new":
                ids[80] = 101
            row = dict(id=name, prompt=prompt, kind=kind, mode=mode, repeat=rep, issues=[], io_issues=[],
                       timing_issues=[], prompt_tokens=100, input_ids=ids, output_ids=[5, 7], output_tokens=2,
                       evaluated_tokens=100 - reused, reused_tokens=reused, first_visible_s=75 if load else 100,
                       last_visible_s=80 if load else 105, process_exit_s=81 if load else 106, natural_stop=True,
                       nonempty=True, exact_gold=False, peak_rss_kib=3 * 2**20, process_swap_kib=0)
            if kind == "guest":
                row.update(groups=[{"aligned_reader_bytes": PLAIN_STEP}] * 2, decode_bytes=2 * PLAIN_STEP,
                           prefill_bytes=(33 if load else 40) * ONE_PER_LAYER)
            if load:
                row["source"] = "old-save-1"
            if mode in ("save", "load"):
                self.files[name] = dict(action=mode, file_bytes=ONE_PER_LAYER // 2, stored_tokens=100,
                                        path="/host/old-save-1/attempt-01/prompt.kv" if load else "/out/prompt.kv",
                                        sha256="c" * 64, verify_s=3 if load else 0, seal_s=0 if load else 2)
            self.rows[name] = row

    def score(self):
        rows = deepcopy(self.rows)
        for name, row in rows.items():
            attempts = [{"name": "attempt-01", "receipt": {}, "guest": {"measurement": {"kv_file": self.files.get(name)}}}]
            scoring.prepare(row, attempts)
        return scoring.score_document(self.doc, list(rows.values()))

    def test_inclusive_thresholds_and_sealing_cost(self):
        result = self.score()
        self.assertTrue(result["primary"])
        self.assertTrue(result["secondary"])
        self.assertFalse(result["all_exact_gold"])
        pair = result["pairs"][0]
        self.assertEqual(pair["first_visible_reduction_percent"], 25)
        self.assertEqual(pair["charged_prefill_bytes_reduction_percent"], 15)
        self.assertEqual(pair["plain_both_answers_s"], 106 + 105)
        # The load clock includes its three seconds of verification already.
        self.assertEqual(pair["resumed_both_answers_s"], 106 + 2 + 80)

    def test_charge_two_snapshot_reads(self):
        for snap in self.files.values():
            snap["file_bytes"] += 1
        result = self.score()
        self.assertFalse(result["secondary"])
        self.assertTrue(result["primary"])

    def test_match_stops_at_first_difference_and_leaves_one_token_for_logits(self):
        self.assertEqual(scoring.prefix_length([1, 2, 3], [1, 4, 3]), 1)
        self.assertEqual(scoring.prefix_length([1, 2, 3], [1, 2, 3]), 2)
        self.assertEqual(scoring.prefix_length([1, 2, 3], [1]), 0)
        self.rows["new-load-1"].update(reused_tokens=81, evaluated_tokens=19)
        self.assertIsNone(self.score()["primary"])

    def test_different_token_ids_with_same_length(self):
        self.rows["new-load-2"]["input_ids"][-1] += 1
        self.assertIsNone(self.score()["primary"])

    def test_original_snapshot_required_on_each_restart(self):
        for field, value in [("sha256", "0" * 64), ("file_bytes", 3000), ("stored_tokens", 99),
                             ("path", "/host/old-save-1/attempt-02/prompt.kv")]:
            with self.subTest(field=field), patch.dict(self.files["new-load-2"], {field: value}):
                result = self.score()
                self.assertIsNone(result["all_restored_prefixes_verified"])
                self.assertIsNone(result["secondary"])
        self.rows["old-save-1"]["issues"].append("Unsuccessful save")
        self.assertIsNone(self.score()["primary"])

    def test_prior_answer_and_memory_are_part_of_primary(self):
        for field, value in [("output_ids", [5, 8]), ("peak_rss_kib", 3 * 2**20 + 1), ("process_swap_kib", 1)]:
            with self.subTest(field=field), patch.dict(self.rows["old-plain-1"], {field: value}):
                result = self.score()
                self.assertFalse(result["primary"])
                self.assertTrue(result["secondary"])

    def test_reductions_are_paired_before_averaging(self):
        # +50% and -20% miss the cutoff even though the two pooled clocks would pass.
        self.rows["new-load-1"]["first_visible_s"] = 50
        self.rows["new-plain-2"]["first_visible_s"] = 10
        self.rows["new-load-2"]["first_visible_s"] = 12
        result = self.score()
        self.assertEqual(result["median_paired_first_visible_reduction_percent"], 15)
        self.assertFalse(result["primary"])

    def test_failed_run_does_not_supply_partial_scores(self):
        self.rows["new-load-1"]["issues"].append("Incomplete launch")
        result = self.score()
        self.assertIsNone(result["primary"])
        self.assertIsNone(result["secondary"])
        self.assertIsNone(result["pairs"][0]["resumed_both_answers_s"])
        self.assertEqual(result["arms"]["load"]["valid_runs"], 1)

    def test_decode_reads_and_clocks_are_checked_independently(self):
        self.rows["new-load-1"]["timing_issues"].append("Missing clock")
        result = self.score()
        self.assertIsNone(result["primary"])
        self.assertTrue(result["secondary"])
        self.rows["new-load-1"]["timing_issues"].clear()
        self.rows["new-load-2"]["groups"] = [{"aligned_reader_bytes": PLAIN_STEP + x} for x in (1, -1)]
        result = self.score()
        self.assertTrue(result["primary"])
        self.assertIsNone(result["secondary"])
