"""Offline guardrail tests. No model, app or networking required."""
import json
import unittest
from pathlib import Path

if __package__:
    from . import repack_score as replay
else:
    import repack_score as replay


class ObservationTests(unittest.TestCase):
    def setUp(self):
        old = Path(__file__).resolve().parents[1] / "results/desktop-0.1/manifest"
        self.report = json.loads((old / "result.json").read_text())
        self.receipt = json.loads((old / "receipt.json").read_text())
        # Earlier evidence predates process timing and repack flag checks.
        self.report["start_to_server_seen_s"] = 6
        for state in ("answer_processes", "ready_processes"):
            self.report[state]["llama-server"]["no_repack"] = False

    def read(self):
        return replay.observation(self.report, self.receipt, "manifest", "A")

    def test_start_boundaries(self):
        row = self.read()
        self.assertAlmostEqual(row["load_to_server_s"] + row["server_to_ready_s"],
                               self.report["start_to_observed_ready_s"] - row["start_to_load_s"])
        self.assertTrue(row["normal_stop"])

    def test_flag_observed_both_times(self):
        self.report["answer_processes"]["llama-server"]["no_repack"] = True
        with self.assertRaisesRegex(ValueError, "repack"):
            self.read()

    def test_stream_trailing_space(self):
        self.report["raw_answer"] += " "
        with self.assertRaisesRegex(ValueError, "raw answer"):
            self.read()

    def test_different_origins_rejected(self):
        self.report["start_to_first_visible_s"] -= 2
        with self.assertRaisesRegex(ValueError, "origins"):
            self.read()

    def test_incorrect_output_retained(self):
        self.report["events"][1]["event"]["choices"][0]["delta"]["content"] = "XX"
        self.report.update(raw_answer="XX58", exact=False, error="Chat failed")
        self.receipt.update(passed=False, boot_exit=1)
        self.assertFalse(self.read()["exact"])
        self.assertFalse(self.read()["clean_run"])


class PairTests(unittest.TestCase):
    def setUp(self):
        self.runs = []
        for entry in replay.ORDER:
            case, arm = entry.split("-")
            times = dict.fromkeys(replay.TIMES, 1.0)
            if case == "bulletin":
                times["generation_s"] = 1.0
            self.runs.append(dict(case=case, arm=arm, clean_run=True, exact=True, normal_stop=True,
                                  prompt_n=90, predicted_n=30, raw_answer="same",
                                  metrics=dict(times, server_peak_kib=80 if arm == "B" else 100)))

    def test_counterbalanced_ratios(self):
        # Same task, AB then BA. Median of ratios differs from ratio of medians.
        self.runs[4]["metrics"]["server_peak_kib"] = 120
        self.runs[5]["metrics"]["server_peak_kib"] = 200
        output = replay.score(self.runs)
        self.assertAlmostEqual(output["median_b_over_a"]["manifest"]["server_peak_kib"], 0.7)
        self.assertTrue(output["eligible_for_default"])

    def test_both_tasks_required(self):
        self.runs[1]["metrics"]["server_peak_kib"] = 88
        self.assertFalse(replay.score(self.runs)["memory_target"])
        for row in self.runs:
            if row["arm"] == "B":
                row["metrics"].update(dict.fromkeys(replay.START, 0.9))
        self.assertTrue(replay.score(self.runs)["eligible_for_default"])
        self.runs[2]["metrics"]["start_to_complete_s"] = 0.95
        self.assertFalse(replay.score(self.runs)["eligible_for_default"])

    def test_slow_generation_disqualifies_memory_win(self):
        self.runs[2]["metrics"]["generation_s"] = 1.3
        self.assertTrue(replay.score(self.runs)["memory_target"])
        self.assertFalse(replay.score(self.runs)["eligible_for_default"])

    def test_not_enough_predictions(self):
        for i in (6, 7):
            self.runs[i]["predicted_n"] = 15
        self.assertFalse(replay.score(self.runs)["generation_checkable"])
        self.assertFalse(replay.score(self.runs)["eligible_for_default"])

    def test_quality_guards(self):
        for key, replacement in [("raw_answer", "same "), ("prompt_n", 89), ("predicted_n", 29),
                                 ("exact", False), ("clean_run", False), ("normal_stop", False)]:
            with self.subTest(key=key):
                rows = [dict(r) for r in self.runs]
                rows[1][key] = replacement
                self.assertFalse(replay.score(rows)["eligible_for_default"])


if __name__ == "__main__":
    unittest.main()
