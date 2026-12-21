"""Synthetic receipts exercise every paired decision gate, without running inference."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import work_reuse_summary as audit


PLAN = Path(__file__).resolve().parents[1] / "results/compute-reuse-plan.json"


def sample(plan, digest, arm):
    guest = dict(cpus=1, affinity=[0], interfaces=["lo"], swap_devices=0,
                 memory_kib=dict(MemTotal=8 * 2**20, SwapTotal=0))
    counter = dict(user_s=1, system_s=1, VmHWM_kib=500, VmSwap_kib=0, io=None)
    inputs = {"A1": [1, 2, 3], "B1": [4, 5, 6], "A2": [1, 2, 7], "B2": [4, 5, 8]}
    order = audit.schedule(inputs, arm)
    elapsed = 8.5 if arm == "grouped" else 10
    receipt = dict(command=["work_reuse.py", "--arm", arm, "--plan-sha256", digest, "--plan", PLAN.name,
                            "--engine", "engine", "--model", plan["model"], "--out", "/out/result.json"],
                   host_input_blocks_512b=0, exit_code=0, sha256=plan["sha256"].copy())
    result = dict(arm=arm, command=["engine", "-m", plan["model"], "--host", "127.0.0.1", "--port", "123",
                                   *audit.SERVER_FLAGS], generate=audit.GENERATE, tokenize=audit.TOKENIZE,
                  guest_before=guest, guest_after=guest, server_before=counter,
                  server_after=dict(counter, user_s=elapsed), client_after=counter,
                  batch_wall_s=elapsed, batch_cpu_s=elapsed, server_cpu_s=elapsed-1, client_cpu_s=1,
                  startup_s=2, tokenize_s=.2, schedule_s=.01, peak_rss_kib=500, exit_code=0,
                  plan_sha256=digest, order=order, results=[])
    for i, request in enumerate(plan["requests"]):
        key, text = request["id"], request["expected"]
        pos = order.index(key)
        shared = 2 if arm == "grouped" and pos % 2 else 0
        result["results"].append(dict(
            id=key, input_ids=inputs[key], adjacent_prefix_n=shared, ids_complete=True, exact=True,
            timings=dict(cache_n=shared, prompt_n=3-shared, predicted_n=1),
            tokens_evaluated=3, answer=text, token_ids=[i], tokens_predicted=1,
            events=[dict(text=text, ids=[i], s=.25)], truncated=False, stop_type="eos",
            first_visible_s=.25, last_visible_s=.25, done_s=.5, sent_s=1+pos, server_after=counter))
    return dict(result=result, receipt=receipt)


class WorkReuseSummaryTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(PLAN.read_bytes())
        self.digest = hashlib.sha256(PLAN.read_bytes()).hexdigest()
        self.raw = {name: sample(self.plan, self.digest, name.split("-")[1]) for name in audit.CELLS}
        self.grouped = self.raw["03-grouped"]["result"]

    def analyze(self):
        return audit.analyze(self.plan, self.digest, self.raw)

    def test_exact_boundary_passes_and_reordering_cost_is_reported(self):
        report = self.analyze()
        self.assertTrue(report["primary"], report["cells"])
        self.assertEqual(report["cells"]["03-grouped"]["prompt_n"], 8)
        self.assertEqual(report["pairs"][1]["grouped_minus_fifo_queue_done_s"]["B1"], 1)

    def test_no_averaging_across_repetitions_or_cpu_and_wall(self):
        self.grouped["batch_wall_s"] = 8.51
        self.assertFalse(self.analyze()["primary"])
        self.grouped.update(batch_wall_s=8, client_cpu_s=1.01, batch_cpu_s=8.51)
        self.assertFalse(self.analyze()["primary"])

    def test_no_saved_work_fails_even_if_wall_clock_is_fast(self):
        for row in self.grouped["results"]:
            row["timings"].update(cache_n=0, prompt_n=3)
        self.assertFalse(self.analyze()["primary"])

    def test_trimmed_exact_is_insufficient_for_output_parity(self):
        row = self.grouped["results"][1]
        row["answer"] += " "
        row["events"][0]["text"] = row["answer"]
        self.assertFalse(self.analyze()["primary"])

    def test_matching_wrong_case_fails_quality_without_invalidating_measurements(self):
        for cell in self.raw.values():
            row = cell["result"]["results"][1]
            row.update(answer=row["answer"].upper(), exact=False)
            row["events"][0]["text"] = row["answer"]
        report = self.analyze()
        self.assertFalse(report["primary"])
        for pair in report["pairs"]:
            self.assertFalse(pair["checks"]["all_exact"])
            self.assertTrue(pair["checks"]["same_answer"])
            self.assertTrue(pair["checks"]["both_cells_valid"])

    def test_changed_ids_despite_same_text(self):
        row = self.grouped["results"][0]
        row["token_ids"] = row["events"][0]["ids"] = [55]
        self.assertFalse(self.analyze()["primary"])

    def test_denies_input_drift_even_if_the_second_pair_agrees(self):
        for name in ("03-grouped", "04-fifo"):
            self.raw[name]["result"]["results"][0]["input_ids"][-1] = 66
        self.assertFalse(self.analyze()["primary"])

    def test_missing_or_contradictory_evidence_fails(self):
        row = self.grouped["results"][1]
        for obj, field, change in (
            (row, "ids_complete", False), (row, "truncated", True), (row, "first_visible_s", .1),
            (row, "events", []), (self.grouped["guest_after"], "swap_devices", 1),
            (self.grouped["server_after"], "VmSwap_kib", 10),
            (self.raw["02-grouped"]["receipt"]["sha256"], "engine", "wrong"),
            (self.grouped, "exit_code", 1), (self.grouped, "results", []),
        ):
            with self.subTest(field=field), patch.dict(obj, {field: change}):
                self.assertFalse(self.analyze()["primary"])
