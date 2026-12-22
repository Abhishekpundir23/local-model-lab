"""Offline, synthetic evidence for queue policy, eligibility and comparison checks."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import queue_slots_summary as audit
    from work_reuse import prefix


def fixture(plan, digest, name):
    arm = name.split("-")[1]
    guest = dict(cpus=1, affinity=[0], interfaces=["lo"], swap_devices=0,
                 memory_kib=dict(MemTotal=8 * 2**20, SwapTotal=0))
    elapsed = {"fifo": 10, "grouped": 8.0, "lru": 9.0, "ahead": 8.5}[arm]
    counter = dict(user_s=1, system_s=1, VmHWM_kib=512, VmSwap_kib=0, io=None)
    receipt = dict(command=["--output-dir", name, "queue_slots.py", "--arm", arm, "--plan-sha256", digest, "--plan",
                            "queue-slots-plan.json", "--engine", "engine", "--model", plan["model"],
                            "--out", "/out/result.json"], exit_code=0, host_input_blocks_512b=100,
                   sha256=plan["sha256"].copy(), host_model_fadvise="DONTNEED",
                   host={"model": "synthetic"}, start_utc=f"2026-01-01T00:{name[:2]}:00+00:00")
    result = dict(arm=arm, command=["engine", "-m", plan["model"], "--host", "127.0.0.1", "--port", "1234",
                                   *audit.flags_for(arm)], generate=audit.GENERATE, tokenize=audit.TOKENIZE,
                  server_before=counter, server_after=dict(counter, user_s=elapsed), client_after=counter.copy(),
                  batch_wall_s=elapsed, batch_cpu_s=elapsed, server_cpu_s=elapsed - 1, client_cpu_s=1,
                  startup_s=2, tokenize_s=.2, schedule_s=.01, peak_rss_kib=512, exit_code=0,
                  guest_before=guest, guest_after=guest.copy(), plan_sha256=digest)
    rows = plan["requests"]
    inputs = {row["id"]: [doc] * 512 + [100+i] for i, (row, doc) in enumerate(zip(rows, [1, 2, 1, 3, 2, 2]))}
    jobs = audit.assign(inputs, arm)
    result["order"] = [name for name, slot in jobs]
    previous, outputs = {}, {}
    for i, (name, slot) in enumerate(jobs):
        text = next(r["expected"] for r in rows if r["id"] == name)
        shared = prefix(inputs[name], previous.get(slot, []))
        reused = min(shared, 384 if arm == "ahead" else 128)
        previous[slot] = inputs[name]
        token = inputs[name][-1]
        outputs[name] = dict(
            id=name, slot=slot, observed_slot=slot, input_ids=inputs[name], adjacent_prefix_n=shared,
            ids_complete=True, exact=True, timings=dict(cache_n=reused, prompt_n=513-reused, predicted_n=1),
            tokens_evaluated=513, answer=text, token_ids=[token], tokens_predicted=1,
            events=[dict(text=text, ids=[token], s=.25)], truncated=False, stop_type="eos",
            first_visible_s=.25, last_visible_s=.25, done_s=.5, sent_s=1+i, server_after=counter)
    result["results"] = [outputs[name] for name in inputs]
    return dict(result=result, receipt=receipt)


class QueueSlotAuditTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(order=list(audit.CELLS), requests=[dict(id=name, expected=name) for name in "abcdef"],
                         sha256={"runner": "planned"}, model="model.gguf")
        self.raw = {name: fixture(self.plan, "digest", name) for name in audit.CELLS}
        self.ahead = self.raw["04-ahead"]["result"]

    def analyze(self):
        return audit.analyze(self.plan, "digest", self.raw)

    def test_boundary_and_queue_delays(self):
        report = self.analyze()
        self.assertTrue(report["primary"], report["blocks"])
        self.assertEqual(report["blocks"][1]["names"]["fifo"], "08-fifo")
        self.assertEqual(report["blocks"][0]["ahead_vs"]["fifo"]["batch_cpu_s"]["reduction_pct"], 15)
        self.assertGreater(report["blocks"][0]["versus_fifo"]["grouped"]["worst_extra_delay_s"]["queue_done_s"], 0)
        self.assertEqual(report["blocks"][0]["versus_fifo"]["ahead"]["worst_extra_delay_s"]["queue_done_s"], 0)

    def test_next_slot_cannot_reuse_the_other_slots_history(self):
        row = self.ahead["results"][1]
        self.assertNotEqual(row["slot"], self.ahead["results"][0]["slot"])
        row["timings"].update(cache_n=1, prompt_n=512)
        self.assertFalse(self.analyze()["primary"])

    def test_checks_assignment_independently_of_server_agreement(self):
        row = self.ahead["results"][0]
        for fields in ({"observed_slot": 1}, {"slot": 1, "observed_slot": 1}):
            with patch.dict(row, fields):
                self.assertFalse(self.analyze()["primary"])

    def test_one_missed_cutoff_in_one_block_is_enough(self):
        self.ahead["batch_wall_s"] = 8.501
        self.assertFalse(self.analyze()["primary"])
        self.ahead["batch_wall_s"] = 8.5
        self.raw["06-lru"]["result"].update(batch_cpu_s=8.9, client_cpu_s=.9)
        self.assertFalse(self.analyze()["primary"])

    def test_peak_limit_is_in_kib_and_inclusive(self):
        for delta, passed in [(256 * 1024, True), (256 * 1024 + 1, False)]:
            self.ahead["server_after"]["VmHWM_kib"] = self.ahead["peak_rss_kib"] = 512 + delta
            self.assertEqual(self.analyze()["primary"], passed)

    def test_ahead_must_save_prompt_evaluations(self):
        for row in self.ahead["results"]:
            row["timings"].update(cache_n=0, prompt_n=513)
        self.assertFalse(self.analyze()["primary"])

    def test_exactness_of_controls_is_separate_from_consistency(self):
        row = self.raw["02-grouped"]["result"]["results"][0]
        row.update(answer="A", exact=False)
        row["events"][0]["text"] = row["answer"]
        checks = self.analyze()["blocks"][0]["checks"]
        self.assertTrue(checks["all_cells_valid"])
        self.assertFalse(checks["all_exact"])

    def test_descriptive_controls_must_match_fifo_token_ids(self):
        for name in ("02-grouped", "06-lru"):
            row = self.raw[name]["result"]["results"][0]
            with self.subTest(name=name), patch.dict(row, token_ids=[999]), patch.dict(row["events"][0], ids=[999]):
                report = self.analyze()
                self.assertFalse(report["primary"])
                self.assertTrue(all(b["checks"]["all_exact"] for b in report["blocks"]))
                self.assertEqual(sum(b["primary"] for b in report["blocks"]), 1)

    def test_length_stop_retains_descriptive_metrics_but_cannot_pass(self):
        row = self.ahead["results"][0]
        row.update(stop_type="limit")
        report = self.analyze()
        cell = report["cells"]["04-ahead"]
        self.assertTrue(cell["issues"])
        self.assertEqual(cell["requests"]["a"]["queue_done_s"], 1.5)
        self.assertEqual(cell["requests"]["a"]["stop_type"], "limit")
        self.assertGreater(cell["cache_n"], 0)
        self.assertEqual(report["blocks"][0]["ahead_vs"]["fifo"]["batch_cpu_s"]["reduction_pct"], 15)
        self.assertFalse(report["primary"])

    def test_trimmed_exact_does_not_excuse_id_or_text_drift(self):
        row = self.ahead["results"][0]
        row["token_ids"] = row["events"][0]["ids"] = [99]
        self.assertFalse(self.analyze()["primary"])
        row["token_ids"] = row["events"][0]["ids"] = [100]
        row["answer"] = row["events"][0]["text"] = "a "
        self.assertFalse(self.analyze()["primary"])

    def test_agreement_within_block_cannot_hide_input_drift(self):
        for name in audit.CELLS[4:]:
            self.raw[name]["result"]["results"][0]["input_ids"][-1] = 999
        self.assertFalse(self.analyze()["primary"])

    def test_changed_execution_or_corrupt_stream(self):
        row = self.ahead["results"][0]
        for obj, key, value in (
            (row, "tokens_predicted", 2), (row, "ids_complete", False), (row, "events", []),
            (row, "sent_s", 0), (row, "truncated", True), (self.ahead, "order", list("bacdef")),
            (self.ahead["guest_after"], "swap_devices", 1), (self.ahead["client_after"], "VmSwap_kib", 4),
            (self.ahead, "command", ["engine"]), (self.raw["03-lru"]["receipt"], "sha256", {}),
            (self.raw["05-ahead"]["result"], "exit_code", 3),
            (self.raw["06-lru"]["receipt"], "host", {"model": "different"}),
            (self.raw["03-lru"]["receipt"], "start_utc", self.raw["01-fifo"]["receipt"]["start_utc"]),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: value}):
                self.assertFalse(self.analyze()["primary"])

    def test_missing_boot_is_rejected(self):
        del self.raw["08-fifo"]
        with self.assertRaises(ValueError):
            self.analyze()

    def test_cli_recomputes_saved_report_and_rejects_an_edited_decision(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            base = Path(tmp)
            path = base / "queue-slots-plan.json"
            report = base / "report.json"
            self.plan["sha256"] = {key: hashlib.sha256(Path(audit.__file__).with_name(filename).read_bytes()).hexdigest()
                                    for key, filename in audit.SOURCES.items()}
            path.write_text(json.dumps(self.plan))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            for name in audit.CELLS:
                folder = base / name
                folder.mkdir()
                for key, data in fixture(self.plan, digest, name).items():
                    (folder / f"{key}.json").write_text(json.dumps(data))
            args = ["queue_slots_summary.py", "--plan", str(path), "--plan-sha256", digest]
            with patch.object(sys, "argv", args + ["--raw-dir", str(base), "--out", str(report)]):
                audit.main()
            with patch.object(sys, "argv", args + ["--verify", str(report)]):
                audit.main()
                stored = json.loads(report.read_bytes())
                self.assertTrue(stored["primary"])
                stored["primary"] = False
                report.write_text(json.dumps(stored))
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    audit.main()
