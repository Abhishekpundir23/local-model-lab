"""Exercise the offline batch interface with public examples and a fake engine."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import batch


class BatchTests(unittest.TestCase):
    def test_invalid_input(self):
        for raw in [b"[]", b"{}", b"[1]", b'[""]', b'["<|im_end|>"]',
                    b"x" * 262145, b"invalid", json.dumps(["a"] * 17).encode()]:
            with self.subTest(raw=raw[:40]), self.assertRaises(ValueError):
                batch.read_batch(io.BytesIO(raw))

    def test_preflight_all_inputs_before_first_completion(self):
        for arm in ("fifo", "grouped", "ahead"):
            post = unittest.mock.Mock(side_effect=[{"tokens": [1]}, {"tokens": [2] * 1001}])
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, "item 2"):
                batch.answer(["first", "second"], post, arm)
            self.assertEqual([call.args[0] for call in post.call_args_list], ["/tokenize"] * 2)

    def test_reorder_then_scatter_and_flag_length_limit(self):
        prompts = batch.read_batch(io.BytesIO(b'["A1","B1","A2"]'))
        execution = []
        def post(path, body):
            if path == "/tokenize":
                return {"tokens": [[3, 1], [4, 2], [3, 3]][prompts.index(body["content"])]}
            self.assertFalse(body["stream"])
            self.assertTrue(body["cache_prompt"])
            self.assertNotIn("id_slot", body)
            execution.append(body["prompt"][1])
            return dict(content=str(execution[-1]), truncated=False, stop_type="limit",
                        timings=dict(prompt_n=2, cache_n=0))
        rows = batch.answer(prompts, post, "grouped")
        self.assertEqual(execution, [1, 3, 2])
        self.assertEqual([r["answer"] for r in rows], ["1", "2", "3"])
        self.assertEqual(rows[0]["stop"], "limit")

    def test_two_slots_requires_confirmation_before_releasing_an_answer(self):
        for slot in (None, False, 1, "0"):
            result = dict(content="test", truncated=False, stop_type="eos", timings=dict(prompt_n=1, cache_n=0))
            if slot is not None:
                result["id_slot"] = slot
            post = unittest.mock.Mock(side_effect=[{"tokens": [7]}, {"tokens": [8]}, result])
            seen = []
            with self.subTest(slot=slot), self.assertRaisesRegex(RuntimeError, "slot"):
                batch.answer(["first", "second"], post, "ahead", seen.append)
            self.assertFalse(seen)
            self.assertEqual(post.call_count, 3)

    def test_cli_options_and_immediate_delivery(self):
        for flags, expected_slots in (([], [None] * 3), (["--two-slots"], [0, 1, 0])):
            for lines in (True, False):
                stdout = io.StringIO()
                stdin = io.TextIOWrapper(io.BytesIO(b'["A1","B1","A2"]'))
                args = ["batch.py", *flags] + (["--json-lines"] if lines else [])
                slots = []
                tokens = iter([[1] * 256 + [1], [2] * 256 + [2], [1] * 256 + [3]])

                def post(path, body):
                    if path == "/tokenize":
                        return {"tokens": next(tokens)}
                    self.assertEqual(len(stdout.getvalue().splitlines()), len(slots) if lines else 0)
                    slots.append(body.get("id_slot"))
                    return dict(id_slot=slots[-1], content=str(body["prompt"][-1]), truncated=False,
                                stop_type="eos", timings=dict(prompt_n=257, cache_n=0))

                with self.subTest(args=args), patch.object(sys, "argv", args), patch.object(sys, "stdin", stdin), \
                        redirect_stdout(stdout), patch.object(batch, "engine") as engine:
                    engine.return_value.__enter__.return_value = post
                    batch.main()
                    self.assertEqual(slots, expected_slots)
                    self.assertEqual(engine.call_args.kwargs["two_slots"], bool(flags))
                    data = stdout.getvalue()
                    rows = [json.loads(s) for s in data.splitlines()] if lines else json.loads(data)
                    self.assertEqual([r["answer"] for r in rows], ["1", "2", "3"])
                    self.assertEqual(set(rows[0]), {"answer", "stop", "evaluated", "reused"})

    def test_conflicting_flags_rejected_before_opening_cache(self):
        for flag in ("--two-slots", "--json-lines"):
            with self.subTest(flag=flag), patch.object(sys, "argv", ["batch.py", "--group", flag]), \
                    redirect_stderr(io.StringIO()), patch.object(batch, "engine") as engine, self.assertRaises(SystemExit) as err:
                batch.main()
            self.assertEqual(err.exception.code, 2)
            engine.assert_not_called()

    @unittest.skipUnless(sys.platform.startswith("linux") and batch.os.uname().machine == "x86_64",
                         "Linux x64 preview")
    def test_two_slots_keeps_one_thread_and_context_per_slot(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch.start, "get_file", return_value=Path("asset")), \
                patch.object(batch.start, "unpack"), patch.object(batch.start, "find_server", return_value=Path("server")), \
                patch.object(batch, "ready"), patch.object(batch.subprocess, "Popen") as popen:
            for slots in (1, 2):
                with batch.engine(Path(tmp), two_slots=slots == 2):
                    cmd = popen.call_args.args[0]
                    for flag, value in (("--parallel", slots), ("-c", 1024 * slots),
                                        ("--threads", 1), ("--threads-batch", 1), ("--cache-ram", 0)):
                        self.assertEqual(cmd[cmd.index(flag) + 1], str(value))
                    self.assertIn("--offline", cmd)
                    self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
                popen.return_value.terminate.assert_called()

    @unittest.skipUnless(sys.platform.startswith("linux") and batch.os.uname().machine == "x86_64",
                         "Linux x64 preview")
    def test_offline_failure_cleans_session_and_never_downloads(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch.start.urllib.request, "urlopen") as online:
            with self.assertRaisesRegex(ValueError, "Offline mode"), batch.engine(Path(tmp)):
                self.fail("Expected an empty cache to fail before starting the engine")
            online.assert_not_called()
            self.assertEqual([p.name for p in Path(tmp).iterdir()], [".setup.lock"])
