"""Exercise the offline batch interface with public examples and a fake engine."""
import io
import json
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
        post = unittest.mock.Mock(side_effect=[{"tokens": [1]}, {"tokens": [2] * 1001}])
        with self.assertRaisesRegex(ValueError, "item 2"):
            batch.answer(["first", "second"], post, "grouped")
        self.assertEqual([call.args[0] for call in post.call_args_list], ["/tokenize"] * 2)

    def test_reorder_then_scatter_and_flag_length_limit(self):
        prompts = batch.read_batch(io.BytesIO(b'["A1","B1","A2"]'))
        execution = []
        def post(path, body):
            if path == "/tokenize":
                return {"tokens": [[3, 1], [4, 2], [3, 3]][prompts.index(body["content"])]}
            self.assertFalse(body["stream"])
            self.assertTrue(body["cache_prompt"])
            execution.append(body["prompt"][1])
            return dict(content=str(execution[-1]), truncated=False, stop_type="limit",
                        timings=dict(prompt_n=2, cache_n=0))
        rows = batch.answer(prompts, post, "grouped")
        self.assertEqual(execution, [1, 3, 2])
        self.assertEqual([r["answer"] for r in rows], ["1", "2", "3"])
        self.assertEqual(rows[0]["stop"], "limit")

    @unittest.skipUnless(sys.platform.startswith("linux") and batch.os.uname().machine == "x86_64",
                         "Linux x64 preview")
    def test_offline_failure_cleans_session_and_never_downloads(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch.start.urllib.request, "urlopen") as online:
            with self.assertRaisesRegex(ValueError, "Offline mode"), batch.engine(Path(tmp)):
                self.fail("Expected an empty cache to fail before starting the engine")
            online.assert_not_called()
            self.assertEqual([p.name for p in Path(tmp).iterdir()], [".setup.lock"])
