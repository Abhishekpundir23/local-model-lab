"""Check the offline launcher against recorded Kimi progress events, without running a model."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import stream_kimi


class InplaceLauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        report = json.loads((stream_kimi.KIT / "results/kimi-slots-trial.json").read_bytes())
        cls.guest = report["raw_attempts"]["guest-ferry_board-r1-inplace"][0]["guest"]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        ctx = contextlib.ExitStack()
        self.addCleanup(ctx.close)
        ctx.enter_context(patch.object(sys, "platform", "linux"))
        ctx.enter_context(patch.object(stream_kimi.platform, "machine", return_value="x86_64"))
        ctx.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.output = ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.build = ctx.enter_context(patch.object(stream_kimi, "build_engine", return_value=Path("engine")))
        ctx.enter_context(patch.object(stream_kimi, "get_weights", return_value=Path("model")))
        self.process = ctx.enter_context(patch.object(stream_kimi.subprocess, "Popen"))
        self.log = self.guest["engine_raw"]["stderr"]

        def replay(cmd, **kwargs):
            kwargs["stderr"].write(self.log)
            proc = self.process.return_value.__enter__.return_value
            proc.stdout = io.StringIO(self.guest["engine_raw"]["stdout"])
            proc.wait.return_value = 0
            return self.process.return_value

        self.process.side_effect = replay
        self.args = ["stream_kimi.py", "--cache-dir", temp.name, "--offline", "--layer2-inplace",
                     self.guest["measurement"]["message"]]

    def test_single_prompt_uses_the_scored_settings(self):
        with patch.object(sys, "argv", self.args):
            stream_kimi.main()
        self.assertEqual(self.build.call_args.args[1:], (True, False, True))
        cmd = self.process.call_args.args[0]
        for key, value in [("-t", "1"), ("--cache-mb", "0"), ("--ubatch", "64"), ("--io-threads", "4")]:
            self.assertEqual(cmd[cmd.index(key) + 1], value)
        self.assertIn("--layer2-inplace", cmd)
        self.assertIn("--no-odirect", cmd)
        self.assertEqual(self.output.getvalue().strip(), self.guest["measurement"]["visible_answer"])

    def test_partial_mapping_is_rejected(self):
        self.log = self.log.replace("mapped_slices=", "incomplete=")
        with patch.object(sys, "argv", self.args), self.assertRaisesRegex(RuntimeError, "in-place"):
            stream_kimi.main()

    def test_conflicts_fail_before_setup(self):
        for flags in (["--threads", "2"], ["--no-buffered"], ["--cache-mib", "2048"],
                      ["--prompt-lookup"], ["--document", "unused"], ["--ask-again", "another"]):
            with self.subTest(flags=flags), patch.object(sys, "argv", self.args + flags):
                with self.assertRaises(SystemExit) as caught:
                    stream_kimi.main()
                self.assertEqual(caught.exception.code, 2)
        self.build.assert_not_called()
        self.process.assert_not_called()
