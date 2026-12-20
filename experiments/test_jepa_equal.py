"""Test isolation and scoring of the same-width direct and latent targets."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("JEPA experiments need NumPy")

with patch.object(sys, "path", [str(Path(__file__).parent / "guest8"), *sys.path]):
    import jepa_equal as equal
    import jepa_train as pilot
    import jepa_summary as audit


class EqualPolicyTests(unittest.TestCase):
    def test_reproducible_single_target_fit(self):
        x = np.eye(12)
        y = np.arange(12) % 2
        encoder, head = equal.direct_fit(x, y)
        self.assertEqual(encoder.shape, (12, 12))
        self.assertEqual(head.shape, (12,))
        self.assertEqual(encoder.nbytes + head.nbytes, 1248)
        for a, b in zip((encoder, head), equal.direct_fit(x, y)):
            np.testing.assert_array_equal(a, b)
        self.assertLess(abs(np.tanh(x @ encoder) @ head - (y - y.mean())).max(), .01)

    def test_latent_path_matches_pilot_and_direct_uses_its_own_encoder(self):
        x = np.eye(12)
        a = np.arange(12) / 12
        b = np.eye(12) * .5
        c = np.eye(12) * -.5
        params = (c, a, b, a)
        np.testing.assert_array_equal(equal.predict(params, x, True), pilot.predict((a, b, a), x, True))
        np.testing.assert_array_equal(equal.predict(params, x, False), -equal.predict(params, x, True))
        self.assertFalse(np.array_equal(equal.predict(params, x, False), pilot.predict((a, b, a), x, False)))

    def test_pilot_training_digest_is_mandatory(self):
        fake = [np.zeros(12), np.eye(12), np.zeros(12)]
        with patch.object(pilot, "fit", return_value=(fake, {})):
            with self.assertRaisesRegex(ValueError, "Frozen JEPA"):
                equal.fit()

    def test_replay_requires_the_correct_trainer(self):
        with self.assertRaisesRegex(ValueError, "training sources"):
            audit.policies({"training": {"sources": {"experiments/guest8/jepa_train.py": "",
                                                     "experiments/guest8/jepa_data.py": ""}}}, equal)
