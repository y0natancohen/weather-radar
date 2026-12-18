import sys
import unittest

if sys.version_info < (3, 12):  # noqa: UP036 — host-side discovery outside the grid container.
    raise unittest.SkipTest("Grid transition inference requires Python 3.12")

import numpy as np
from scipy.special import logit

from serving import transitions


class TransitionTests(unittest.TestCase):
    def test_neural_matches_research_across_leads_and_batches(self):
        rng = np.random.default_rng(69)
        x = rng.uniform(0, 8, (37, 23))
        tracks = rng.uniform(0, 4, (37, 3, 3, 4))
        matrix = transitions.neural_features(x, tracks)
        fit = transitions.model()
        expected = transitions.network.infer(
            matrix, fit["mean"], fit["scale"], np.asarray(fit["params"]), 4
        )
        np.testing.assert_allclose(
            transitions.neural(x, tracks), expected, atol=1e-14, rtol=0
        )
        for j in range(3):
            np.testing.assert_allclose(
                transitions.neural_probability(matrix[:, j]),
                expected[:, j],
                atol=1e-14,
                rtol=0,
            )
        self.assertAlmostEqual(transitions.blend15(0.2, 0.6), 0.5)

    def test_conditional_gate_uses_its_own_regression(self):
        coeff = np.zeros((3, 12))
        coeff[:, [0, 1, 11]] = np.eye(3)
        fit = {"coefficients": coeff, "intercepts": logit([0.75, 0.1, 0.9])}
        x = np.zeros((5, 12))
        x[1, 0] = -1000
        x[2, 0] = 1000
        x[3, 1] = 1000
        x[4, 11] = -1000
        np.testing.assert_allclose(
            transitions.conditional(x, fit=fit), [0.7, 0.1, 0.9, 0.925, 0.025]
        )

    def test_incompatible_fit_fails_closed(self):
        fit = transitions.model()
        for key, value in (
            ("target_id", "single_minute"),
            ("channels", fit["channels"][::-1]),
            ("classes", fit["classes"][::-1]),
            ("width", 7),
            ("seeds", [65]),
            ("params", np.zeros((3, 331))),
            ("mean", np.zeros(23)),
            ("scale", np.zeros(24)),
            ("coefficients", np.zeros((3, 13))),
            ("intercepts", [1, np.inf, 0]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                transitions.validate({**fit, key: value})

    def test_invalid_inputs_and_logits(self):
        for fn, width in (
            (transitions.neural_probability, 24),
            (transitions.conditional, 12),
        ):
            for x in (
                np.ones((1, width - 1)),
                np.ones(width),
                np.full((1, width), np.nan),
            ):
                with self.assertRaises(ValueError):
                    fn(x)
        fit = transitions.model()
        with self.assertRaisesRegex(ValueError, "neural logits"):
            transitions.neural_probability(
                np.zeros((2, 24)), fit={**fit, "params": np.full((3, 332), np.nan)}
            )
        with self.assertRaisesRegex(ValueError, "conditional logits"):
            transitions.conditional(
                np.zeros((2, 12)), fit={**fit, "intercepts": [0, np.nan, 0]}
            )
