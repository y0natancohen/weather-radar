import unittest

import numpy as np
from blends import METHODS, ROLES, fit, predict
from panels import index, minute
from study import time_folds


class BlendTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(51)
        n = 336
        h = np.tile([15, 30, 60], n // 3)
        stamps = index(minute("2026-02-01")) + np.arange(n) * 24
        y = (rng.random(n) < 0.15).astype(int)
        gate = rng.random(n) > 0.1
        champion = rng.uniform(0.01, 0.8, n)
        self.panel = {
            "rows": np.column_stack(
                [stamps, np.zeros(n, int), h, y, gate, np.ones(n, int)]
            ),
            "active": gate,
            "champion": champion,
            "expert": {
                key: rng.uniform(0, 1, n) for keys in ROLES.values() for key in keys
            },
        }

    def test_methods_preserve_quiet_and_probability_range(self):
        m = self.panel["active"]
        for method in METHODS:
            with self.subTest(method=method):
                fit_spec = fit(method, self.panel, m)
                p = predict(fit_spec, self.panel)
                np.testing.assert_array_equal(p[~m], self.panel["champion"][~m])
                self.assertTrue(np.all((p >= 0) & (p <= 1)))
                if method.startswith("convex"):
                    weights = fit_spec["weights"]
                    for b in (
                        weights.values() if isinstance(weights, dict) else [weights]
                    ):
                        self.assertLessEqual(sum(b), 0.5000001)
                        self.assertGreaterEqual(min(b), 0)

    def test_fold_buffer_includes_outcome_window(self):
        rows = self.panel["rows"]
        seen = np.zeros(len(rows), int)
        for train, valid in time_folds(rows):
            seen += valid
            for issue, lead in rows[train][:, [0, 2]]:
                self.assertTrue(
                    issue > max(rows[valid, 0]) + 288
                    or issue + (lead + 5) // 5 < min(rows[valid, 0]) - 288
                )
        np.testing.assert_array_equal(seen, self.panel["active"])

    def test_missing_role_fails(self):
        del self.panel["expert"]["distilled_matched"]
        with self.assertRaises(ValueError):
            predict({"method": "equal_roles"}, self.panel)
