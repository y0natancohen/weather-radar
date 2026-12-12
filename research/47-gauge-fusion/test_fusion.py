import unittest

import numpy as np
from features47 import Network
from panel import CACHE, aligned_sum, index, minute
from results import verify


class WindowTests(unittest.TestCase):
    def test_complete_native_windows(self):
        a = np.array([0.0, np.nan, 1.0, np.nan, 0.0, np.nan, np.nan])
        np.testing.assert_equal(
            aligned_sum(a, 10, 20), [np.nan, np.nan, 1.0, np.nan, 1.0, np.nan, np.nan]
        )
        with self.assertRaises(ValueError):
            aligned_sum(a, 15, 10)

    def test_equal_weight_to_stations(self):
        r = np.array(
            [[100, 0, 15, 1, 1, 1], [101, 0, 15, 1, 1, 1], [103, 1, 15, 0, 1, 1]]
        )
        result = verify(r, np.zeros(3), np.ones(3), np.ones(3, bool))
        self.assertEqual(result["model"], 0.5)
        self.assertEqual(result["gain"], 0.0)


@unittest.skipUnless(
    (CACHE / "panel.npz").exists(), "requires the archived observation panel"
)
class ExclusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = Network()

    def test_held_station_cannot_affect_neighbors(self):
        net = self.net
        ids = np.arange(
            index(minute("2026-12-01T05:00")), index(minute("2026-12-01T06:00"))
        )
        j = net.sites.index("dagan")
        start, end = ids[0] - 48, ids[-1] + 1
        old = [
            v.copy()
            for v in (
                net.history[start:end, j],
                net.data["surface"][start:end, j],
                net.data["upper"][start:end],
            )
        ]

        def predict_features():
            return net.features(ids, 0, 30, blocked=(j,))[0]

        before = predict_features()
        try:
            net.history[start:end, j] = 99
            net.data["surface"][start:end, j] = 99
            net.data["upper"][start:end] = 99
            np.testing.assert_equal(predict_features(), before)
        finally:
            (
                net.history[start:end, j],
                net.data["surface"][start:end, j],
                net.data["upper"][start:end],
            ) = old

    def test_target_excluded_and_future_observations_invisible(self):
        net = self.net
        i = index(minute("2026-12-01T05:00"))
        features = lambda: net.features(np.array([i]), 0, 15, mode="hidden")
        x, fields, *_ = features()
        self.assertTrue(
            all(
                np.isnan(x[0, k])
                for k, n in enumerate(fields)
                if n.startswith("local_")
            )
        )
        inputs = [
            net.history,
            *(net.data[k] for k in ("radar", "surface", "airport", "upper", "ir")),
        ]
        saved = [a[i : i + 12].copy() for a in inputs]
        try:
            for a in inputs:
                a[i : i + 12] = 88
            np.testing.assert_equal(x, features()[0])
        finally:
            for a, v in zip(inputs, saved, strict=True):
                a[i : i + 12] = v


if __name__ == "__main__":
    unittest.main()
