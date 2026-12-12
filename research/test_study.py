import unittest

import numpy as np
from judge import judge, metrics
from models import CENTRAL, GX, GY, fields
from evaluate import HALF_INPUT, predictions


class StudyTests(unittest.TestCase):
    def test_weight_and_blind_gate(self):
        data = np.ones((14, 5, 3, 5))
        data[:, :, :, 0] = 2
        data[:, :, :, 1] = 10
        candidate = data.copy()
        candidate[:, :, 0, 0] = 3
        self.assertAlmostEqual(metrics(candidate)["weighted"][2], 0.26)
        selection = dict(gain15=0.06, central15=0.1, gain30=0.06, gain60=0.06)
        self.assertEqual(
            judge(selection, [candidate, data], True)["verdict"], "PROMOTE"
        )
        self.assertEqual(judge(selection, [data, data], True)["verdict"], "HOLD")
        self.assertEqual(CENTRAL.sum(), 256)

    def test_incumbent_parity_at_registered_leads(self):
        rng = np.random.default_rng(42)
        old = np.zeros((2 * HALF_INPUT, 2 * HALF_INPUT), dtype=np.uint8)
        for x, y in rng.integers(10, 300, size=(35, 2)):
            old[y : y + 8, x : x + 8] = 1
        seq = [np.roll(old, i, axis=1) for i in range(4)]
        prior = list(predictions(*seq[-3:], GX, GY))
        for _, lead, _, pred in fields(
            [(s, s.astype(float)) for s in seq], ["lk:nearest:0.50"]
        ):
            np.testing.assert_array_equal(pred, prior[lead - 1][-1])
