import math
import unittest

from champion import load_model, predict


class ChampionTest(unittest.TestCase):
    def test_frozen_forecast(self):
        model = load_model()
        for growth in (0, .1, .5, 1):
            result = predict(model, growth)
            coeff, shares = model
            log_odds = coeff["beta"][0] + coeff["beta"][1]*(growth-coeff["mean"][0])/coeff["scale"][0]
            wet = math.exp(log_odds)/(1+math.exp(log_odds))
            self.assertAlmostEqual(result["probabilities"][0], 1-wet)
            for p,s in zip(result["probabilities"][1:],shares):
                self.assertAlmostEqual(p, wet*s)
            self.assertAlmostEqual(sum(result["probabilities"]),1)

    def test_invalid_inputs(self):
        for value in (True, None, "0", -1, 2, float("nan")):
            with self.assertRaises(ValueError):
                predict(load_model(),value)
