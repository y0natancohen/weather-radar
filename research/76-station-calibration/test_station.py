import json
from pathlib import Path
import unittest

import numpy as np

import replay_station as replay
from station_fit import fit
from test_predictor import v7_inputs, v7_model


class StationFitTest(unittest.TestCase):
    def test_every_wet_minute_including_edges(self):
        for pos in range(5):
            window = [0.] * 5
            window[pos] = 0.5
            rows = [(lead, 2, window) for lead in replay.FUTURE]
            for record in fit(rows).values():
                self.assertEqual(record["n"], 1)
                self.assertEqual(record["off_center"], int(pos != 2))
                self.assertEqual(record["rate"], [0.125, 0.125, 0.625, 0.125])

    def test_exclude_dry_and_incomplete_even_if_center_wet(self):
        keep = [(h, 1, [0, 0, .2, 0, 0]) for h in replay.FUTURE]
        excluded = [(h, 50, [0] * 5) for h in replay.FUTURE]
        for pos in range(5):
            for missing in (np.nan, -1, np.inf):
                incomplete = [0, 0, .2, 0, .3]
                incomplete[pos] = missing
                excluded.extend((h, 50, incomplete) for h in replay.FUTURE)
        self.assertEqual(fit(keep), fit(keep + excluded))
        with self.assertRaisesRegex(ValueError, "No complete wet"):
            fit(excluded)

    def test_smoothing_and_sample_weights_on_both_label_types(self):
        rows = [(h, 3, [.3, .2, 0, .2, .1]) for h in replay.FUTURE]
        rows += [(h, 1, [0, 0, .1, 0, 0]) for h in replay.FUTURE]
        for rec in fit(rows).values():
            np.testing.assert_allclose(rec["total"], np.array([3, 1, 1, 7]) / 12)
            np.testing.assert_allclose(rec["rate"], np.array([3, 1, 7, 1]) / 12)
        self.assertEqual(fit(rows, center_only=True)[30]["n"], 1)

    def test_invalid_rows(self):
        for row in ((10, 1, [0] * 5), (60, 0, [1] * 5), (30, 1, [1] * 4)):
            with self.assertRaises(ValueError):
                fit([row])

    def test_paired_uncertainty_omits_entire_storm(self):
        d = np.array([2., -1., 1., 0.])
        result = replay.paired(d, np.array([1, 1, 2, -1]))
        self.assertEqual(result["omit_storm"], {"1": .5, "2": 1/3})


class StationReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fitted = replay.fits()
        cls.stored = json.loads(Path(__file__).with_name("results.json").read_bytes())

    def test_training_and_reference_reproduce(self):
        self.assertEqual(json.loads(json.dumps(self.fitted)), self.stored["fitted"])
        for h in replay.FUTURE:
            np.testing.assert_allclose(self.fitted["center"][h]["total"],
                                       replay.release.predictor.CHAMPION.station_shares[h],
                                       rtol=0, atol=1e-15)
            self.assertGreater(self.fitted["complete"][h]["n"], self.fitted["window"][h]["n"])

    def test_replay_matches_predictor_with_different_expert_probabilities(self):
        model = replay.release.predictor
        grid, coast = v7_inputs()
        reference = v7_model()
        grid["station_radar_30"] = .23
        baseline = reference.predict(grid, coast, 1830)

        def mass(result):
            x, y = result["coast_cell"]
            bars = []
            for row in result["leads"]:
                p = row["wet_probability"][y][x]
                shares = row["wet_shares"]
                local = shares if model.distribution(shares) else shares[y][x]
                bars.append([1 - p, *(p * q for q in local)])
            return np.array([bars])

        station = np.array([[lead["wet_probability"] for lead in coast["leads"]]])
        station *= [1, 1 - model.REGIONAL_WEIGHT_30, 1 - model.REGIONAL_WEIGHT_60]
        bars, native, params = replay.forecasts(mass(baseline), station, self.fitted)
        self.assertEqual(json.loads(json.dumps(params)), self.stored["half_shares"])
        candidate = replay.candidate_predictor(params)
        updated = candidate.predict(grid, coast, 1830)
        self.assertEqual(updated["model"], "station76_half")
        np.testing.assert_allclose(mass(updated), native["half"], atol=1e-15, rtol=0)
        np.testing.assert_allclose(bars["half"], (bars["total_center"] + bars["total_complete"]) / 2)
        self.assertEqual(baseline["intermediate"], updated["intermediate"])
        self.assertEqual(baseline["leads"][0], updated["leads"][0])
        for old, new in zip(baseline["leads"], updated["leads"], strict=True):
            self.assertEqual(old["wet_probability"], new["wet_probability"])
        self.assertEqual(reference.predict(grid, coast, 1830), baseline)
        self.assertEqual(candidate.predict(grid, None, 1830)["leads"], grid["leads"])
        for p in bars.values():
            np.testing.assert_array_equal(p[:, :, 0], native["total_center"][:, :, 0])
            np.testing.assert_array_equal(p[:, 0], bars["total_center"][:, 0])
            np.testing.assert_allclose(p.sum(2), 1, atol=1e-15, rtol=0)

    def test_missing_or_invalid_candidate_rejected(self):
        for params in ({}, {h: [1] * 4 for h in replay.FUTURE}):
            with self.assertRaises(ValueError):
                replay.candidate_predictor(params)
