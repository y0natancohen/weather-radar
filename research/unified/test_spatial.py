from __future__ import annotations

import unittest

import spatial


class StationTransfer(unittest.TestCase):
    def test_station_identity_and_conflicting_minutes_are_rejected(self):
        row = {
            "sid": "212",
            "sname": "Bet Dagan_1m",
            "orig_winter_date": "2026-12-01T00:00:00+02:00",
            "Rain_1_min": 0.1,
        }
        readings = {}
        spatial.add_reading(readings, row)
        spatial.add_reading(readings, row)
        self.assertEqual(len(readings), 1)
        for change in [
            {"Rain_1_min": 0},
            {"sid": "299"},
            {"Rain_1_min": -1},
            {"orig_winter_date": "2026-12-01T00:00:00"},
        ]:
            with self.assertRaises(ValueError):
                spatial.add_reading(readings, dict(row, **change))

    def test_an_absent_minute_removes_the_target_from_every_arm(self):
        readings = {t: 0.0 for t in range(13, 18)}
        readings[16] = 0.2
        self.assertEqual(spatial.targets([(0, 15), (0, 30)], readings), {(0, 15): 2})
        del readings[13]
        self.assertEqual(spatial.targets([(0, 15)], readings), {})

    def test_station_weight_decays_and_zero_distance_recovers_coast(self):
        self.assertEqual(spatial.weights(0)["distance"], 1)
        self.assertGreater(
            spatial.weights(1)["distance"], spatial.weights(8)["distance"]
        )

    def test_no_dry_cases_is_distinct_from_perfect_dry_score(self):
        result = spatial.metrics([(4, 0.2, [0, 0, 0, 1])])
        self.assertIsNone(result["dry_brier"])
        self.assertAlmostEqual(result["wet_brier"], 0.64)
        self.assertAlmostEqual(result["rps"], 0.64)
