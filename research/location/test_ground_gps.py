import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import ground_gps as truth
import numpy as np


class GroundGPSTest(unittest.TestCase):
    def test_complete_and_incomplete_minutes_at_midnight(self):
        t = truth.utc_minute("2026-12-03T00:00:00+02:00")
        self.assertEqual(t, truth.utc_minute("2026-12-02T22:00:00Z"))
        data = {t + k + h: 0.0 for k in truth.OFFSETS for h in truth.HORIZONS}
        data[t - 2] = 0.2
        data[t + 62] = 0.7
        del data[t + 32]
        y, storm = truth.aligned([t], data, {t - 2: t - 2, t + 62: t + 62})
        np.testing.assert_array_equal(y, [[2, 0, -1, 4]])
        np.testing.assert_array_equal(storm, [[60 * (t - 2), 0, -1, 60 * (t + 62)]])
        for invalid in ("2026-12-03T00:00:00", "2026-12-03T00:00:01Z"):
            with self.assertRaises(ValueError):
                truth.utc_minute(invalid)

    def test_sparse_and_invalid_station_packets(self):
        row = {
            "sid": "212",
            "sname": "Bet Dagan_1m",
            "orig_winter_date": "2026-11-29T18:23:00+02:00",
            "Rain_1_min": 0.1,
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "packet.json"

            def read(*rows):
                path.write_text(json.dumps({"data": {"records": rows}}))
                return truth.dagan_minutes([(path, "202611290000", "202611300000")])[0]

            t = truth.utc_minute(row["orig_winter_date"])
            self.assertEqual(read(row, row), {t: 0.1})
            self.assertEqual(read(dict(row, Rain_1_min=None)), {})
            self.assertEqual(read(dict(row, Rain_1_min=0)), {t: 0})
            for bad in (
                {"sname": "Other"},
                {"sid": "299"},
                {"orig_winter_date": "2026-11-29T18:23:00"},
                {"orig_winter_date": "2026-11-30T18:23:00+02:00"},
                {"Rain_1_min": -1},
                {"Rain_1_min": True},
                {"Rain_1_min": "nan"},
                {"Rain_1_min": 0},
                {"Rain_1_min": None},
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    read(row, dict(row, **bad))

    def test_ims_winter_wall_time(self):
        row = {"orig_winter_date": "2025-10-09T07:01:00+03:00"}
        self.assertEqual(
            truth.winter_clock(row)["orig_winter_date"], "2025-10-09T07:01:00+02:00"
        )

    def test_incomplete_coast_is_never_dry(self):
        expected = np.array([[0, 1, 1]])
        truth.verify_coast(np.array([[-1, 0, 1, 4]]), expected)
        for invalid in ([-1, -1, 1, 4], [0, 0, 0, 4]):
            with self.assertRaises(ValueError):
                truth.verify_coast(np.array([invalid]), expected)
