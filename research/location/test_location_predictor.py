import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import location_predictor as lp
import numpy as np


def forecasts(model, features):
    if features.shape != (3844, 4, len(model["names"])):
        raise AssertionError("Unexpected feature shape")
    q = (np.arange(len(features))[:, None] % lp.WIDTH + np.arange(4)) / 128
    q += 0.125
    return np.concatenate(
        [(1 - q)[..., None], q[..., None] * np.array([0.125, 0.25, 0.25, 0.375])], axis=-1
    )


class LocationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        slot = datetime(2024, 2, 5, 16, 50, tzinfo=UTC)
        cls.issue = int(slot.timestamp())
        scans = lp.radar.grid.live.frame_schedule(slot)
        frames = {}
        folder = lp.radar.ROOT / "research/32-maximum/backfill-cache"
        for _, name in scans:
            filename = Path(name).name.removeprefix("IMSRadar4GIS_").replace("_0.png", ".png")
            frames[name] = lp.radar.grid.live.image_fields(folder / filename)
        packet = {
            "issue_utc": slot.isoformat(),
            "radar_observed_utc": [t.isoformat() for t, _ in scans],
            "radar": list(frames),
            "coast_mm": [0.0] * 60,
            "station_records": [],
            "airport": None,
            "airport_observed_utc": None,
            "gfs": None,
        }
        cls.inputs = {
            "issue_time": cls.issue,
            "published_at": cls.issue + 1,
            "snapshot": packet,
            "frames": frames,
        }
        cls.model = {
            "model": lp.gps_model.MODEL,
            "thresholds": [0.34375, 0.5, 0.25, 0.25],
            "names": [*lp.radar.NAMES, *lp.weather.NAMES],
            "benchmark": lp.radar.CONTENT_SHA256,
            "target_id": lp.gps_model.TARGET,
        }
        cls.candidate = lp.LocationPredictor(cls.model)

    def test_wet_threshold_tie_and_gps_without_station_override(self):
        now = self.issue + 2
        with (
            patch.object(lp.gps_model, "predict", forecasts),
            patch.object(Path, "read_bytes", side_effect=AssertionError),
        ):
            result = self.candidate.predict(self.inputs, None, now)
            self.assertEqual(result, self.candidate.predict(self.inputs, {"bad": True}, now))
        self.assertIsNone(result["coast_cell"])
        rows = self.candidate.lookup(result, *lp.weather.SITES["coast"], now)
        self.assertEqual([r["rain_signal"] for r in rows], [True, False, True, True])
        self.assertEqual(rows[0]["rain_threshold"], 1 - rows[0]["probabilities"][0])
        other = self.candidate.lookup(result, *lp.weather.SITES["kfar"], now)
        self.assertNotEqual(rows[0]["probabilities"], other[0]["probabilities"])
        stale = self.candidate.lookup(result, *lp.weather.SITES["coast"], self.issue + 361)
        self.assertNotIn("rain_signal", stale[0])
        for lat, lon, stamp in [
            (31.9, 34.2, now),
            (50, 30, now),
            (32.058, 34.7588, self.issue + 1800),
        ]:
            with self.assertRaises(ValueError):
                self.candidate.lookup(result, lat, lon, stamp)
        shared = dict(result["leads"][0], wet_shares=[0.25] * 4)
        for bad in (
            {"model": "wrong"},
            {"grid": dict(result["grid"], x0=lp.X0 + 1)},
            {"leads": [shared, *result["leads"][1:]]},
        ):
            with self.assertRaises(ValueError):
                self.candidate.lookup(result | bad, 32.058, 34.7588, now)

    def test_lookup_at_corner_pixel_centers(self):
        now = self.issue + 1
        with patch.object(lp.gps_model, "predict", forecasts):
            result = self.candidate.predict(self.inputs, None, now)
        bounds = lp.BOUNDS
        top, bottom = np.arcsinh(np.tan(np.deg2rad([bounds["north"], bounds["south"]])))
        for x in (0, lp.WIDTH - 1):
            for y in (0, lp.WIDTH - 1):
                lon = (
                    bounds["west"]
                    + (bounds["east"] - bounds["west"]) * (lp.X0 + x + 0.5) / bounds["image_size"]
                )
                mercator = top - (top - bottom) * (lp.Y0 + y + 0.5) / bounds["image_size"]
                lat = np.rad2deg(np.arctan(np.sinh(mercator)))
                self.assertEqual(lp.radar_cell(lat, lon), (lp.X0 + x, lp.Y0 + y))
                rows = self.candidate.lookup(result, lat, lon, now)
                self.assertEqual(
                    rows[0]["probabilities"][0], 1 - result["leads"][0]["wet_probability"][y][x]
                )

    def test_reject_wrong_revision_schema_and_cutoffs(self):
        for change in (
            {"model": lp.CONFIG["model"]},
            {"names": self.model["names"][::-1]},
            {"thresholds": [0.2] * 3},
            {"thresholds": [float("nan")] * 4},
        ):
            with self.assertRaises(ValueError):
                lp.LocationPredictor(self.model | change)

    def test_clock_and_frame_validation(self):
        for now in (self.issue, self.issue + 300):
            with self.assertRaises(ValueError):
                self.candidate.predict(self.inputs, None, now)
        packet = self.inputs["snapshot"]
        for change in (
            {"radar_observed_utc": packet["radar_observed_utc"][::-1]},
            {"issue_utc": "2024-02-05T16:50:00"},
        ):
            with self.assertRaises(ValueError):
                self.candidate.predict(
                    dict(self.inputs, snapshot=packet | change), None, self.issue + 2
                )
        with self.assertRaises(KeyError):
            self.candidate.predict(dict(self.inputs, frames={}), None, self.issue + 2)

    def test_reject_nonfinite_and_unnormalized_classes(self):
        for value in (np.nan, -1.0, 0.0, 0.3):
            with self.assertRaises(ValueError):
                lp.compile_leads(np.full((3844, 4, 5), value), self.issue)


if __name__ == "__main__":
    unittest.main()
