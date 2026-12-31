import unittest

import numpy as np
from dec29 import (
    START,
    STOP,
    archive_rows,
    blend,
    distinct_targets,
    eligible_rows,
    rescale,
    target_rows,
)


class CoastTest(unittest.TestCase):
    def test_same_issue_motion_changes_only_matched_future_wet_mass(self):
        wet = np.full((2, 4), 0.4)
        corrected = blend(wet, np.full((2, 3), 0.8), np.array([True, False]))
        np.testing.assert_array_equal(corrected[0], [0.4, 0.5, 0.5, 0.5])
        np.testing.assert_array_equal(corrected[1], wet[1])
        bars = np.tile([0.6, 0.04, 0.08, 0.12, 0.16], (2, 4, 1))
        actual = rescale(bars, wet, corrected)
        np.testing.assert_array_equal(actual[:, 0], bars[:, 0])
        np.testing.assert_allclose(actual[0, 3], [0.5, 0.05, 0.10, 0.15, 0.20])
        np.testing.assert_allclose(actual.sum(2), 1)
        with self.assertRaises(ValueError):
            blend(wet, np.full((2, 3), np.nan), slice(None))

    def test_fit_excludes_late_unmatched_and_day_boundaries(self):
        day = {
            "issue": np.array([START - 300, START, START + 300, START + 600, STOP - 3900, STOP - 3600]),
            "matched": np.array([True, True, True, False, True, True]),
            "timing": np.array(["on_time", "on_time", "late", "on_time", "on_time", "on_time"]),
        }
        np.testing.assert_array_equal(eligible_rows(day), [False, True, False, False, True, False])

    def test_distinct_windows_ignore_now_and_deduplicate_leads(self):
        rows = [
            {
                "status": "matched",
                "radar": "on_time",
                "lead": h,
                "target_local": t,
                "observed": int(t == "rain"),
                "archived": 1,
                "current": 1,
                "registered": 1,
                "expanded": 1,
                "cutoff_only": 1,
            }
            for t, h in [("rain", 15), ("rain", 60), ("dry", 30), ("other", 0)]
        ]
        rows[2]["radar"] = "late"
        result = distinct_targets(rows)
        self.assertEqual(result["all"]["expanded"], {"hits": 1, "false_alarms": 1})
        self.assertEqual(result["on_time"]["expanded"], {"hits": 1, "false_alarms": 0})

    def test_archive_rejects_duplicate_late_unknown_or_assigned_keys(self):
        row = {
            "issue": START,
            "published": START + 5,
            "model": "tel_aviv_unified_v6",
            "matched": True,
            "wet": [0.2] * 4,
        }
        history = {
            "issue": np.array([START]),
            "matched_split": np.array([0]),
            "y": np.zeros((1, 4)),
            "timing": np.array(["late"]),
        }
        for rows in ([row, row], [dict(row, published=START + 300)], [dict(row, issue=START - 300)]):
            with self.assertRaises(ValueError):
                archive_rows(history, rows)
        history["matched_split"][0] = 2
        with self.assertRaises(ValueError):
            archive_rows(history, [row])

    def test_midnight_uses_previous_day_issue_and_missing_rows_are_unknown(self):
        history = {"gauge_start": START - 120, "gauge_tick": np.zeros(1445)}
        history["gauge_tick"][2] = 1
        row = {
            "issue": START - 900,
            "published": START - 880,
            "matched": True,
            "model": "tel_aviv_unified_v6",
            "wet": [0.3, 0.5748598579926606, 0.4, 0.2],
        }
        day = archive_rows(
            {
                "issue": np.array([START - 900]),
                "matched_split": np.array([0]),
                "y": np.array([[0, 1, 0, 0]]),
                "timing": np.array(["on_time"]),
            },
            [row],
        )
        day["corrected"] = day["wet"].copy()
        cuts = {k: [0.5] * 3 for k in ("registered", "expanded", "cutoff_only")}
        rows = list(target_rows(history, day, cuts))
        self.assertEqual(len(rows), 4 * 288)
        self.assertEqual(rows[1]["target_local"], "2026-12-29T00:00:00+02:00")
        self.assertEqual(rows[1]["archived"], 1)
        self.assertEqual(rows[0]["status"], "missing")
        self.assertNotIn("wet", rows[0])
        history["gauge_tick"][0] = -1
        with self.assertRaises(ValueError):
            list(target_rows(history, day, cuts))


class PredictorTest(unittest.TestCase):
    def test_private_motion_updates_only_the_matched_timeline(self):
        from copy import deepcopy

        import predictor
        from candidate84 import BASELINE
        from test_predictor import inputs

        grid, coast = inputs()
        candidate = predictor.CHAMPION
        prior = {k: v for k, v in grid.items() if k != "coast_motion"}
        old = BASELINE.predict(prior, coast, 1850)
        motion = [0.1, 0.2, 0.3]
        grid["coast_motion"] = motion
        before = deepcopy(grid)
        new = candidate.predict(grid, coast, 1850)
        self.assertNotIn("coast_motion", new)
        self.assertEqual(grid, before)
        self.assertEqual(old["leads"][0], new["leads"][0])
        for i in range(1, 4):
            original = old["leads"][i]
            line = original["wet_probability"][1]
            line[1] = 0.75 * line[1] + 0.25 * motion[i - 1]
            self.assertEqual(new["leads"][i], original)
        self.assertEqual(new["intermediate"], predictor.timeline(old["leads"], grid["motion"]))
        for packet in (None, inputs(1500)[1]):
            fallback = candidate.predict(grid, packet, 1850)
            self.assertIsNone(fallback["coast_cell"])
            self.assertEqual(
                fallback["leads"], BASELINE.predict(prior, packet, 1850)["leads"]
            )
        with self.assertRaises(ValueError):
            candidate.predict(dict(grid, coast_motion=[0, -1, 0]), coast, 1850)


class CaptureTest(unittest.TestCase):
    def test_capture_keeps_only_coast_and_checks_issue_and_scan(self):
        import json
        import sqlite3
        import zlib

        from capture import extract

        row = {
            "grid": {"width": 2, "height": 1, "x0": 460, "y0": 463},
            "issue_time": START,
            "published_at": START + 60,
            "model": "tel_aviv_unified_v7",
            "scan_time": START - 600,
            "coast_cell": None,
            "leads": [
                {"target_time": START + 60 * h, "wet_probability": [[0.1, 0.8]]} for h in (0, 15, 30, 60)
            ],
        }
        for shift in (0, 300):
            with sqlite3.connect(":memory:") as db:
                db.execute("CREATE TABLE issue(product, issued, payload)")
                payload = zlib.compress(json.dumps(dict(row, scan_time=START - 600 + shift)).encode())
                db.execute("INSERT INTO issue VALUES(?,?,?)", ("production_champion", START, payload))
                if shift:
                    with self.assertRaises(ValueError):
                        list(extract(db))
                else:
                    (record,) = extract(db)
                    self.assertEqual(record["wet"], [0.8] * 4)
                    self.assertNotIn("grid", record)
                    self.assertFalse(record["matched"])
