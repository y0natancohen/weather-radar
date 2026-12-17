import gzip
import io
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import export_native
import numpy as np
import receipt_calibration as cal
import replay_scans
import weather_gps


class ReceiptTests(unittest.TestCase):
    def test_ledger_export_uses_host_gzip_and_respects_cutoff(self):
        with TemporaryDirectory() as home:
            path = (
                Path(home)
                / ".local/share/weather-radar-mobile/data/sources/sources.sqlite3"
            )
            path.parent.mkdir(parents=True)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute(
                    "CREATE TABLE revision(id INTEGER PRIMARY KEY, source, key, observed, received, value)"
                )
                db.executemany(
                    "INSERT INTO revision VALUES(?,?,?,?,?,?)",
                    [
                        (2, "coast_minute", "299", 1797486900, 1797488100, "0.1"),
                        (1, "coast_minute", "299", 1797486900, 1797488100, "0.0"),
                        (3, "coast_minute", "299", 1797486900, 1797488101, "0.5"),
                        (4, "other", "private", 1797486900, 1797488100, "1"),
                    ],
                )
            output = io.BytesIO()
            with (
                patch.object(Path, "home", return_value=Path(home)),
                patch.object(export_native.sys, "stdout") as stdout,
                patch.object(
                    gzip,
                    "compress",
                    side_effect=AssertionError("Use Python 3.6 gzip stream"),
                ),
            ):
                stdout.buffer = output
                export_native.export()
            data = output.getvalue()
            self.assertEqual(data[4:8], bytes(4))
            self.assertEqual(
                json.loads(gzip.decompress(data)),
                [
                    ["coast_minute", "299", 1797486900, 1797488100, 0.0],
                    ["coast_minute", "299", 1797486900, 1797488100, 0.1],
                ],
            )

    def test_radar_revisions_at_issue(self):
        issue = 1800000000
        rows = {
            str(issue - age * 60): [
                (issue - 1, "early"),
                (issue, "same"),
                (issue, "last"),
                (issue + 1, "late"),
            ]
            for age in (10, 15, 20, 25, 30)
        }
        self.assertEqual(replay_scans.quartet(rows, issue), [(issue, "last")] * 4)
        del rows[str(issue - 600)]
        self.assertIsNone(replay_scans.quartet(rows, issue))
        self.assertEqual(replay_scans.quartet(rows, issue, 1), [(issue, "last")] * 4)

    def test_only_delivered_revisions_and_complete_coast(self):
        issue = 1800000000
        rows = [
            ["coast_minute", "299", issue - i * 60, issue - 1, 0.0]
            for i in range(25, 85)
        ]
        rows.extend(
            [
                ["coast_minute", "299", issue - 25 * 60, issue, 0.1],
                ["coast_minute", "299", issue - 25 * 60, issue + 1, 1.5],
            ]
        )
        gen = cal.revisions(rows, [issue, issue + 1])
        packet, age = cal.packet(next(gen), issue)
        self.assertEqual(age, 25)
        self.assertEqual(packet["coast_mm"][-1], 0.1)
        self.assertEqual(weather_gps._site_history("coast", {}, packet, 0)[2], 25)
        sources = next(gen)
        self.assertEqual(sources["coast_minute"]["299", issue - 25 * 60], 1.5)
        del sources["coast_minute"]["299", issue - 40 * 60]
        self.assertIsNone(cal.packet(sources, issue)[1])

    def test_missing_rain_code(self):
        issue = 1800000000
        obs = {
            "provider_receipt": cal.utc(issue - 900),
            "raw": "METAR LLBG NOSIG CAVOK",
            "rain": None,
            "relh": 76,
            "vsby": 6,
            "sknt": 5,
        }
        source = {("LLBG", issue - 1200): obs}
        self.assertEqual(cal.airport(source, issue), (None, None))
        obs["raw"] = "METAR LLBG CAVOK NOSIG"
        self.assertEqual(cal.airport(source, issue)[0][-1], 0)
        obs["provider_receipt"] = cal.utc(issue + 1)
        with self.assertRaises(ValueError):
            cal.airport(source, issue)

    def test_four_field_projection(self):
        issue = 1800000000
        fields = {
            "precipitation": 1,
            "relative_humidity_2m": 80,
            "wind_speed_10m": 10,
            "cape": 50,
        }
        entry = {"model": "gfs_seamless", "previous_day": 1, "fields": fields}
        gfs = {
            (site, issue + offset): entry
            for site in ("onshore", "offshore")
            for offset in (0, 3600)
        }
        packet = {"station_records": [], "airport": None, "airport_observed_utc": None}
        aux = cal.four_field_weather(
            packet, {"gfs": gfs}, issue, np.zeros((4, 2)), "coast"
        )
        np.testing.assert_array_equal(aux[0, -8:], [1, 80, 10, 50, 0, 1, 0, 1])
        entry["previous_day"] = 0
        with self.assertRaises(ValueError):
            cal.four_field_weather(
                packet, {"gfs": gfs}, issue, np.zeros((4, 2)), "coast"
            )


class CalibrationTests(unittest.TestCase):
    def test_missing_source_neutralization(self):
        names = [
            "gfs_available",
            "gfs_rain",
            "metar_available",
            "gauge_coverage",
            "gauge_humidity_available",
            "gauge_wind_available",
        ]
        x = np.ones((1, 4, len(names)))
        x[0, 0, :2] = 0
        out = cal.neutral_inputs(np.full_like(x, 3.0), x, names)
        self.assertEqual(out[0, 0, 0], 0)
        self.assertEqual(out[0, 0, 1], 3)
        np.testing.assert_array_equal(out[:, 1:], x[:, 1:])

    def test_holdout_labels_do_not_change_calibration(self):
        p = np.array([[0.2] * 4, [0.6] * 4, [0.3] * 4, [0.9] * 4])
        y = np.array([[0] * 4, [1] * 4, [1] * 4, [0] * 4])
        fit = np.arange(4) < 2
        before = cal.rescale(p, y, fit, ~fit)
        y[~fit] = 0
        after = cal.rescale(p, y, fit, ~fit)
        for key in before:
            self.assertEqual(before[key]["coefficients"], after[key]["coefficients"])
        with self.assertRaises(ValueError):
            cal.rescale(p, y, fit, fit)
        with self.assertRaises(ValueError):
            cal.probability_fit(p, np.zeros_like(y))
