import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from build import (
    CUTOFF,
    RESUME,
    dry_break,
    split_for,
    target_label,
    wet_episodes,
    write_rows,
)
from retrain_data import add_training_targets
from run_output import run_output
from score import LEADS, VERSION, Benchmark, brier, checksum, compare, content_digest
from rain_target import TARGET
from sensor_archive import minute, rain_amount


class BenchmarkTest(unittest.TestCase):
    def test_verdict_and_key_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            columns = ("issue_utc", "lead_min", "p_rain")
            keys = [("2026-12-03T03:00:00Z", h) for h in LEADS]
            write_rows(
                root / "eval.csv.gz",
                ("issue_utc", "lead_min", "snapshot", "rain"),
                [(*k, "one.json", 1) for k in keys],
            )
            base = root / "incumbent.csv.gz"
            write_rows(base, columns, [(*k, 0.5) for k in keys])
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "version": VERSION, "target_id": TARGET,
                        "sha256": {
                            name: checksum(root / name)
                            for name in ("eval.csv.gz", "incumbent.csv.gz")
                        },
                    }
                )
            )
            manifest = json.loads((root / "manifest.json").read_text())
            with self.assertRaisesRegex(ValueError, "frozen"):
                Benchmark(root)
            self.enterContext(patch("score.CONTENT_SHA256", content_digest(manifest)))
            self.assertTrue(compare(root, base).startswith("NOT BETTER"))
            candidate = root / "candidate.csv.gz"
            rows = [(*k, 1) for k in keys]
            write_rows(candidate, columns, rows)
            self.assertTrue(compare(root, candidate).startswith("BETTER"))
            for invalid in [
                rows[:-1],
                rows + [rows[0]],
                rows + [(keys[0][0], 20, 0.5)],
                rows[:-1] + [(*keys[-1], float("nan"))],
                rows[:-1] + [(*keys[-1], 1.001)],
            ]:
                with self.subTest(invalid=invalid):
                    write_rows(candidate, columns, invalid)
                    with self.assertRaises(ValueError):
                        compare(root, candidate)

    def test_frozen_content_and_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "eval.csv.gz"
            index = root / "manifest.json"
            data.write_bytes(b"original")
            meta = {"version": VERSION, "target_id": TARGET, "sha256": {data.name: checksum(data)}}
            with patch("score.CONTENT_SHA256", content_digest(meta)):
                index.write_text(json.dumps(dict(meta, repository_commit="new")))
                self.assertEqual(Benchmark(root).verified(data.name), data)
                for target in ("exact-minute", "peak-ten", None):
                    index.write_text(json.dumps(dict(meta, target_id=target)))
                    with self.assertRaisesRegex(ValueError, "five-minute"):
                        Benchmark(root)
                index.write_text(json.dumps(meta))
                data.write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "changed"):
                    Benchmark(root).verified(data.name)
                index.write_text(json.dumps(dict(meta, version="other")))
                with self.assertRaisesRegex(ValueError, "frozen"):
                    Benchmark(root)
                meta["sha256"][data.name] = checksum(data)
                index.write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, "frozen"):
                    Benchmark(root)

    def test_failed_and_conflicting_runs_preserve_previous_results(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "comparison"
            for _ in range(2):
                with run_output(output) as staging:
                    (staging / "model").write_bytes(b"original")
            with (
                self.assertRaisesRegex(ValueError, "injected"),
                run_output(output) as staging,
            ):
                (staging / "model").write_bytes(b"partial")
                raise ValueError("injected scoring failure")
            with (
                self.assertRaisesRegex(ValueError, "differs"),
                run_output(output) as staging,
            ):
                (staging / "model").write_bytes(b"new fit")
            self.assertEqual((output / "model").read_bytes(), b"original")

    def test_utc_offsets_and_valid_gauge_amounts(self):
        expected = minute("2026-12-14T00:00Z")
        self.assertEqual(minute("2026-12-14T02:00+02:00"), expected)
        self.assertEqual(minute("2026-12-14T00:00"), expected)
        self.assertEqual(rain_amount(0), 0)
        self.assertEqual(rain_amount(0.1), 0.1)
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "gauge"):
                target_label(dict.fromkeys(range(11, 21), value), 0, 15)

    def test_archived_station_targets_preserve_missing_and_reject_invalid_readings(
        self,
    ):
        import panel
        from sensor_archive import lc

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stations.npz"
            sites = len(lc.SITES)
            rain = np.zeros((4, sites))
            row = {
                "t": np.array([panel.CLOCK[1] - 15]),
                "h": np.array([15]),
                "y": [0],
                "station_y": np.full((1, sites), np.nan),
                "echo_y": np.full((1, sites), np.nan),
            }

            def save(value):
                rain[2, 1] = value
                np.savez(
                    path,
                    names=list(lc.SITES),
                    steps=[5] * sites,
                    rain=rain,
                    radar=np.zeros((4, sites, 2)),
                )

            save(np.nan)
            add_training_targets(row, path)
            self.assertTrue(np.isnan(row["station_y"][0, 1]))
            for value in (-1.0, np.inf):
                save(value)
                with self.assertRaisesRegex(ValueError, "gauge"):
                    add_training_targets(row, path)
            save(0.2)
            add_training_targets(row, path)
            self.assertEqual(row["station_y"][0, 1], 1)

    def test_equal_lead_weights(self):
        truth = {("a", 15): 0, ("b", 15): 0, ("a", 30): 0, ("a", 60): 0}
        forecast = {k: int(k[1] == 15) for k in truth}
        self.assertEqual(brier(truth, forecast), 1 / 3)

    def test_full_windows_and_gap(self):
        self.assertEqual(split_for(CUTOFF - 66), "train")
        self.assertIsNone(split_for(CUTOFF - 65))
        self.assertIsNone(split_for(RESUME))
        self.assertEqual(split_for(CUTOFF + 1800), "eval")
        self.assertEqual(
            dry_break({i: 0 for i in range(1440)}, 0, 1440)[0], "1970-01-01T00:00:00Z"
        )
        for gap in (1, None):
            with self.assertRaises(ValueError):
                dry_break(dict.fromkeys(range(1440), gap), 0, 1440)
        with self.assertRaises(KeyError):
            target_label({11: 1}, 0, 15)

    def test_only_complete_centered_five_minutes_count(self):
        for lead in LEADS:
            for offset in range(-5, 6):
                readings = dict.fromkeys(range(lead-5, lead+6), 0)
                readings[lead+offset] = .1
                self.assertEqual(target_label(readings, 0, lead), int(abs(offset) <= 2))
            for missing in range(lead-2, lead+3):
                readings = dict.fromkeys(range(lead-2, lead+3), .1)
                del readings[missing]
                with self.assertRaises(KeyError):
                    target_label(readings, 0, lead)

    def test_episode_membership(self):
        r = dict.fromkeys(range(1000), 0)
        for m in (1, 6, 370, 380):
            r[m] = 1
        del r[375]
        self.assertEqual(wet_episodes(r), {1: 1, 6: 1, 370: 370, 380: 380})


if __name__ == "__main__":
    unittest.main()
