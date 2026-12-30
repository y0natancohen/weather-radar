import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import history
import numpy as np
from coverage_report import scope
from coast_data import matched_rows
from history import gauge_bank, reconstruct, timing, truth, validate_stamps
from project47 import quartets, seconds


class HistoryTests(unittest.TestCase):
    def test_external_gauge_directory_and_conflicting_sources(self):
        with tempfile.TemporaryDirectory() as outside:
            root = Path(outside)
            history = root / "archive.csv.gz"
            with gzip.open(history, "wt") as f:
                f.write("target,mm\n1970-01-01T00:00:00+00:00,0\n")
            minutes = root / "minutes"
            minutes.mkdir()
            record = {
                "sid": "299",
                "Rain_1_min": 0.2,
                "orig_winter_date": "1970-01-01T02:01:00+02:00",
            }
            with gzip.open(
                minutes / "minute-197001010200-197001010205.json.gz", "wt"
            ) as f:
                json.dump({"data": {"records": [record]}}, f)
            forward = root / "forward.json"
            forward.write_text("[[60,0.2]]")
            ledger = {"coast_minute": [[180, 200, 0.1]]}
            with patch("history.checked", return_value=history):
                bank = gauge_bank(root, ledger, forward)
                np.testing.assert_array_equal(bank["gauge_tick"], [0, 2, -1, 1])
                np.testing.assert_array_equal(bank["gauge_origin"], [1, 10, 0, 4])
                np.testing.assert_array_equal(bank["gauge_received"], [-1, -1, -1, 200])
                forward.write_text("[[60,0.3]]")
                with self.assertRaisesRegex(ValueError, "Conflicting gauge"):
                    gauge_bank(root, ledger, forward)

    def test_timestamp_guards(self):
        for values in (
            [300, 300],
            [600, 300],
            np.array([600, 300], dtype=np.uint64),
            [301],
            [300.5],
            [[300]],
        ):
            with self.assertRaises(ValueError):
                validate_stamps(np.array(values), 300)
        self.assertEqual(seconds("202612090000"), 1796767200)
        with self.assertRaises(ValueError):
            seconds("202610250130")

    def test_cache_record_width(self):
        row = np.arange(47, dtype="<f8")
        np.testing.assert_array_equal(history.decode_features(row.tobytes()), row)
        for n in (1, 46, 48):
            with self.subTest(width=n), self.assertRaises(ValueError):
                history.decode_features(np.full(n, 0.5, dtype="<f8").tobytes())

    def test_bank_rejects_invalid_features(self):
        scan = (history.radar.digest(b"scan"), b"scan", None, "archive")
        bank = history.scan_bank({t: scan for t in range(0, 1200, 300)})
        bank.update(
            leads=history.ANCHORS,
            ages_seconds=history.AGES,
            target_id=np.array(history.RATE_TARGET),
            issue=np.array([1500]),
            gauge_start=0,
            gauge_tick=np.zeros(100, dtype=int),
            timing=np.array(["archive"]),
            x=np.zeros((1, 47)),
        )
        bank.update(truth(bank, bank["issue"]))
        history.check_bank(bank)
        for x in (np.full((1, 47), np.nan), np.zeros((1, 1)), np.zeros(47)):
            with (
                self.subTest(shape=x.shape),
                self.assertRaisesRegex(ValueError, "features"),
            ):
                history.check_bank({**bank, "x": x})

    def test_matching_retains_provenance_and_excludes_new_rows(self):
        bank = {
            "issue": np.arange(300, 1501, 300),
            "matched_split": np.array([0, 1, 0, 2, 0], np.int8),
            "x": np.arange(5 * 47).reshape(5, 47),
            "ticks": np.arange(5 * 65, dtype=np.int16).reshape(5, 65),
            "matched_group": np.array([1, 3]),
            "matched_mass": np.arange(130).reshape(2, 13, 5),
        }
        matched = reconstruct(bank, "matched")
        np.testing.assert_array_equal(matched["issue"], [600, 1200])
        np.testing.assert_array_equal(matched["split"], [1, 2])
        for k in ("x", "ticks"):
            np.testing.assert_array_equal(matched[k], bank[k][[1, 3]])
        for k in ("mass", "group"):
            np.testing.assert_array_equal(matched[k], bank["matched_" + k])
        self.assertEqual(matched["ticks"].dtype, np.dtype("int64"))

    def test_history_reader_checks_identity_before_extracting_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.npz"
            np.savez(
                path,
                issue=np.arange(300, 1201, 300),
                matched_split=np.array([0, 1, 2, 0]),
                x=np.zeros((4, 47)),
                ticks=np.zeros((4, 65)),
                matched_group=np.array([7, 8]),
                matched_mass=np.zeros((2, 13, 5)),
            )
            coverage = path.with_suffix(".json")
            coverage.write_text(json.dumps({"sha256": history.checksum(path)}))
            with patch("coast_data.COVERAGE", coverage):
                np.testing.assert_array_equal(matched_rows(path)["issue"], [600, 900])
                with path.open("ab") as file:
                    file.write(b"unexpected revision")
                with self.assertRaisesRegex(ValueError, "history digest"):
                    matched_rows(path)

    def test_report_uses_one_matched_mask_and_deduplicates_provenance(self):
        bank = {
            "issue": np.arange(300, 1801, 300),
            "matched_split": np.array([0, 1, 0, 0, 2, 0]),
            "regional_index": np.array([0, 1, 4]),
            "coast_index": np.array([1, 2]),
            "coast_test": np.array([True, False]),
            "y": np.zeros((6, 4), int),
            "scan_time": np.array([1200]),
            "timing": np.array(["archive"] * 6),
            **{f"regional_{name}": np.zeros((3, 3), bool)
               for name in ("train", "validation", "test")},
        }
        masks = scope(bank)
        np.testing.assert_array_equal(np.flatnonzero(masks["Matched"]), [1, 4])
        np.testing.assert_array_equal(np.flatnonzero(masks["Original issues"]), [0, 1, 2, 4])
        np.testing.assert_array_equal(np.flatnonzero(masks["Longest gap in matches"]), [2, 3])
        np.testing.assert_array_equal(np.flatnonzero(masks["After last match"]), [5])
        bank["matched_split"][4] = 1
        for key, mask in scope(bank).items():
            np.testing.assert_array_equal(mask, masks[key])

    def test_coverage_totals(self):
        report = json.loads(Path(__file__).with_name("coverage.json").read_bytes())
        counts = report["cohorts"]
        self.assertEqual(counts["All issues"]["issues"], 21515)
        self.assertEqual(counts["Complete issues"]["issues"], 21443)
        matched = counts["Matched"]
        self.assertEqual(matched["issues"], 1217)
        self.assertEqual(matched["complete"], 1217)
        self.assertEqual((matched["heavy"], matched["heavy_targets"]), (138, 67))
        self.assertEqual((matched["bursts"], matched["burst_targets"]), (69, 36))
        for key in ("issues", "complete", "missing", "heavy", "bursts"):
            self.assertEqual(
                counts["Original issues"][key] + counts["Added issues"][key],
                counts["All issues"][key],
            )
        for row in counts.values():
            self.assertEqual(sum(row["classes"]) + row["missing"], 4 * row["issues"])
            self.assertEqual(sum(row["timing"].values()), row["issues"])
            np.testing.assert_array_equal(
                np.sum(row["lead_classes"], axis=0), row["classes"]
            )
        for name in ("Recent", "Longest gap in matches", "After last match", "Last 7 days"):
            row = report["calendar"][name]
            self.assertEqual(row["slots"], row["no_quartet"] + row["quartets"])
            self.assertEqual(row["quartets"], row["complete"] + row["missing_labels"])

    def test_no_older_scan_substitution(self):
        scans = {t: (None, None, 1500, "collector") for t in range(0, 1201, 300)}
        self.assertEqual([s for s, _ in quartets(scans)], [1500, 1800])
        del scans[600]
        self.assertEqual(list(quartets(scans)), [])

    def test_unknown_and_late(self):
        group = [(None, None, r, "collector") for r in [50, 100, 200, 300]]
        self.assertEqual(timing(300, group), "on_time")
        self.assertEqual(timing(299, group), "late")
        group[0] = (None, None, None, "archive")
        self.assertEqual(timing(300, group), "archive")
        self.assertEqual(timing(299, group), "late")

    def test_rate_burst_and_missing_tail(self):
        tick = np.zeros(65, dtype=int)
        tick[0] = 1
        tick[15] = 2
        tick[30:32] = [3, 2]
        tick[60:63] = [9, 8, 8]
        bank = {"gauge_tick": tick, "gauge_start": 180}
        rows = truth(bank, np.array([300, 600]))
        np.testing.assert_array_equal(rows["y"][0], [1, 2, 3, 4])
        np.testing.assert_array_equal(rows["burst"][0], [True, True, False])
        self.assertEqual(rows["y"][1, -1], -1)
        self.assertFalse(rows["burst"][1, -1])
        self.assertEqual(rows["ticks"][1, -1], -1)
        tick[18] = -1
        rows = truth(bank, np.array([300]))
        self.assertEqual(rows["y"][0, 1], -1)
        self.assertFalse(rows["burst"][0, 0])

    def test_missing_gauge_separates_storms(self):
        tick = np.zeros(110, dtype=int)
        tick[[10, 40]] = 1
        bank = {"gauge_tick": tick, "gauge_start": 0}
        times = np.array([600, 2400])
        np.testing.assert_array_equal(truth(bank, times)["storm"], [1, 1])
        tick[24] = -1
        np.testing.assert_array_equal(truth(bank, times)["storm"], [1, 2])


if __name__ == "__main__":
    unittest.main()
