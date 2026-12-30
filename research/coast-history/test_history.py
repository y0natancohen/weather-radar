import json
import unittest
from pathlib import Path

import numpy as np
from history import reconstruct, timing, truth, validate_stamps
from project47 import quartets, seconds


class HistoryTests(unittest.TestCase):
    def test_timestamp_guards(self):
        for values in ([300, 300], [600, 300], [301], [300.5]):
            with self.assertRaises(ValueError):
                validate_stamps(np.array(values), 300)
        self.assertEqual(seconds("202612090000"), 1796767200)
        with self.assertRaises(ValueError):
            seconds("202610250130")

    def test_matching_retains_both_splits_and_excludes_new_rows(self):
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

    def test_coverage_totals(self):
        report = json.loads(Path(__file__).with_name("coverage.json").read_bytes())
        counts = report["cohorts"]
        for name, expected in (("Frozen", 561), ("Later", 656)):
            self.assertEqual(counts[name]["issues"], expected)
            self.assertEqual(counts[name]["complete"], expected)
        for key in ("issues", "complete", "missing", "heavy", "bursts"):
            self.assertEqual(
                counts["Before · unique"][key] + counts["Added · unique"][key],
                counts["After · unique"][key],
            )
        for row in counts.values():
            self.assertEqual(sum(row["classes"]) + row["missing"], 4 * row["issues"])
            self.assertEqual(sum(row["timing"].values()), row["issues"])
            np.testing.assert_array_equal(
                np.sum(row["lead_classes"], axis=0), row["classes"]
            )
        for name in ("Recent", "Between panels", "After Later", "Last 7 days"):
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
