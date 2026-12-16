"""Guards for radar timing, probability adjustments and paired scoring."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import closing

import numpy as np
from export59 import START, snapshot
from live59 import latest_sequence, summarize
from motion import spatial_difference
from source_store import SourceStore
from transfer import predict


class TestTransfer(unittest.TestCase):
    def test_export_matches_production_for_revision_ties_and_keys(self):
        stamp = START + 3600
        with tempfile.TemporaryDirectory() as folder:
            store = SourceStore(folder)
            store.save_issue(
                "production_coast",
                stamp,
                {
                    "model": "coast_phase51_full_strength",
                    "archived_at": stamp + 30,
                    "issue_time": stamp,
                    "phase51": {},
                    "leads": [],
                },
            )
            times = [stamp - k * 60 for k in (25, 20, 15, 10)]
            for t in times:
                store.tile("radar", "ims", t, b"first", received=stamp - 1)
            store.tile("radar", "ims", times[-1], b"revised", received=stamp - 1)
            store.tile("radar", "other", times[-1], b"other", received=stamp)
            expected = [digest for _, digest in store.radar_tiles(times, stamp)]
            with closing(store.connect()) as db:
                data = snapshot(store.root, db)
            self.assertEqual(len(data["images"]), 2)
            indexed = {str(t): records for t, records in data["radar"].items()}
            self.assertEqual(latest_sequence(indexed, stamp), (0, expected))

    def test_late_revision_cannot_replace_received_tile(self):
        stamp = 18000
        scans = {str(stamp - k * 60): [(stamp, str(k))] for k in range(10, 45, 5)}
        scans[str(stamp - 600)].append((stamp + 1, "late"))
        self.assertEqual(latest_sequence(scans, stamp), (0, ["25", "20", "15", "10"]))
        scans[str(stamp - 600)].pop(0)
        self.assertEqual(latest_sequence(scans, stamp), (1, ["30", "25", "20", "15"]))
        del scans[str(stamp - 900)]
        del scans[str(stamp - 1200)]
        self.assertEqual(latest_sequence(scans, stamp), (3, ["40", "35", "30", "25"]))
        del scans[str(stamp - 1500)]
        self.assertEqual(latest_sequence(scans, stamp), (-1, []))

    def test_flat_patch_and_probability_boundaries(self):
        patches = np.full((2, 3, 25, 25), 0.7)
        baseline = np.array([[0.0, 0.25, 1.0], [0.3, 0.8, 0.2]])

        def corrected():
            return predict(
                spatial_difference(patches)[:, :, None], baseline, np.ones(1)
            )

        np.testing.assert_allclose(corrected(), baseline)
        patches[0, :, 12, 12] = 1
        patches[1, :, 12, 12] = 0
        result = corrected()
        self.assertEqual(result[0, 0], 0)
        self.assertEqual(result[0, 2], 1)
        self.assertLess(result[0, 1], baseline[0, 1])
        self.assertTrue((result[1] > baseline[1]).all())

    def test_equal_lead_mean_omits_unavailable_labels(self):
        y = np.array([[1, 0, 0], [np.nan, 0, 0], [0, 0, 0]])
        p = np.zeros_like(y)
        result = summarize(y, {"p": p}, np.array([True, True, False]))
        self.assertEqual(result["pairs"], 5)
        self.assertAlmostEqual(result["by_model"]["p"]["brier"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
