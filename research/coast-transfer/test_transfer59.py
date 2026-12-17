"""Guards for radar timing, probability adjustments and paired scoring."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import closing

import numpy as np
from export59 import START, snapshot
from live59 import evaluate, latest_sequence, summarize
from gridblur import smooth
from motion import signals, spatial_difference
from panel59 import GRID, live, local_ranks, nowcast, probabilities
from source_store import SourceStore
from transfer import predict


class TestTransfer(unittest.TestCase):
    def test_frozen_hybrid_with_nonuniform_radar(self):
        patches = np.tile([0.1, 0.2, 0.3], (1, 4, 25, 25, 1)).transpose(0, 1, 4, 2, 3)
        patches[:, :, :, :12, :] *= 2
        point = probabilities(patches[:, :, :, 12, 12])
        self.assertAlmostEqual(point["p57"][0], 0.03503542520116021, places=12)
        average = smooth(patches, np.column_stack([point["p57"], point["p58"]]))
        controls, _, _ = signals(patches, np.zeros((1, 4, 2)))
        base = np.array([[0.2, 0.3, 0.4]])
        hybrid = predict(controls["displacement"], base, np.ones(1))
        hybrid[:, 0] = 0.75 * base[:, 0] + 0.25 * average[:, 1]
        np.testing.assert_allclose(
            hybrid,
            [[0.15294672512023846, 0.3051504755773418, 0.40612277237496114]],
            atol=1e-12,
            rtol=0,
        )

    def test_phase59_uses_unprojected_ranks_newest_first(self):
        col, row = live.pixel(*live.COAST)
        x = GRID[col - live.CENTER[0] + live.HALF_SCORE]
        y = GRID[row - live.CENTER[1] + live.HALF_SCORE]
        blank = np.zeros((GRID[-1] + 16,) * 2, dtype=np.float32)
        latest = blank.copy()
        latest[y, x + 1] = 9
        previous = blank.copy()
        previous[y - 1, x] = 18
        frames = [(r > 0, r) for r in (blank, blank, previous, latest)]
        local = local_ranks(frames)
        self.assertEqual(local.shape, (2, 25, 25))
        np.testing.assert_array_equal(local[:, 12, 12], [1, 2])
        np.testing.assert_array_equal(local[:, 12, 11], [0, 2])
        self.assertTrue(np.isfinite(nowcast.predict(0.1, 0.2, 0.3, *local[:, 12, 12])[0]))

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

    def test_historical_replay_rejects_phase59_grid(self):
        with self.assertRaisesRegex(ValueError, "Unexpected grid revision"):
            evaluate({"grid": {"1": {}, "2": {"model": "regional_phase59"}}})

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
