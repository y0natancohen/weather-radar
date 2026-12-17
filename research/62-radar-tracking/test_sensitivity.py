"""Spatial alignment and paired samples in radar sensitivity checks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import boundary
import cv2
import latency
import lattice_check as lattice
import numpy as np
import stress
import uncertainty
from inventory import minute
from test_auxiliary import ReplayThreadPool, frame, stats


class SpatialSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())

    def test_lattice_replays_last_mask_and_verifies_only_in_window(self):
        end = minute("202612070000")
        t = end - 40
        available = {t + i for i in (-15, -10, -5, 0, 5, 25, 40)}
        latest = frame()
        truth = frame()
        for (mask, rank), points in [(latest, [0, 4]), (truth, [4, 8])]:
            mask.fill(0)
            mask[tuple(axis[points] + 123 for axis in lattice.PIXELS)] = 1
            rank[:] = mask * 12
        frames = [frame()] * 3 + [latest]
        flow = object()
        maps = np.zeros((3, 82, 82), np.float32)
        maps[0, 39:44, 39:44] = 1
        y, x = (axis[0] for axis in lattice.PIXELS)
        maps[0, y - 1 : y + 2, x - 1 : x + 2] = 1
        with (
            patch.object(lattice, "locked_selection"),
            patch.object(lattice, "index", return_value=available),
            patch.object(lattice, "quartet", return_value=frames) as quartet,
            patch.object(lattice, "read", return_value=truth) as read,
            patch.object(
                lattice, "features", return_value={"live": np.zeros((3, 66, 66))}
            ) as old,
            patch.object(
                lattice.transport, "flows", return_value={"lk": flow}
            ) as flows,
            patch.object(
                lattice.transport, "forecast", return_value=(maps, None)
            ) as forecast,
        ):
            report = lattice.run("confirmation")
        quartet.assert_called_once_with(t)
        read.assert_called_once_with(t + 25)
        old.assert_called_once_with(frames, (5, 8, 14))
        flows.assert_called_once_with(frames, ("lk",))
        forecast.assert_called_once_with(frames, flow, (5, 8, 14))
        self.assertEqual(report["15"]["repeat"]["csi"], 1 / 3)
        self.assertEqual(report["15"]["lk"]["csi"], 1 / 3)
        self.assertEqual(report["15"]["lk_sigma2"]["csi"], 1 / 2)
        self.assertEqual(report["30"]["repeat"]["n"], 0)
        self.assertEqual(report["60"]["repeat"]["n"], 0)

    def test_original_operator_uses_the_full_scoring_halo(self):
        frames = [frame()] * 4

        def fields(inputs, steps):
            self.assertIs(inputs, frames)
            np.testing.assert_array_equal(boundary.features.GRID, np.arange(123, 205))
            combined = np.ones((len(steps), 82, 82), np.float32)
            return {"combined": combined, "rank": combined * 12}

        t = minute("202603020015")
        with (
            patch.object(boundary, "quartet", return_value=frames),
            patch.object(boundary, "index", return_value={t + 25, t + 40, t + 70}),
            patch.object(boundary, "read", return_value=frame()),
            patch.object(boundary.features, "features", side_effect=fields),
        ):
            result = boundary.original("202603020015")
        np.testing.assert_array_equal(result, [stats(1)] * 3)

    def test_short_and_stationary_tracks_do_not_hide_later_motion(self):
        raw = [
            {"event": "a", "path": [[0, 0]]},
            {"event": "b", "path": [[0, 0], [1, 0]]},
            {"event": "c", "path": [[0, 0], [3, 4]]},
        ]
        paths = np.array([[[3, 5]]] * 3)
        observed = uncertainty.errors(raw, paths, 1)
        result = uncertainty.region(observed, {"test": observed}, False, 0.5)
        self.assertEqual(result["results"]["test"]["moving"], 1)
        self.assertEqual(result["multiplier"], 1)
        with self.assertRaises(ValueError):
            uncertainty.errors(raw, paths[:-1], 1)


class PairedSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.groups = {"202603020015": "a", "202603020030": "a"}
        (self.out / "splits.json").write_text(json.dumps({"confirmation": self.groups}))
        self.bank = self.out / "confirmation"
        self.bank.mkdir()
        leads = {str(h): {"name": "combined"} for h in (15, 30, 60)}
        for module in (boundary, latency, stress):
            self.enterContext(
                patch.multiple(
                    module,
                    OUT=self.out,
                    RESULTS=self.out,
                    ProcessPoolExecutor=ReplayThreadPool,
                )
            )
            self.enterContext(
                patch.object(module, "locked_selection", return_value={"leads": leads})
            )

    def test_missing_confirmation_bank_fails_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "^Incomplete confirmation$"):
            boundary.main()
        with self.assertRaisesRegex(ValueError, "^Incomplete replay$"):
            latency.run()

    def test_fresh_and_boundary_scores_retain_spatial_and_point_metrics(self):
        bank = np.tile(stats(1), (2, len(boundary.NAMES), 14, 1))
        np.savez(self.bank / "data.npz", keys=list(self.groups), stats=bank)
        with patch.object(boundary, "original", return_value=np.stack([stats(1)] * 3)):
            boundary.main()
        old = np.stack([stats(0)] * 3)[None]
        with patch.object(latency, "observed", return_value=(old, None, set())):
            latency.run()
            old[0, 1] = np.nan
            with self.assertRaises(AssertionError):
                latency.run()
        boundary_scores = json.loads((self.out / "boundary.json").read_text())["15"][
            "scores"
        ]
        latency_scores = json.loads((self.out / "latency.json").read_text())["15"][
            "scores"
        ]
        for metric in ("fss", "csi", "central_csi"):
            self.assertEqual(boundary_scores["original"][metric], 1)
            self.assertEqual(latency_scores["10"][metric], 1)
            self.assertEqual(latency_scores["25"][metric], 0)
        self.assertEqual(boundary_scores["original"]["recall"], 1)

    def stress_cases(self):
        (self.out / "index.json").write_text("{}")
        cases = {"202603020030": "a", "202603020100": "b"}
        self.enterContext(
            patch.object(
                stress,
                "split",
                return_value=({"confirmation": cases}, {"confirmation": {}}),
            )
        )
        return np.tile(stats(1), (4, len(stress.STEPS), 1))

    def test_stress_rejects_missing_worker_result_before_writing_scores(self):
        bank = self.stress_cases()
        with (
            patch.object(
                ReplayThreadPool,
                "map",
                return_value=[(bank, np.zeros(bank.shape[:2]), set())],
            ),
            self.assertRaisesRegex(ValueError, "zip"),
        ):
            stress.run()
        self.assertFalse((self.out / "stress.json").exists())

    def test_stress_counts_one_edge_crossing_and_excludes_missing_targets(self):
        bank = self.stress_cases()
        flags = np.zeros(bank.shape[:2])
        flags[2, 0] = 1

        def observed(job):
            rows = bank.copy()
            if job[0] == minute("202603020100"):
                rows[:, 0] = np.nan
            return rows, flags, set()

        with patch.object(stress, "observed", side_effect=observed):
            stress.run()
        ages = json.loads((self.out / "stress.json").read_text())["leads"]["15"]
        self.assertEqual(ages["10"]["scores"]["lk"]["edge"], 1)
        self.assertEqual(ages["10"]["against_combined"]["groups"], 1)
        self.assertEqual(ages["15"]["against_combined"]["groups"], 2)
