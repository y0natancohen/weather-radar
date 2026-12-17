"""Boundary cases for the standalone radar session and promotion rules."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tracker_benchmark as benchmark
from fields import SIZE, score
from inventory import minute
from splits import events, split
from test_tracker import storms

WINDOW = ("20270101", "20270102")
NAMES = ("rank", "combined")


def scans(offsets, active=()):
    start = datetime(2027, 1, 1)
    return {
        (start + timedelta(minutes=t)).strftime("%Y%m%d%H%M"): {
            "t": minute("202701010000") + t,
            "active": t in active,
        }
        for t in offsets
    }


class SplitBoundaries(unittest.TestCase):
    def test_partial_targets_at_both_ends_of_one_day(self):
        data = scans(
            [-120, 0, 5, 10, 15, 40, 55, 85, 1350, 1355, 1360, 1365, 1370, 1440],
            active=(-120, 0),
        )
        data["202701010020"] = {"error": "UnsupportedFrame"}
        parts, reports = split(data, gap=120, blocks={"day": WINDOW})
        expected = {"202701010015": "storm202701010000", "202701012245": "day20270101"}
        self.assertEqual(parts["day"], expected)
        self.assertIsInstance(reports["day"]["scheduled"], int)
        self.assertEqual(
            reports["day"],
            {
                "scheduled": 288,
                "decoded": 12,
                "quartets": 2,
                "purged": 0,
                "eligible": 2,
                "groups": 2,
                "storms": 1,
                "targets": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1],
                "common": 1,
                "continuous": 0,
                "digest": sha256(json.dumps(expected).encode()).hexdigest(),
            },
        )

    def test_continuous_requires_every_future_scan(self):
        data = scans(range(0, 90, 5))
        for n in (1, 0):
            _, report = split(data, blocks={"day": WINDOW})
            self.assertEqual(report["day"]["continuous"], n)
            self.assertEqual(report["day"]["common"], 1)
            data["202701010020"] = {"error": "clock"}

    def test_right_boundary_storm_purges_origin(self):
        data = scans(range(1350, 1441, 5), active=(1400, 1440))
        parts, reports = split(data, blocks={"day": WINDOW})
        self.assertEqual(parts["day"], {})
        self.assertEqual(reports["day"]["purged"], 1)

    def test_gap_cannot_count_as_a_clear_scan(self):
        index = {t: {"active": t in (0, 365)} for t in range(0, 370, 5) if t != 5}
        self.assertEqual(events(index), {0: 365})

    def test_storm_starting_at_exclusive_end_cannot_overlap(self):
        data = scans(range(1350, 1385, 5), active=(1380,))
        data.update(scans([1440], active=(1440,)))
        parts, _ = split(data, gap=60, blocks={"day": WINDOW})
        self.assertEqual(parts["day"], {"202701012245": "storm202701012300"})

    def test_gap_reset_and_overlap(self):
        index = {t: {"active": True} for t in (100, 105, 125)}
        self.assertEqual(events(index, gap=20), {100: 105, 125: 125})
        data = scans([100, 105, 125], active=(100, 105, 125))
        with self.assertRaisesRegex(ValueError, "^Overlapping storms$"):
            split(data, gap=20, blocks={"day": WINDOW})


class ReplayGuards(unittest.TestCase):
    def setUp(self):
        out = Path(self.enterContext(TemporaryDirectory()))
        self.index = out / "index.json"
        self.data = scans([0, 5, 10, 15, 20, 40, 45, 55, 85])
        self.data["202701010100"] = {"error": "clock"}
        self.index.write_text(json.dumps(self.data))
        self.stats = np.ones((2, 2, 3, SIZE))
        self.stats[1, :, 1:] = np.nan
        self.enterContext(patch.object(benchmark, "OUT", out))
        self.enterContext(
            patch.object(benchmark, "ProcessPoolExecutor", ThreadPoolExecutor)
        )
        self.addCleanup(benchmark.cv2.setNumThreads, benchmark.cv2.getNumThreads())

    def run_pair(self):
        with patch.object(
            benchmark, "_issue", side_effect=zip(self.stats, ("first", "second"))
        ):
            return benchmark.run_window(NAMES, WINDOW, 1)

    def test_evidence_matches_issue_order_and_target_availability(self):
        totals, counts, evidence = self.run_pair()
        self.assertEqual(counts.dtype, np.dtype(int))
        np.testing.assert_array_equal(counts, [2, 1, 1])
        np.testing.assert_array_equal(totals["day20270101"], np.nansum(self.stats, 0))
        self.assertEqual(evidence["forecasts"], sha256(b"firstsecond").hexdigest())
        self.assertEqual(evidence["index"], sha256(self.index.read_bytes()).hexdigest())
        self.assertEqual(evidence["split"]["eligible"], 2)

    def test_missing_observations_cannot_be_filled_or_dropped(self):
        for row, lead, invalid in ((0, 0, np.nan), (1, 2, 0)):
            original = self.stats[row, 0, lead, 0]
            self.stats[row, 0, lead, 0] = invalid
            with self.assertRaisesRegex(ValueError, "^Mismatched forecast coverage$"):
                self.run_pair()
            self.stats[row, 0, lead, 0] = original

    def test_detect_index_change_during_replay(self):
        def issue(t, names):
            self.index.write_text("{}")
            return self.stats[0 if t == minute("202701010015") else 1], "hash"

        with (
            patch.object(benchmark, "_issue", side_effect=issue),
            self.assertRaisesRegex(
                ValueError, "^Radar index changed during evaluation$"
            ),
        ):
            benchmark.run_window(NAMES, WINDOW, 1)

    def test_incomplete_worker_output_aborts_evaluation(self):
        with patch.object(benchmark, "ProcessPoolExecutor") as pool:
            pool.return_value.__enter__.return_value.map.return_value = [
                (self.stats[0], "first")
            ]
            with self.assertRaises(ValueError):
                benchmark.run_window(NAMES, WINDOW, 2)
            pool.assert_called_once_with(
                2, initializer=benchmark.cv2.setNumThreads, initargs=(1,)
            )

    def test_missing_middle_horizon(self):
        del self.data["202701010055"]
        with self.assertRaisesRegex(
            ValueError, "^Every horizon needs an eligible forecast and target$"
        ):
            benchmark.schedule(self.data, WINDOW)


class PromotionGuards(unittest.TestCase):
    def setUp(self):
        self.groups = {key: block[:2] for key, block in storms().items()}

    def assess(self):
        return benchmark.assess(NAMES, self.groups, [10, 10, 10])

    def test_standings_keep_scores_at_every_horizon(self):
        table = benchmark.standings()
        self.assertEqual(set(table["rank"]["fss"]), {"15", "30", "60"})
        self.assertAlmostEqual(table["rank"]["fss"]["60"], 0.32239, places=5)

    def test_exact_thresholds_and_strictly_positive_confidence(self):
        pair = {
            "gain": 0.01,
            "ci95": [0.001, 0.02],
            "valid_fraction": 0.95,
            "worst_deletion": 0.001,
        }
        scores = {"fss": 0.81, "central_csi": 0.49, "core_csi": 0.5}
        reference = {"fss": 0.8, "central_csi": 0.5, "core_csi": 0.5}
        with (
            patch.object(benchmark, "paired_mean", return_value=pair),
            patch.object(
                benchmark,
                "summarize_totals",
                side_effect=([scores] * 3 + [reference] * 3) * 3,
            ),
        ):
            self.assertEqual(self.assess()["failures"], [])
            pair["ci95"][0] = 0
            self.assertEqual(self.assess()["failures"], ["combined: uncertain gain"])
            pair["ci95"][0] = 0.001
            scores["core_csi"] = None
            self.assertEqual(
                self.assess()["failures"],
                [
                    f"combined: +{h} core_csi undefined or degraded"
                    for h in (15, 30, 60)
                ],
            )

    def test_both_zones_need_an_echo_at_every_lead(self):
        rain = np.zeros((82, 82), np.float32)
        rain[36, 36] = 1
        storm = self.groups["storm0"]
        storm[:, 2] = score(rain, rain, rain)
        self.assertEqual(self.assess()["storms"], 9)
        rain[20, 20] = 1
        storm[:, 2] = score(rain, rain, rain)
        self.assertEqual(self.assess()["storms"], 10)

    def test_one_pixel_at_outer_halo_still_has_defined_fss(self):
        rain = np.zeros((82, 82), np.float32)
        rain[4, 4] = rain[40, 40] = 1
        dry = np.zeros_like(rain)
        pair = np.stack([score(rain, rain, rain), score(dry, dry, rain)])
        blocks = np.broadcast_to(pair[:, None], (2, 2, 3, SIZE))
        self.assertEqual(benchmark.paired_mean(blocks)["worst_deletion"], 1)

    def test_all_dry_draws_are_undefined(self):
        blocks = np.zeros((2, 2, 3, SIZE))
        with np.errstate(divide="raise", invalid="raise"):
            pair = benchmark.paired_mean(blocks)
        self.assertIsNone(pair["gain"])
        self.assertIsNone(pair["ci95"])
        self.assertIsNone(pair["worst_deletion"])
        self.assertEqual(pair["valid_fraction"], 0)
        blocks[0] = self.groups["storm0"]
        pair = benchmark.paired_mean(blocks)
        draws = np.random.default_rng(62).integers(2, size=(5000, 2))
        self.assertEqual(pair["valid_fraction"], np.mean((draws == 0).any(axis=1)))
        self.assertIsNone(pair["worst_deletion"])

    def test_reject_unpaired_or_incomplete_input(self):
        with self.assertRaises(ValueError):
            benchmark.assess(NAMES, self.groups, [10] * 4)
        block = self.groups["storm0"]
        block[1, 0] = 0
        with self.assertRaisesRegex(ValueError, "^Unpaired observed fields$"):
            self.assess()
        block[1, 0] = np.nan
        with self.assertRaisesRegex(
            ValueError, "^Expected complete grouped radar statistics$"
        ):
            self.assess()
