"""Protocol boundaries for selection, locks and diagnostic subsets."""

import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import report


class ReportGuards(unittest.TestCase):
    def test_selector_reports_eligibility_and_separates_flow_from_variant(self):
        baseline = {"fss": 0.5, "brier": 0.2, "central_csi": 0.8, "core_csi": 0.7}
        rows = {
            "still": baseline,
            "combined": baseline,
            "rank": dict(baseline, brier=0.1),
            "spread": dict(baseline, fss=0.9, core_csi=0.65),
        }
        self.assertEqual(
            report.choose(rows),
            {
                "flow": "rank",
                "variant": "pure",
                "name": "rank",
                "eligible": ["rank", "combined", "still"],
                "maximum": "spread",
            },
        )
        rows["still"] = dict(baseline, core_csi=None)
        self.assertEqual(
            report.choose(rows),
            {
                "flow": "lk",
                "variant": "combined",
                "name": "combined",
                "eligible": [],
                "maximum": "spread",
            },
        )

    def test_freeze_replays_only_the_same_bank_and_selector(self):
        with TemporaryDirectory() as tmp, patch.object(report, "RESULTS", Path(tmp)):
            choices = {"15": {"name": "rank"}}
            path = Path(tmp) / "freeze.json"
            report.freeze(choices, "source", "bank")
            report.freeze(choices, "source", "bank")
            expected = {
                "leads": choices,
                "split": "selection",
                "signature": "source",
                "bank": "bank",
                "selector": sha256(Path(report.__file__).read_bytes()).hexdigest(),
            }
            with self.assertRaisesRegex(ValueError, "^Existing freeze differs$"):
                report.freeze(choices, "source", "other")
            self.assertEqual(path.read_text(), json.dumps(expected, indent=2) + "\n")

    def test_cuts_use_through_issue_activity_and_the_requested_target(self):
        times = np.arange(100, 501, 100)
        keys = [f"2026{m:02}010000" for m in (3, 4, 7, 10, 12)]
        scans = {}
        for i, t in enumerate(times):
            for lag in range(5):
                scans[t - 5 * lag] = {"active": lag == i, "area": [0, 3, 4, 4, 2][i]}
            scans[t + 40] = {"active": True, "area": [1, 6, 2, 1, 5][i]}
        valid = np.ones((5, 14), bool)
        valid[0, 4] = valid[1, 7] = valid[2, 13] = valid[3, 1] = False
        flags = np.zeros((5, 2, 14), bool)
        flags[0, 1, 7] = flags[1, 0, 7] = flags[2, 1, 8] = True
        with patch.object(report, "index", return_value=scans):
            cuts = report.cuts(times, keys, 8, valid, flags)
            scans[times[0] + 40]["area"] = 0
            still_dry = report.cuts(times, keys, 8, valid, flags)
        self.assertFalse(still_dry["appearance"].any())
        self.assertEqual(
            {key: np.flatnonzero(value).tolist() for key, value in cuts.items()},
            {
                "common": [3, 4],
                "supported": [2, 3, 4],
                "active": [0, 1, 2, 3],
                "quiet": [4],
                "appearance": [0],
                "growing": [0, 4],
                "fading": [3],
                "Q1": [0],
                "Q2": [1],
                "Q3": [2],
                "Q4": [3, 4],
            },
        )

    def test_nonfinite_results_never_replace_evidence(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.json"
            report.dump(path, {"fss": 0.75})
            with self.assertRaises(ValueError):
                report.dump(path, {"fss": np.nan})
            self.assertEqual(json.loads(path.read_text()), {"fss": 0.75})


class ShardReports(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.results = self.out / "results"
        self.results.mkdir()
        self.shards = self.out / "selection"
        self.shards.mkdir()
        self.keys = ["202601010000", "202602010000", "202603010000"]
        groups = dict(zip(self.keys, ["stormA", "stormB", "stormC"]))
        report.dump(self.out / "splits.json", {"selection": groups})
        times = list(map(report.minute, self.keys))
        scans = {
            t + 5 * k: {"active": i < 2, "area": 0}
            for i, t in enumerate(times)
            for k in range(-3, 15)
        }
        del scans[times[0] + 25]
        self.enterContext(patch.multiple(report, OUT=self.out, RESULTS=self.results))
        self.enterContext(patch.object(report, "signature", return_value="study"))
        self.enterContext(patch.object(report, "index", return_value=scans))
        self.stats = np.zeros((3, len(report.NAMES), 14, report.SIZE))
        self.stats[..., [6, 15]] = 4
        rank = report.NAMES.index("rank")
        self.stats[1, rank, 4, [5, 14]] = 1
        self.stats[2, rank, 4, [5, 14]] = 3
        self.stats[0, :, 4] = np.nan
        self.flags = np.zeros(self.stats.shape[:3], np.uint8)
        self.flags[:2, rank, 4] = [2, 1]

    def write(self, i, **changes):
        data = {
            "keys": [self.keys[i]],
            "names": report.NAMES,
            "steps": report.STEPS,
            "signature": "study",
            "hashes": [f"hash{i}"],
            "stats": self.stats[i : i + 1],
            "flags": self.flags[i : i + 1],
        }
        np.savez(self.shards / f"{i}.npz", **(data | changes))

    def test_rejects_partial_and_misaligned_replay(self):
        self.write(0)
        with self.assertRaisesRegex(ValueError, "Missing rows, 1 of 3"):
            report.collect("selection")
        self.write(2)
        for changes in (
            {"keys": [self.keys[0]]},
            {"names": report.NAMES[::-1]},
            {"steps": report.STEPS[::-1]},
        ):
            self.write(1, **changes)
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(
                    ValueError, "Unexpected shard or missing rows at 1.npz"
                ),
            ):
                report.collect("selection")
        self.write(1)
        self.stats[0, 0, 4, 0] = 0
        self.write(0)
        with self.assertRaisesRegex(ValueError, "^Invalid target eligibility$"):
            report.collect("selection")

    def test_valid_rows_drive_edges_subsets_and_event_ranges(self):
        for i in (2, 0, 1):
            self.write(i)
        with redirect_stdout(io.StringIO()):
            report.report("selection")
        frozen = json.loads((self.results / "freeze.json").read_text())
        self.assertEqual(frozen["bank"], sha256(b"hash0hash1hash2").hexdigest())
        path = self.results / "selection.csv"
        self.assertNotIn(b"\r", path.read_bytes())
        with path.open() as f:
            edges = {
                int(r["minutes"]): int(r["edge"])
                for r in csv.DictReader(f)
                if r["method"] == "rank"
            }
        self.assertEqual(edges, {i: int(i == 25) for i in range(5, 71, 5)})
        detail = json.loads((self.results / "selection.json").read_text())["leads"][
            "15"
        ]
        self.assertEqual(detail["scores"]["rank"]["origins"], 2)
        for subset, expected in (
            ("active", 0.75),
            ("quiet", 0.25),
            ("supported", 0.25),
        ):
            scores = detail["sensitivity"][subset]["rank"]
            self.assertEqual(scores["origins"], 1)
            self.assertEqual(scores["fss"], expected)
        comparison = detail["comparisons"]["rank-lk"]
        self.assertEqual(comparison["fss"]["leave_one_out_range"], [-0.75, -0.25])
