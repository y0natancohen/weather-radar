"""Protect receipt-time replay and the release archive contract."""

import gzip
import hashlib
import json
import unittest
from unittest.mock import patch

import candidate
import numpy as np
from coast_spatial import MODEL, predict, project_frames
from decisions import evaluate
from live59 import latest_sequence


class CandidateTest(unittest.TestCase):
    def test_late_revision_moves_all_targets_by_one_step(self):
        issue = 3000
        radar = {str(issue - age * 60): [[issue, str(age)]] for age in range(10, 31, 5)}
        radar[str(issue - 600)][0][0] += 1
        extra, scans = latest_sequence(radar, issue)
        self.assertEqual((extra, scans), (1, ["30", "25", "20", "15"]))
        frames = [(np.ones((1, 1)), None)] * 4
        fields = {
            k: np.ones((4, 66, 66))
            for k in ("combined", "rank", "persistence", "vx", "vy")
        }
        with patch.object(candidate.live, "features", return_value=fields) as transform:
            project_frames(frames, extra)
        transform.assert_called_once_with(frames, (3, 6, 9, 15))
        with self.assertRaises(ValueError):
            project_frames(frames, 4)
        radar.pop(str(issue - 900))
        self.assertEqual(latest_sequence(radar, issue), (-1, []))

    def test_invalid_features_never_trigger_fallback(self):
        for bad in (np.nan, np.inf):
            with self.assertRaises(ValueError):
                predict([0.1, 0.2, 0.3], np.full((4, 3, 25, 25), bad), np.zeros((4, 2)))
        with self.assertRaises(ValueError):
            predict([0.1, 0.2, 0.3], np.zeros((4, 3, 25, 25)), np.full((4, 2), np.nan))

    def test_missing_scan_and_invalid_image_are_different(self):
        data = {"issued": {"3000": {}}, "radar": {}, "images": {}}
        source = {
            "model": candidate.MODEL,
            "leads": [15, 30, 60],
            "issues": [[3000, [0.5, 0.1, 0.3]]],
        }
        with patch.object(candidate, "verify_record"):
            strict, delayed, audit = candidate.replay(source, data)
            self.assertEqual(strict, source["issues"])
            self.assertEqual(delayed, strict)
            self.assertEqual(audit, [[3000, None]])
            data["radar"] = {
                str(3000 - age * 60): [[3000, "bad"]] for age in (25, 20, 15, 10)
            }
            data["images"]["bad"] = "AA=="
            with self.assertRaisesRegex(ValueError, "checksum"):
                candidate.replay(source, data)

    def test_release_pairs_and_thresholds(self):
        base = candidate.load_archive(
            candidate.BENCH / "decisions-20261217/coast.json.gz"
        )
        path = candidate.HERE / "decision"
        archive = candidate.load_archive(path / "coast.json.gz")
        report = json.loads((path / "coast.json").read_bytes())
        self.assertEqual(archive["model"], MODEL)
        self.assertEqual(archive["minutes"], base["minutes"])
        self.assertEqual(archive["holdout_start"], base["holdout_start"])
        self.assertEqual(
            report["archive_sha256"], candidate.checksum(path / "coast.json.gz")
        )
        digest = hashlib.sha256(
            gzip.decompress((path / "predictions.csv.gz").read_bytes())
        ).hexdigest()
        self.assertEqual(report["candidate_sha256"], digest)
        self.assertEqual(archive["benchmark_sha256"], digest)
        self.assertLess(report["candidate_brier"], report["incumbent_brier"])
        self.assertEqual(evaluate(archive, candidate.LEADS, 0), report["decisions"])
        ages = json.loads((path / "availability.json").read_bytes())
        for (t, p), (u, q), (v, age) in zip(
            base["issues"], archive["issues"], ages, strict=True
        ):
            self.assertEqual((t, t), (u, v))
            self.assertIn(age, (10, 15, 20, 25, None))
            if age is None:
                self.assertEqual(p, q)
        actual = candidate.diagnostics(base, {"older": archive["issues"]})
        summary = json.loads((path / "comparison.json").read_bytes())
        self.assertEqual(actual["older"], summary["older"])
