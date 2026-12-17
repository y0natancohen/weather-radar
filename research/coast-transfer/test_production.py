"""Check the scheduled Coast publisher with an actual receipt ledger."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH / "49-coast-combinations"))
import live_client
import coast_spatial
from research.models import image_fields
from serving.source_store import SourceStore


class MotionClientTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = SourceStore(self.root)
        self.issue = 1797102900
        self.path = self.root / "coast.json"
        self.prior = {"model": "coast_phase51_full_strength", "issue_time": self.issue - 300}
        self.path.write_text(json.dumps(self.prior))
        self.base = dict(
            model=live_client.MODEL, issue_time=self.issue, station="coast",
            input_health={"gaps": []}, subset_fields={},
            leads=[dict(lead_minutes=h, model=live_client.MODEL, wet_probability=.25,
                        lock_sha256="base", active=False) for h in coast_spatial.LEADS],
        )
        self.clock = self.enterContext(patch.object(live_client, "time"))
        self.clock.time.return_value = self.issue + 5
        self.acquire = self.enterContext(patch.object(live_client, "issue_forecast", return_value=self.base))

    def publish(self, cache):
        live_client.refresh(self.path, "unused", auxiliary_cache=cache)
        return json.loads(self.path.read_bytes())

    def add_frames(self):
        folder = RESEARCH / "32-maximum/backfill-cache"
        frames = [folder / f"2024020518{minute}.png" for minute in (25, 30, 35, 40)]
        for age, frame in zip((30, 25, 20, 15), frames, strict=True):
            self.store.tile("radar", "ims", self.issue - age*60, frame.read_bytes(), received=self.issue)
        return frames

    def test_last_eligible_sequence_preserves_target_and_ignores_late_revisions(self):
        frames = self.add_frames()
        for age in (15, 10):
            self.store.tile("radar", "ims", self.issue - age*60, b"ineligible", received=self.issue+1)
        snapshot = self.publish(self.root)
        self.assertEqual(snapshot["model"], coast_spatial.MODEL)
        self.assertEqual(snapshot["motion"]["radar"][-1]["observed"], self.issue - 900)
        expected = coast_spatial.predict([.25]*3, *coast_spatial.project_frames(
            [image_fields(path) for path in frames], extra_steps=1))
        np.testing.assert_allclose([row["wet_probability"] for row in snapshot["leads"]], expected,
                                   atol=1e-12, rtol=0)
        self.assertEqual(snapshot, self.publish(self.root))
        self.acquire.assert_called_once()

    def test_incomplete_sequence_and_missing_auxiliary_store_are_distinct(self):
        with self.assertLogs("live_client", level="WARNING"):
            snapshot = self.publish(self.root)
        self.assertEqual(snapshot["motion"]["fallback_reason"], "no_timely_radar_sequence")
        self.assertIn("no_timely_radar_sequence", snapshot["input_health"]["gaps"])
        self.assertEqual(snapshot["model"], coast_spatial.MODEL)
        self.assertEqual([row["wet_probability"] for row in snapshot["leads"]], [.25]*3)
        self.path.unlink()
        absent = self.root / "absent"
        with self.assertLogs("live_client", level="WARNING"):
            fallback = self.publish(absent)
        self.assertFalse(absent.exists())
        self.assertEqual(fallback["model"], live_client.MODEL)
        self.assertNotIn("motion", fallback)

    def test_failure_does_not_overwrite_previous_slot(self):
        self.add_frames()
        with patch.object(coast_spatial, "predict", side_effect=ValueError("bad fit")):
            with self.assertRaisesRegex(ValueError, "bad fit"):
                self.publish(self.root)
        self.assertEqual(json.loads(self.path.read_bytes()), self.prior)
        tile, _ = self.store.radar_tiles([self.issue - 900], self.issue)[0]
        tile.unlink()
        with self.assertRaises(FileNotFoundError):
            self.publish(self.root)
        self.assertEqual(json.loads(self.path.read_bytes()), self.prior)

    def test_expired_issue_and_same_issue_from_previous_release(self):
        self.clock.time.side_effect = [self.issue+5, self.issue+300]
        with self.assertRaises(TimeoutError):
            self.publish(self.root)
        self.assertEqual(json.loads(self.path.read_bytes()), self.prior)
        self.clock.time.side_effect = [self.issue+5]
        earlier_release = dict(self.prior, issue_time=self.issue)
        self.path.write_text(json.dumps(earlier_release))
        self.assertEqual(self.publish(self.root), earlier_release)
        self.acquire.assert_called_once()
