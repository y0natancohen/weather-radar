import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from publish import build, project, publish
from test_predictor import inputs


class PublisherTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.grid, self.coast = inputs()
        self.grid["private"] = "sensitive"
        self.grid["grid"]["private"] = "sensitive"
        self.grid["leads"][0]["request"] = "sensitive"
        self.coast["input_health"] = "sensitive"
        self.save("grid", self.grid)
        self.save("coast", self.coast)

    def save(self, name, value):
        (self.root / (name + ".json")).write_text(json.dumps(value))

    def test_only_fused_fields_leave_device(self):
        result = project(build(self.root, 1850))
        self.assertEqual(
            set(result), {"model", "issue_time", "scan_time", "coast_cell", "grid", "leads", "intermediate"}
        )
        self.assertNotIn("sensitive", json.dumps(result))
        self.assertNotIn("motion", result)
        self.assertEqual(len(result["intermediate"]), 9)
        self.assertNotIn("station_radar_30", json.loads((self.root / "champion.json").read_text()))
        self.assertNotIn("coast_motion", json.loads((self.root / "champion.json").read_text()))
        self.assertAlmostEqual(result["leads"][1]["wet_probability"][1][1], 0.7)
        self.assertEqual(result["coast_cell"], [1, 1])

    def test_migration_requires_a_separate_staging_directory(self):
        old = dict(build(self.root, 1850), model="tel_aviv_unified_v1")
        self.save("champion", old)
        grid, coast = inputs(2100)
        self.save("grid", grid)
        self.save("coast", coast)
        with self.assertRaisesRegex(ValueError, "Invalid grid revision"):
            build(self.root, 2150)
        self.assertEqual(json.loads((self.root / "champion.json").read_bytes()), old)

    def test_bad_challenger_cannot_overwrite_complete_issue(self):
        first = build(self.root, 1850)
        grid, coast = inputs(2100)
        self.save("grid", grid)
        coast["leads"][1]["model"] = "other"
        self.save("coast", coast)
        with self.assertRaises(ValueError):
            build(self.root, 2140)
        self.assertEqual(json.loads((self.root / "champion.json").read_bytes()), first)

    def test_late_station_cannot_revise_an_issued_forecast(self):
        self.save("coast", inputs(1500)[1])
        self.assertIsNone(build(self.root, 1919))
        first = build(self.root, 1920)
        self.assertIsNone(first["coast_cell"])
        self.save("coast", self.coast)
        self.assertEqual(first, build(self.root, 1960))
        self.save("grid", inputs(1500)[0])
        self.assertEqual(first, build(self.root, 1990))

    def test_missing_station_and_expired_issue(self):
        (self.root / "coast.json").unlink()
        self.assertIsNone(build(self.root, 1840))
        self.assertIsNone(build(self.root, 2100))
        self.assertFalse((self.root / "champion.json").exists())

    def test_failed_publication_retries_and_acknowledged_issue_is_deduplicated(self):
        with patch("publish.build_opener") as opener:
            send = opener.return_value.open
            send.side_effect = TimeoutError
            args = (build(self.root, 1840), self.root, "https://example.org", "test-key")
            with self.assertRaises(TimeoutError):
                publish(*args)
            self.assertFalse((self.root / "champion.receipt").exists())
            send.side_effect = None
            send.return_value.__enter__.return_value.status = 204
            publish(*args)
            publish(*args)
            self.assertEqual(send.call_count, 2)
            self.assertEqual(send.call_args[0][0].full_url, "https://example.org/publish/champion")
            other = dict(args[0], coast_cell=None)
            with self.assertRaises(ValueError):
                publish(other, *args[1:])

    def test_late_grid_gets_a_final_attempt_before_next_slot(self):
        from publish import scheduled_build

        self.save("grid", inputs(1500)[0])
        self.coast["published_at"] = 1800 + 152
        self.save("coast", self.coast)
        self.grid["published_at"] = 1800 + 265
        clock = [1800 + 240]

        def tick(delay):
            clock[0] += delay
            if clock[0] >= self.grid["published_at"]:
                self.save("grid", self.grid)

        with (
            patch("publish.time.time", side_effect=lambda: clock[0]),
            patch("publish.time.sleep", side_effect=tick),
        ):
            result = scheduled_build(self.root)
        self.assertEqual(result["coast_cell"], [1, 1])
        self.assertLess(result["published_at"], 2100)
        self.assertGreaterEqual(result["published_at"], self.grid["published_at"])

    def test_missing_auxiliary_cache_does_not_block_grid_or_borrow_signals(self):
        fallback = "coast_learned_eight_group_blend"
        self.coast.update(model=fallback, phase51={"fallback_reason": "auxiliary_cache_missing"})
        for row in self.coast["leads"]:
            row["model"] = fallback
        self.save("coast", self.coast)
        self.assertIsNone(build(self.root, 1850))
        result = build(self.root, 1920)
        self.assertIsNone(result["coast_cell"])
        maps = json.loads((Path(__file__).resolve().parents[2] / "research/coast-benchmark/v7-rate-map.json").read_bytes())
        expected = []
        for row in self.grid["leads"]:
            matrix = maps[str(row["minutes"])]
            shares = [sum(p * matrix[i + 1][j] for i, p in enumerate(row["wet_shares"])) for j in range(1, 5)]
            expected.append(dict(row, wet_shares=shares))
        self.assertEqual(result["leads"], expected)

    def test_invalid_station_revision_does_not_impersonate_missing_cache(self):
        self.coast.update(model="other", phase51={"fallback_reason": "auxiliary_cache_missing"})
        self.save("coast", self.coast)
        with self.assertRaises(ValueError):
            build(self.root, 1920)

    def test_cell_distributions_must_cover_the_grid_and_sum_to_one(self):
        snapshot = build(self.root, 1850)
        now = snapshot["leads"][0]
        cell = [0.0, 0.0, 0.5, 0.5]
        now["wet_shares"] = [[cell, cell], [cell, cell]]
        self.assertEqual(project(snapshot)["leads"][0]["wet_shares"], now["wet_shares"])
        for invalid in [
            [],
            [[]],
            [[cell, cell]],
            [[cell], [cell, cell]],
            [[cell, cell], [cell, [0, 0, 0, 0]]],
            [[cell, cell], [cell, [0, 0, -1, 2]]],
            [[cell, cell], [cell, [True, 0, 0, 0]]],
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                now["wet_shares"] = invalid
                project(snapshot)
