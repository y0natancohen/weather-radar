import json
import tempfile
import unittest
from pathlib import Path

from build import (
    CUTOFF,
    RESUME,
    dry_break,
    split_for,
    target_label,
    wet_episodes,
    write_rows,
)
from score import LEADS, brier, checksum, compare


class BenchmarkTest(unittest.TestCase):
    def test_verdict_and_key_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            columns = ("issue_utc", "lead_min", "p_rain")
            keys = [("2026-12-03T03:00:00Z", h) for h in LEADS]
            write_rows(
                root / "eval.csv.gz",
                ("issue_utc", "lead_min", "snapshot", "rain"),
                [(*k, "one.json", 1) for k in keys],
            )
            base = root / "incumbent.csv.gz"
            write_rows(base, columns, [(*k, 0.5) for k in keys])
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "version": "test",
                        "sha256": {
                            name: checksum(root / name)
                            for name in ("eval.csv.gz", "incumbent.csv.gz")
                        },
                    }
                )
            )
            self.assertTrue(compare(root, base).startswith("NOT BETTER"))
            candidate = root / "candidate.csv.gz"
            rows = [(*k, 1) for k in keys]
            write_rows(candidate, columns, rows)
            self.assertTrue(compare(root, candidate).startswith("BETTER"))
            for invalid in [
                rows[:-1],
                rows + [rows[0]],
                rows + [(keys[0][0], 20, 0.5)],
                rows[:-1] + [(*keys[-1], float("nan"))],
                rows[:-1] + [(*keys[-1], 1.001)],
            ]:
                with self.subTest(invalid=invalid):
                    write_rows(candidate, columns, invalid)
                    with self.assertRaises(ValueError):
                        compare(root, candidate)

    def test_equal_lead_weights(self):
        truth = {("a", 15): 0, ("b", 15): 0, ("a", 30): 0, ("a", 60): 0}
        forecast = {k: int(k[1] == 15) for k in truth}
        self.assertEqual(brier(truth, forecast), 1 / 3)

    def test_full_windows_and_gap(self):
        self.assertEqual(split_for(CUTOFF - 66), "train")
        self.assertIsNone(split_for(CUTOFF - 65))
        self.assertIsNone(split_for(RESUME))
        self.assertEqual(split_for(CUTOFF + 1800), "eval")
        self.assertEqual(
            dry_break({i: 0 for i in range(1440)}, 0, 1440)[0], "1970-01-01T00:00:00Z"
        )
        for gap in (1, None):
            with self.assertRaises(ValueError):
                dry_break(dict.fromkeys(range(1440), gap), 0, 1440)
        with self.assertRaises(KeyError):
            target_label({11: 1}, 0, 15)

    def test_episode_membership(self):
        r = dict.fromkeys(range(1000), 0)
        for m in (1, 6, 370, 380):
            r[m] = 1
        del r[375]
        self.assertEqual(wet_episodes(r), {1: 1, 6: 1, 370: 370, 380: 380})


if __name__ == "__main__":
    unittest.main()
