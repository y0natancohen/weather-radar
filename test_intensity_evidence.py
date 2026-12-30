"""Compare archived serving replays with the common intensity investigation."""

import json
import unittest
from pathlib import Path


def study(folder):
    return json.loads((Path(__file__).parent / "research" / folder / "results.json").read_text())


class IntensityEvidenceTest(unittest.TestCase):
    def test_shared_benchmark_and_serving_scores(self):
        evidence = study("81-wet-center")
        for folder, previous, key in (
            ("78-near-serving", "half_near", "pr68"),
            ("80-tapered", "spatial", "all_mean_taper"),
        ):
            replay = study(folder)
            self.assertEqual(replay["benchmark_sha256"], evidence["benchmark_sha256"])
            for field in ("target_id", "metric_id"):
                self.assertEqual(replay[field], evidence["contract"][field])
            for role, n in (("benchmark", 561), ("cutoff_fit", 656)):
                self.assertEqual(replay[role]["n"], n)
                self.assertEqual(evidence[role]["n"], n)
                for old, new in (("total_center", "v7"), (previous, key)):
                    self.assertAlmostEqual(
                        replay[role]["metrics"][old]["rps"],
                        evidence[role]["rows"][new]["rps"],
                        delta=1e-10,
                    )

    def test_selection_uses_benchmark_anchors_only(self):
        evidence = study("81-wet-center")
        self.assertEqual(evidence["contract"]["leads"], [0, 15, 30, 60])
        rows = evidence["benchmark"]["rows"]
        self.assertEqual(len(rows), 72)
        for row in rows.values():
            self.assertEqual(len(row["leads"]), 4)
            self.assertAlmostEqual(row["rps"], sum(row["leads"]) / 4, places=12)
        winner = min(rows, key=lambda k: rows[k]["rps"])
        self.assertEqual(winner, "soft25_mean_through")
        self.assertEqual(evidence["review"][winner], "pending_approval")
        for role in ("benchmark", "cutoff_fit"):
            rows = evidence[role]["rows"]
            self.assertGreater(rows[winner]["slices"]["burst15"], rows["v7"]["slices"]["burst15"])
