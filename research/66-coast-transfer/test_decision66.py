import json
import unittest
from unittest.mock import patch

import decision66 as decision


class DecisionTest(unittest.TestCase):
    def test_only_matched_30_threshold_changes(self):
        expected = json.loads(
            (decision.HERE.parent / "unified/thresholds-v3.json").read_bytes()
        )
        expected["coast"]["thresholds"]["30"] = 0.45215309234592205
        expected["coast"]["predictor"] = "station_grid_v4"
        self.assertEqual(decision.release(), expected)
        self.assertEqual(
            expected,
            json.loads(
                (decision.HERE.parent / "unified/thresholds-v4.json").read_bytes()
            ),
        )

    def test_exclude_incomplete_targets_and_reproduce_counts(self):
        replay, rows = decision.archive()
        self.assertEqual(len(replay["issues"]), 636)
        self.assertEqual(len(rows), 626)
        self.assertEqual(sum(wet for _, _, wet in rows), 62)
        self.assertEqual(len({t for t, _ in replay["issues"]}), 636)
        counts = decision.counts([(p, wet) for _, p, wet in rows], 0.45215309234592205)
        self.assertEqual((counts["tp"], counts["fp"], counts["fn"]), (46, 26, 16))

    def test_reject_duplicate_supplement(self):
        load = decision.study.load_archive

        def duplicate(path):
            data = load(path)
            if path == decision.RECENT:
                data["rows"].insert(0, data["rows"][0])
            return data

        with (
            patch.object(decision.study, "load_archive", side_effect=duplicate),
            self.assertRaisesRegex(ValueError, "Overlapping"),
        ):
            decision.archive()

    def test_ties_and_losses_never_qualify(self):
        for p in (0.3, 0.4):
            with self.assertRaisesRegex(ValueError, "No receipt"):
                decision.receipt([(0.3, p, False)], 0.5)
