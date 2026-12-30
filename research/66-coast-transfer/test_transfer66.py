import json
import unittest

import numpy as np
import transfer66 as study


class TransferTest(unittest.TestCase):
    def test_direction_uses_only_forecasts_and_clips_weights(self):
        c = np.array([0.7, 0.3, 0.8, 0.5])
        r = np.array([0.2, 0.6, 0.4, 0.9])
        y = np.array([1.0, 1.0, 1.0, 1.0])
        opts = study.configurations(30, c, r, y)
        self.assertEqual(opts["direction"], (0, 1))
        np.testing.assert_allclose(study.mix(c, r, opts["direction"]), np.maximum(c, r))
        self.assertEqual(opts["half"][0], opts["fitted"][0] / 2)
        with self.assertRaisesRegex(ValueError, "disagreement"):
            study.weight(c, c, y)

    def test_equal_target_interpolation_preserves_v3_at_60(self):
        before, station, regional = study.fifty_inputs(0.1, 0.4, 0.7, 0.9)
        self.assertAlmostEqual(
            before,
            (0.1 + 2 * (0.4 * 0.7357862023507722 + 0.9 * 0.2642137976492278)) / 3,
        )
        self.assertAlmostEqual(station, 0.3)
        self.assertAlmostEqual(regional, 2.5 / 3)

    def test_all_receipts_reproduce_served_60_and_short_lead_results(self):
        reference = json.loads((study.HERE / "results.json").read_bytes())
        receipt = json.loads(
            (study.HERE.parent / "65-coast60/decision.json").read_bytes()
        )
        coast = study.load_archive(study.MOTION / "coast.json.gz")
        times, station, radar, gauge = study.receipts(coast)
        self.assertEqual(len(times), 569)
        for j, h in enumerate(study.LEADS):
            rows = reference[str(h)]
            options = {k: v["weights"] for k, v in rows.items()}
            replay = study.panel(
                h,
                times,
                coast["holdout_start"],
                gauge,
                station[:, j],
                *radar[h],
                options,
            )
            for model, report in replay.items():
                for key in ("all", "holdout"):
                    self.assertAlmostEqual(
                        report[key]["brier"], rows[model][key]["brier"]
                    )
                    self.assertAlmostEqual(report[key]["rps"], rows[model][key]["rps"])
                    if h == 60 and model == "phase65":
                        self.assertAlmostEqual(
                            report[key]["brier"], receipt["receipt"][key]["blend"]
                        )
                self.assertEqual(
                    report["holdout"]["alerts"], rows[model]["holdout"]["alerts"]
                )

    def test_incomplete_outcome_cannot_be_dry(self):
        with self.assertRaisesRegex(ValueError, "Missing centered"):
            study.panel(30, np.array([3600]), 7200, {}, None, None, None, {})

    def test_interpolated_50_uses_current_issue_and_complete_target_minutes(self):
        report = json.loads((study.HERE / "results.json").read_bytes())
        coast = study.load_archive(study.MOTION / "coast.json.gz")
        times, station, radar, gauge = study.receipts(coast)
        pairs = []
        for i, t in enumerate(times.tolist()):
            target = study.observed(gauge, t + 50 * 60, unit=60)
            if target is None:
                continue
            p60 = study.wet60(station[i, 2], radar[60][0][i])
            p30 = station[i, 1] + 0.43068643150024627 * (
                radar[30][0][i] - station[i, 1]
            )
            pairs.append(((p30 + 2 * p60) / 3, target > 0))
        self.assertEqual(len(pairs), 567)
        self.assertEqual(sum(y for _, y in pairs), 47)
        self.assertAlmostEqual(
            sum((p - y) ** 2 for p, y in pairs) / len(pairs),
            report["50"]["scores"]["transfer30_fitted"]["all"],
        )

    def test_conflicting_gauge_rejected(self):
        coast = study.load_archive(study.MOTION / "coast.json.gz")
        times, _, _, _ = study.receipts(coast)
        readings = dict(coast["minutes"])
        readings[int(times[0]) + 15 * 60] += 1
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            study.receipts(dict(coast, minutes=list(readings.items())))
