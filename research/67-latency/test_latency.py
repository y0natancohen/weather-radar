import json
import unittest
from unittest.mock import patch

import latency as study
import numpy as np


class TestLatency(unittest.TestCase):
    def test_consistent_holdouts(self):
        report = json.loads((study.HERE / "results.json").read_text())
        self.assertEqual(
            report["holdout_scheduled"], report["holdout"] + report["holdout_missed"]
        )
        self.assertEqual(
            report["issues"],
            sum(report[k] for k in ("fit", "gap", "holdout", "missed")),
        )
        for h, combined in report["all"]["leads"].items():
            strict, late = [report[k]["leads"][h] for k in ("strict", "delayed")]
            self.assertEqual(strict["n"] + late["n"], combined["n"])
            self.assertEqual(
                strict["metrics"]["nominal"]["brier"],
                strict["metrics"]["adjusted"]["brier"],
            )
            for name, metric in combined["metrics"].items():
                a, b = strict["metrics"][name], late["metrics"][name]
                for count in ("tp", "fp", "fn", "tn"):
                    self.assertEqual(metric[count], a[count] + b[count])
                self.assertEqual(metric["tp"] + metric["fn"], combined["wet"])
                self.assertEqual(metric["threshold"], a["threshold"])
                self.assertEqual(metric["threshold"], b["threshold"])
                self.assertAlmostEqual(
                    metric["brier"] * combined["n"],
                    a["brier"] * strict["n"] + b["brier"] * late["n"],
                )

    def test_receipt_cutoff(self):
        t = 6000
        rows = {str(t - age * 60): [(t - 1, str(age))] for age in (10, 15, 20, 25, 30)}
        rows[str(t - 600)] = [(t + 1, "future")]
        rows[str(t - 900)] += [(t, "revised"), (t + 1, "future")]
        self.assertEqual(
            study.radar.freshest(rows, t), (1, ("30", "25", "20", "revised"))
        )
        del rows[str(t - 1800)]
        self.assertIsNone(study.radar.freshest(rows, t))

    def test_older_slot_must_have_its_own_receipts(self):
        t = 6000
        for age in (5, 25, 30):
            previous = t - age * 60
            ledger = {
                str(previous - k * 60): [(previous, str(k))] for k in (10, 15, 20, 25)
            }
            expected = previous if age < 30 else None
            self.assertEqual(study.previous_slot(ledger, t), expected)
            ledger[str(previous - 600)] = [(previous + 1, "late")]
            self.assertIsNone(study.previous_slot(ledger, t))

    def test_gap_and_missing_label(self):
        t = 86400
        end = t - 6 * 3600
        data = {
            "holdout_start": t,
            "minutes": [
                [s, 0] for s in range(end - 3600, t + 3600, 60) if s != t + 15 * 60
            ],
        }
        fit, hold, labels = study.split_labels(
            data, np.array([end - 63 * 60, end - 62 * 60, t])
        )
        np.testing.assert_array_equal(fit, [True, False, False])
        np.testing.assert_array_equal(hold, [False, False, True])
        np.testing.assert_array_equal(labels[-1], [-1, 0, -1])
        data["minutes"][100][1] = 0.1
        with self.assertRaises(ValueError):
            study.split_labels(data, np.array([t]))

    def test_fit_ignores_future_labels_and_features(self):
        p = np.linspace(0.01, 0.98, 40)
        train = np.arange(40) < 20
        x = np.arange(40, dtype=float)
        y = x % 2 == 0
        before = study.residual(p, x, y, train)
        y[20:] = ~y[20:]
        x[23:] = 1e6
        after = study.residual(p, x, y, train)
        np.testing.assert_array_equal(before[:23], after[:23])
        self.assertEqual(
            study.evaluate(before, y, train, ~train)["threshold"],
            study.evaluate(after, y, train, ~train)["threshold"],
        )

    def test_projection_steps(self):
        radar = study.radar
        learned = radar.regional.learned
        frames = []
        for k in range(4):
            mask = np.zeros((328, 328), np.uint8)
            mask[150:163, 142 + k : 159 + k] = 1
            frames.append((mask, mask * 8))
        radar.grid.live.cv2.setNumThreads(1)
        with (
            patch.object(
                learned.tr, "trajectory", wraps=learned.tr.trajectory
            ) as steps,
            patch.object(
                radar.grid.live, "features", wraps=radar.grid.live.features
            ) as projected,
        ):
            p = radar.predict(frames, 3)
            self.assertTrue(all(0 <= v <= 1 for v in p))
            self.assertEqual(projected.call_args.args[1], (5, 8, 11, 17))
            self.assertEqual(
                [tuple(c.args[1]) for c in steps.call_args_list],
                [(11,), (17,), (8, 11, 17), (8, 11, 17)],
            )
        self.assertEqual(learned.STEPS, (5, 8, 14))
        with self.assertRaises(ValueError):
            radar.predict(frames, 4)

    def test_forecast_windows(self):
        forecasts = [["onshore", 200], ["offshore", 300]]
        rows = [("gfs", key, 3600, t, {"prior": key}) for key, t in forecasts]
        sources = next(iter(study.cal.revisions(rows, [200])))
        self.assertIn(("onshore", 3600), sources["gfs"])
        self.assertNotIn(("offshore", 3600), sources["gfs"])


if __name__ == "__main__":
    unittest.main()
