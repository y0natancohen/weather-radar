from __future__ import annotations

import unittest

import experiment as study


class Experiments(unittest.TestCase):
    def test_both_archives_reproduce_and_intersect(self):
        rows, _, split = study.replay()
        self.assertEqual(len(rows), 3648)
        self.assertEqual(sum(r.issue >= split for r in rows), 1644)
        self.assertEqual(sum(r.label > 0 for r in rows), 386)

    def test_gate_never_uses_later_labels_or_gap(self):
        split = 86400

        def row(issue, label, p):
            return study.Row(issue, 15, label, 0, {"a": p})

        earlier = [row(0, 0, 0.1), row(300, 1, 0.9)]
        # The +60 label of this issue overlaps the six-hour dry gap.
        boundary = row(split - 21600 - 3600, 1, 0.15)
        for y in (0, 1):
            rows = [*earlier, boundary, row(split, y, 0.2)]
            self.assertEqual(study.fitted(rows, split, "a"), 0.9)

    def test_five_class_score_measures_severity(self):
        self.assertEqual(study.errors([1.0, 0.0, 0.0, 0.0, 0.0], 4), [1.0] * 4)
        self.assertEqual(
            study.errors([0.0, 0.0, 0.8, 0.2, 0.0], 3), [0.0, 0.0, 0.8**2, 0.0]
        )

    def test_combinations_preserve_bounds(self):
        for g in [0.0, 0.05, 0.9, 1.0]:
            for c in [0.0, 0.5, 0.99, 1.0]:
                values = study.combine(g, c)
                self.assertEqual(values["grid"], g)
                self.assertEqual(values["coast"], c)
                self.assertTrue(all(0 <= p <= 1 for p in values.values()))

    def test_means_and_decisions_are_on_identical_labels(self):
        rows, readings, split = study.replay()
        report = study.panel(rows, readings, split)
        grid = report["scores"]["grid"]
        coast = report["scores"]["coast"]
        self.assertAlmostEqual(grid["mean"]["brier"], 0.1211588351)
        self.assertAlmostEqual(coast["mean"]["rps"], 0.0705296, places=5)
        self.assertEqual(coast[15]["decisions"]["fn"], 2)
        self.assertEqual(coast[15]["decisions"]["fp"], 85)
        self.assertEqual(coast[15]["release"]["fp"], 26)

    def test_a_tie_with_either_baseline_blocks_a_strict_win(self):
        def scores(loss):
            return {
                h: {
                    "brier": loss,
                    "rps": loss,
                    "absolute_bias": loss,
                    "cumulative": [loss] * 4,
                }
                for h in study.LEADS
            }

        scores_by_model = {
            "grid": scores(0.3),
            "coast": scores(0.2),
            "candidate": scores(0.15),
        }
        panels = {"benchmark": {"scores": scores_by_model}}
        self.assertTrue(study.passes(panels, "candidate"))
        scores_by_model["candidate"][60]["rps"] = 0.2
        self.assertFalse(study.passes(panels, "candidate"))

    def test_serving_station_distribution_matches_archived_future_pair_composition(
        self,
    ):
        from geometry import OVERLAY, radar_cell
        from predictor import CONFIG
        from test_predictor import v7_model

        predictor = v7_model()
        grid = study.archive(study.GRID, "grid", (0, *study.LEADS))
        coast = study.archive(study.COAST, "coast", study.LEADS)
        regional = dict(grid["issues"])
        x, y = radar_cell(32.058, 34.7588)
        models = study.horizon_models()
        matched = 0
        for issue, values in coast["issues"]:
            if issue not in regional:
                continue
            # Archived Now predates the release. It exercises pass-through only.
            base = {"issue_time": issue, "published_at": issue + 30}
            radar = {
                **base,
                "version": 1,
                "model": CONFIG["grid"],
                "station_radar_30": regional[issue][2],
                "motion": {str(h): [[.5]] for h in (5,10,20,25,35,40,45,50,55)},
                "scan_time": issue - 600,
                "grid": {**OVERLAY, "x0": x, "y0": y, "width": 1, "height": 1},
                "leads": [
                    {
                        "minutes": h,
                        "experimental": h != 15,
                        "target_time": issue + h * 60,
                        "wet_probability": [[p]],
                        "wet_shares": models[h][1] if h else [0.25] * 4,
                    }
                    for h, p in zip(grid["leads"], regional[issue], strict=True)
                ],
            }
            station = {
                **base,
                "model": coast["model"],
                "station": "coast",
                "leads": [
                    {"lead_minutes": h, "model": coast["model"], "wet_probability": p}
                    for h, p in zip(study.LEADS, values, strict=True)
                ],
            }
            actual = predictor.predict(radar, station, issue + 31)
            self.assertEqual(
                actual["leads"][0]["wet_probability"], [[regional[issue][0]]]
            )
            self.assertEqual(actual["coast_cell"], [0, 0])
            for h, p, row in zip(study.LEADS, values, actual["leads"][1:], strict=True):
                self.assertEqual(row["minutes"], h)
                if h == 30:
                    weight = 0.43068643150024627
                    p = (1 - weight) * p + weight * regional[issue][2]
                elif h == 60:
                    weight = 0.28895068330204615
                    p = 1 - ((1 - weight) * (1 - p) + weight * (1 - regional[issue][-1]))
                self.assertEqual(row["wet_probability"], [[p]])
                self.assertEqual(row["wet_shares"], models[h][1])
            matched += 1
        self.assertEqual(matched, 1228)
