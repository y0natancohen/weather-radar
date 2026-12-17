import unittest
from copy import deepcopy

from calibration import horizon_models
from geometry import OVERLAY, radar_cell
from predictor import CONFIG, ChampionPredictor, load_predictor, validate_snapshot


def inputs(issue=1800):
    grid = {
        "version": 1,
        "issue_time": issue,
        "scan_time": issue - 600,
        "published_at": issue + 10,
        "grid": dict(OVERLAY, width=2, height=2, x0=460, y0=462),
        "model": CONFIG["grid"],
        "leads": [
            {
                "minutes": h,
                "target_time": issue + 60 * h,
                "experimental": h != 15,
                "wet_probability": [[0.1, 0.2], [0.3, 0.4]],
                "wet_shares": [0.1, 0.2, 0.3, 0.4],
            }
            for h in (0, 15, 30, 60)
        ],
    }
    coast = {
        "station": "coast",
        "issue_time": issue,
        "published_at": issue + 20,
        "model": CONFIG["coast"],
        "leads": [
            {"lead_minutes": h, "model": CONFIG["coast"], "wet_probability": p}
            for h, p in zip((15, 30, 60), (0.9, 0.7, 0.5))
        ],
    }
    return grid, coast


class PredictionTest(unittest.TestCase):
    def test_one_implementation_and_matching_thresholds(self):
        self.assertIsInstance(load_predictor(), ChampionPredictor)
        for changes in (
            {"predictor": "unknown"},
            {"predictor": "station_grid_v1"},
            {"grid": "different"},
            {"station": [464, 459]},
            {"model": ["a", "b"]},
            {"second": "other"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_predictor(dict(CONFIG, **changes))

    def test_factory_binds_selected_revision(self):
        predictor = load_predictor(dict(CONFIG, model="new_revision"))
        result = predictor.predict(*inputs(), 1850)
        self.assertEqual(result["model"], "new_revision")
        with self.assertRaises(ValueError):
            validate_snapshot(result)

    def test_only_the_coast_pixel_changes_and_only_in_future(self):
        grid, coast = inputs()
        original = deepcopy(grid)
        result = load_predictor().predict(grid, coast, 1840)
        self.assertEqual(CONFIG["station"], list(radar_cell(32.058, 34.7588)))
        self.assertEqual(result["model"], CONFIG["model"])
        self.assertEqual(result["coast_cell"], [1, 1])
        self.assertEqual(grid, original)
        self.assertEqual(result["leads"][0], original["leads"][0])
        cell = [0.1, 0.2, 0.3, 0.4]
        station = horizon_models()
        for row, expected in zip(result["leads"][1:], (0.9, 0.7, 0.5)):
            self.assertEqual(row["wet_probability"], [[0.1, 0.2], [0.3, expected]])
            self.assertEqual(row["wet_shares"], [[cell, cell], [cell, station[row["minutes"]][1]]])
        validate_snapshot(result)

    def test_spatial_intensities_preserve_station_distribution_and_all_neighbors(self):
        grid, coast = inputs()
        for row in grid["leads"]:
            row["wet_shares"] = [
                [[0, 0, 0, 1], [0, 0, 1, 0]],
                [[0, 1, 0, 0], [1, 0, 0, 0]],
            ]
        original = deepcopy(grid)
        result = load_predictor().predict(grid, coast, 1840)
        self.assertEqual(grid, original)
        self.assertEqual(result["leads"][0], grid["leads"][0])
        for row in result["leads"][1:]:
            expected = horizon_models()[row["minutes"]][1]
            self.assertEqual(row["wet_shares"], [
                [[0, 0, 0, 1], [0, 0, 1, 0]],
                [[0, 1, 0, 0], expected],
            ])
        without_station = load_predictor().predict(grid, None, 1950)
        self.assertEqual(without_station["leads"], original["leads"])

    def test_old_grid_cannot_be_rebranded_as_new_champion(self):
        grid, coast = inputs()
        grid["model"] = "regional_phase59_smooth"
        with self.assertRaisesRegex(ValueError, "Invalid grid revision"):
            load_predictor().predict(grid, coast, 1840)

    def test_other_issues_never_supply_station_values(self):
        grid, _ = inputs()
        predictor = load_predictor()
        for coast in (None, inputs(1500)[1]):
            result = predictor.predict(grid, coast, 1920)
            self.assertIsNone(result["coast_cell"])
            self.assertEqual(result["leads"], grid["leads"])

    def test_invalid_experts_never_degrade_silently(self):
        for value in [True, -1, 1.1, float("nan")]:
            grid, coast = inputs()
            coast["leads"][0]["wet_probability"] = value
            with self.assertRaises(ValueError):
                load_predictor().predict(grid, coast, 1830)
        for key, value in (("model", "stale"), ("station", "other"), ("published_at", 1900)):
            grid, coast = inputs()
            coast[key] = value
            with self.assertRaises(ValueError):
                load_predictor().predict(grid, coast, 1830)
        grid, coast = inputs()
        grid["leads"][1]["wet_probability"][1][1] = None
        with self.assertRaises(ValueError):
            load_predictor().predict(grid, coast, 1830)

    def test_invalid_snapshot_and_deadline(self):
        grid, coast = inputs()
        with self.assertRaises(ValueError):
            load_predictor().predict(grid, coast, 2100)
        snapshot = load_predictor().predict(grid, coast, 1830)
        for patch in (
            {"model": "other"},
            {"leads": []},
            {"coast_cell": [0, 1]},
            {"scan_time": 1800},
            {"grid": None},
            {"published_at": 1799},
        ):
            with self.assertRaises(ValueError):
                validate_snapshot(dict(snapshot, **patch))
