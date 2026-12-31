import unittest
from copy import deepcopy
from unittest.mock import patch

from predictor import INTERMEDIATE, POLICY, station_input

from calibration import horizon_models
from geometry import OVERLAY, radar_cell
from predictor import CONFIG, ChampionPredictor, distribution, load_predictor, validate_snapshot


WEIGHTS = {30: 0.43068643150024627, 60: 0.28895068330204615}


def inputs(issue=1800):
    grid = {
        "version": 1,
        "station_radar_30": 0.4,
        "coast_motion": [0.1, 0.2, 0.3],
        "station_rate": [[.05, .15, .3, .5], [.1, .5, .2, .2]],
        "motion": {str(h): [[0.6, 0.7], [0.8, 0.9]] for h in INTERMEDIATE},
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


V7 = dict(CONFIG, predictor="station_grid_v7", model="tel_aviv_unified_v7")


def v7_inputs(issue=1800):
    grid, coast = inputs(issue)
    del grid["station_rate"], grid["coast_motion"]
    return grid, coast


def v7_model(config=V7):
    with patch.dict(POLICY["coast"], predictor=V7["predictor"]):
        return load_predictor(config)


class PredictionTest(unittest.TestCase):
    def test_one_implementation_and_matching_thresholds(self):
        self.assertIsInstance(load_predictor(), ChampionPredictor)
        for changes in (
            {"predictor": "unknown"},
            {"predictor": "station_grid_v1"},
            {"predictor": "station_grid_v2"},
            {"predictor": "station_grid_v3"},
            {"predictor": "station_grid_v4"},
            {"predictor": "station_grid_v5"},
            {"predictor": "station_grid_v6"},
            {"grid": "different"},
            {"station": [464, 459]},
            {"model": ["a", "b"]},
            {"second": "other"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_predictor(dict(CONFIG, **changes))

    def test_rejects_mismatched_policy_and_obsolete_pair(self):
        with patch.dict(POLICY["coast"], predictor="station_grid_v5"):
            with self.assertRaisesRegex(ValueError, "Coast thresholds do not match predictor"):
                load_predictor()
            with self.assertRaisesRegex(ValueError, "Unknown champion implementation"):
                load_predictor(dict(CONFIG, model="obsolete", predictor="station_grid_v5"))
        for invalid in ({}, dict(POLICY["grid"]["thresholds"], **{"15": float("nan")})):
            with patch.dict(POLICY["grid"], thresholds=invalid):
                with self.assertRaisesRegex(ValueError, "Threshold policy"):
                    load_predictor()

    def test_fallback_future_publication(self):
        _, coast = inputs()
        coast["model"] = "coast_learned_eight_group_blend"
        for row in coast["leads"]:
            row["model"] = coast["model"]
        coast["phase51"] = {"fallback_reason": "auxiliary_cache_missing"}
        with self.assertRaisesRegex(ValueError, "Coast fallback published in the future"):
            station_input(coast, 1819)

    def test_factory_binds_selected_revision(self):
        predictor = v7_model(dict(V7, model="new_revision"))
        result = predictor.predict(*v7_inputs(), 1850)
        self.assertEqual(result["model"], "new_revision")
        with self.assertRaises(ValueError):
            validate_snapshot(result, V7)

    def test_only_the_coast_pixel_changes_and_only_in_future(self):
        grid, coast = v7_inputs()
        original = deepcopy(grid)
        result = v7_model().predict(grid, coast, 1840)
        self.assertEqual(V7["station"], list(radar_cell(32.058, 34.7588)))
        self.assertEqual(result["model"], V7["model"])
        self.assertEqual(result["coast_cell"], [1, 1])
        self.assertEqual(grid, original)
        self.assertEqual(result["leads"][0], original["leads"][0])
        cell = [0.1, 0.2, 0.3, 0.4]
        row = result["leads"][1]
        self.assertEqual(row["wet_probability"], [[0.1, 0.2], [0.3, 0.9]])
        self.assertEqual(row["wet_shares"], [[cell, cell], [cell, horizon_models()[15][1]]])
        for row in result["leads"][2:]:
            self.assertEqual(row["wet_probability"][0], [0.1, 0.2])
            self.assertEqual(row["wet_probability"][1][0], 0.3)
            self.assertEqual(row["wet_shares"][0], [cell, cell])
            self.assertEqual(row["wet_shares"][1][0], cell)
            self.assert_blend(row, cell)
        validate_snapshot(result, V7)

    def assert_blend(self, row, regional):
        h = row["minutes"]
        w = WEIGHTS[h]
        coast = {30: 0.7, 60: 0.5}[h]
        wet = row["wet_probability"][1][1]
        self.assertAlmostEqual(wet, (1 - w) * coast + w * 0.4)
        for i, share in enumerate(horizon_models()[h][1]):
            self.assertAlmostEqual(
                wet * row["wet_shares"][1][1][i],
                (1 - w) * coast * share + w * 0.4 * regional[i],
            )

    def test_private_radar_only_used_at_matched_station(self):
        grid, coast = v7_inputs()
        grid["station_radar_30"] = .8
        predictor = v7_model()
        for station in (None, v7_inputs(1500)[1], coast):
            out = predictor.predict(grid, station, 1840)
            row = out["leads"][2]
            self.assertNotIn("station_radar_30", out)
            self.assertEqual(row["wet_probability"][0], [.1, .2])
            if station is coast:
                w = WEIGHTS[30]
                self.assertAlmostEqual(row["wet_probability"][1][1], (1-w)*.7 + w*.8)
                for k, s in enumerate(horizon_models()[30][1]):
                    self.assertAlmostEqual(row["wet_probability"][1][1]*row["wet_shares"][1][1][k],
                                           (1-w)*.7*s + w*.8*grid["leads"][2]["wet_shares"][k])
            else:
                self.assertEqual(row, grid["leads"][2])
            with self.assertRaisesRegex(ValueError, "Private station"):
                validate_snapshot(dict(out, station_radar_30=.8), V7)
        for value in (None, True, -1, float("nan"), 1.1):
            with self.assertRaisesRegex(ValueError, "private station"):
                predictor.predict(dict(grid, station_radar_30=value), coast, 1840)

    def test_either_expert_can_be_dry(self):
        for station, grid_wet in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            grid, coast = v7_inputs()
            grid["station_radar_30"] = grid_wet
            for lead, expert in zip(grid["leads"][2:], coast["leads"][1:]):
                lead["wet_probability"][1][1] = grid_wet
                expert["wet_probability"] = station
            for row in v7_model().predict(grid, coast, 1840)["leads"][2:]:
                h = row["minutes"]
                w = WEIGHTS[h]
                self.assertAlmostEqual(row["wet_probability"][1][1], (1 - w) * station + w * grid_wet)
                if not grid_wet or not station:
                    expected = grid["leads"][-1]["wet_shares"] if grid_wet else horizon_models()[h][1]
                    shares = row["wet_shares"]
                    local = shares if distribution(shares) else shares[1][1]
                    for i, value in enumerate(expected):
                        self.assertAlmostEqual(local[i], value)

    def test_spatial_intensities_preserve_station_distribution_and_all_neighbors(self):
        grid, coast = v7_inputs()
        for row in grid["leads"]:
            row["wet_shares"] = [
                [[0, 0, 0, 1], [0, 0, 1, 0]],
                [[0, 1, 0, 0], [1, 0, 0, 0]],
            ]
        original = deepcopy(grid)
        result = v7_model().predict(grid, coast, 1840)
        self.assertEqual(grid, original)
        self.assertEqual(result["leads"][0], grid["leads"][0])
        for row in result["leads"][1:]:
            expected = horizon_models()[row["minutes"]][1]
            if row["minutes"] in (30, 60):
                self.assert_blend(row, [1, 0, 0, 0])
            else:
                self.assertEqual(row["wet_shares"][1][1], expected)
            self.assertEqual(row["wet_shares"][0], [[0, 0, 0, 1], [0, 0, 1, 0]])
            self.assertEqual(row["wet_shares"][1][0], [0, 1, 0, 0])
        without_station = v7_model().predict(grid, None, 1950)
        self.assertEqual(without_station["leads"], original["leads"])

    def test_half_motion_uses_the_final_station_mass_and_unchanged_neighbors(self):
        grid, coast = inputs()
        model = load_predictor()
        for expert in (None, coast):
            result = model.predict(grid, expert, 1840)
            self.assertNotIn("motion", result)
            self.assertEqual(set(result["intermediate"]), set(map(str, INTERMEDIATE)))
            for h in INTERMEDIATE:
                with self.subTest(h=h, fused=expert is not None):
                    before = max(r["minutes"] for r in result["leads"] if r["minutes"] < h)
                    after = min(r["minutes"] for r in result["leads"] if r["minutes"] > h)
                    anchors = {r["minutes"]: r["wet_probability"][1][1] for r in result["leads"]}
                    expected = ((after-h)*anchors[before]+(h-before)*anchors[after])/(after-before)
                    actual = result["intermediate"][str(h)]
                    self.assertAlmostEqual(actual[1][1], (expected + .9) / 2)
                    self.assertAlmostEqual(actual[0][0], .35)
            with self.assertRaises(ValueError):
                validate_snapshot(dict(result, motion=grid["motion"]))

    def test_motion_and_champion_require_all_nine_finite_grids(self):
        grid, coast = inputs()
        model = load_predictor()
        snapshot = model.predict(grid, coast, 1840)
        anchors = dict(snapshot)
        del anchors["intermediate"]
        with self.assertRaisesRegex(ValueError, "Missing five-minute"):
            validate_snapshot(anchors)
        for bad in (None, {}, dict(grid["motion"], extra=[[0]]),
                    {**grid["motion"], "5": [[.5]]},
                    {**grid["motion"], "55": [[True, 1], [0, .5]]},
                    {**grid["motion"], "25": [[.7, .1], [0, float("nan")]]}):
            with self.assertRaises(ValueError):
                model.predict(dict(grid, motion=bad), coast, 1840)
            with self.assertRaises(ValueError):
                validate_snapshot(dict(snapshot, intermediate=bad))

    def test_old_grid_cannot_be_rebranded_as_new_champion(self):
        grid, coast = inputs()
        grid["model"] = "regional_phase59_smooth"
        with self.assertRaisesRegex(ValueError, "Invalid grid revision"):
            load_predictor().predict(grid, coast, 1840)

    def test_other_issues_never_supply_station_values(self):
        grid, _ = v7_inputs()
        predictor = v7_model()
        for coast in (None, v7_inputs(1500)[1]):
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
        with self.assertRaisesRegex(ValueError, "outside publication window"):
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


class CoastMotionTest(unittest.TestCase):
    def test_motion_is_mandatory_private_and_bound_to_this_revision(self):
        model = load_predictor()
        grid, coast = inputs()
        for invalid in ([], [0.1, 0.2], [0.1, 0.2, True], [0.1, 0.2, float("nan")], [1, 0, 1, 0]):
            with self.assertRaisesRegex(ValueError, "Coast motion"):
                model.predict(dict(grid, coast_motion=invalid), coast, 1850)
        snapshot = model.predict(grid, None, 1850)
        self.assertNotIn("coast_motion", snapshot)
        with self.assertRaisesRegex(ValueError, "Private"):
            validate_snapshot(dict(snapshot, coast_motion=grid.pop("coast_motion")))
        for station in (coast, None):
            with self.assertRaisesRegex(ValueError, "Coast motion"):
                model.predict(grid, station, 1850)
        for config in (dict(CONFIG, model="other"), dict(CONFIG, predictor="station_grid_v7")):
            with self.assertRaisesRegex(ValueError, "must match"):
                load_predictor(config)
