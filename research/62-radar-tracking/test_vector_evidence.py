"""Quantitative checks for landmark selection, endpoint scores and uncertainty."""

import json
import unittest
import warnings
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import uncertainty as u
import vectors as v
from inventory import minute
from PIL import Image


class LandmarkTests(unittest.TestCase):
    def test_components_and_anchor_boundaries(self):
        rank = np.zeros((328, 328), np.uint8)
        rank[1:4, 1:4] = 4
        rank[10, 10:18] = 5
        rank[20, :64] = 5
        rank[30:95, 30] = 5
        rank[95:104, 95:104] = np.eye(9, dtype=np.uint8) * 5
        rank[227:230, 227:230] = 5
        rank[260:263, -3:] = 5
        cells = v.cores(rank)
        self.assertEqual(
            [c.xy.tolist() for c in cells],
            [[31.5, 20], [99, 99], [228, 228], [326, 261]],
        )
        self.assertEqual([c.edge for c in cells], [True, False, False, True])
        self.assertEqual(cells[1].shape, {(i, i) for i in range(-4, 5)})
        self.assertEqual(v.anchors(cells), [1, 2])
        for xy in ([98.9, 120], [140, 229]):
            self.assertEqual(v.anchors([v.Core(np.array(xy), set(), False)]), [])

    def test_clipping_on_both_latitude_edges_and_last_pixel(self):
        image = np.zeros((328, 328), np.uint8)
        image[:3, 25:28] = image[-3:, 25:28] = image[1:4, 40:43] = 8
        self.assertEqual(
            {int(c.xy[1]): c.edge for c in v.cores(image)},
            {1: True, 326: True, 2: False},
        )
        path = v.march(np.ones((2, 328, 328), int), [[326, 326]])
        np.testing.assert_equal(path[0, 0], [327, 327])
        self.assertTrue(np.isnan(path[0, 1]).all())

    def test_lost_landmark_does_not_reappear_after_a_blank_scan(self):
        full = np.zeros((328, 328), np.uint8)
        full[130:133, 140:143] = 5
        cells = v.cores(full)
        path, reason = v.annotate(cells, [np.zeros_like(full), full])
        self.assertEqual(reason, ["lost"])
        self.assertEqual(path, [[[141, 131]]])
        _, reason = v.annotate(cells, [full])
        self.assertEqual(reason, ["gap"])

    def test_dice_distance_and_mutual_margin(self):
        def cell(shift=0, overlap=20, edge=False):
            return v.Core(
                np.array([shift, 0]), set(range(20 - overlap, 40 - overlap)), edge
            )

        source = [cell()]
        self.assertEqual(v.link(source, [cell(14, 11)]), ({0: 0}, {}))
        for bad in (cell(14.01), cell(1, 10)):
            self.assertEqual(v.link(source, [bad]), ({}, {0: "lost"}))
        self.assertEqual(v.link(source, [cell(edge=True)]), ({}, {0: "edge"}))
        self.assertEqual(v.link(source, [cell(2, 18), cell(12)]), ({0: 1}, {}))
        self.assertEqual(
            v.link([cell(2, 18), cell(12)], source), ({1: 0}, {0: "ambiguous"})
        )
        near_tie = [cell(2, 19), cell(12)]
        self.assertEqual(v.link(source, near_tie), ({}, {0: "ambiguous"}))
        self.assertEqual(
            v.link(near_tie, source), ({}, {0: "ambiguous", 1: "ambiguous"})
        )

    def test_march_resamples_at_fractional_positions_and_censors_exits(self):
        flow = np.zeros((2, 328, 328), np.float32)
        flow[0, :, 100:103] = [0.5, 1.5, 0.5]
        flow[1] = -1
        path = v.march(flow, [[100, 20], [100, 1]])
        np.testing.assert_allclose(path[0, :3], [[100.5, 19], [101.5, 18], [102.5, 17]])
        np.testing.assert_equal(path[1, 0], [100.5, 0])
        self.assertTrue(np.isnan(path[1, 1:]).all())
        flow[1, 1, 1] = np.nan
        for invalid in (flow, flow[:, :-1]):
            with self.assertRaisesRegex(
                ValueError, r"^expected finite \[dx, dy\] fields on the radar crop$"
            ):
                v.march(invalid, [[100, 20]])


class EndpointTests(unittest.TestCase):
    def test_motion_cutoff_includes_exact_tolerance(self):
        positions = np.array([2 - 1e-8, 2 - 2e-8])
        truth = np.zeros((2, 2, 2))
        truth[:, 1, 0] = positions
        result = v.errors(truth[:, 1:], truth, 1)
        np.testing.assert_equal(result["moving"], [True, False])

    def test_bias_signed_components_and_path_error(self):
        truth = np.array([[[164, 164], [166, 164], [168, 164]]])
        estimate = np.array([[[165, 164], [166, 161]]])
        e = v.errors(estimate, truth, 2)
        # Inverse Mercator at the pixel centers, with longitude scaled at mean latitude.
        east, north, target = 1222.38253, 1803.64354, 2444.98203
        speed = (np.hypot(east, north) - target) / 600
        expected = {
            "px": np.sqrt(13),
            "km": np.hypot(east - target, north) / 1000,
            "ade_px": (1 + np.sqrt(13)) / 2,
            "along": east - target,
            "cross": -north,
            "speed": speed,
            "mae": -speed,
            "deg": np.degrees(np.arctan2(north, east)),
            "predicted_px": np.sqrt(13),
        }
        for key, value in expected.items():
            self.assertAlmostEqual(e[key][0], value, places=5, msg=key)
        self.assertFalse(e["within30"][0])

    def test_angular_threshold_cross_track_sign_and_censored_statistics(self):
        truth = np.array([[[0.0, 164], [0, 162]]] * 7)
        truth[4:, 1, 1] = 163
        east, north = v.east_north(truth[0, 0], np.array([1, 162]))
        x = north * np.tan(np.radians([30, 30.5])) / east
        pred = np.array(
            [
                [x[0], 162],
                [x[1], 162],
                [1e-4, 164],
                [328, 164],
                [2, 164],
                [4, 164],
                [np.nan, np.nan],
            ]
        )
        errors = v.errors(pred[:, None], truth, 1)
        np.testing.assert_equal(
            errors["within30"], [True, False, False, False, False, False, False]
        )
        np.testing.assert_allclose(errors["cross"][:2], x * east)
        summary = v.summarize(errors, errors["moving"])
        self.assertEqual(summary["lost"], 1)
        self.assertEqual(summary["slow_lost"], 1)
        self.assertEqual(summary["slow_pred_px"], 3)
        self.assertEqual(summary["deg_90"], 78.1)
        self.assertEqual(summary["px_50"], round(float(x[1]), 5))
        self.assertEqual(v.angle(np.array([1, -1]), np.array([-1, -1])), 90)

    def test_paired_bootstrap_for_small_gains_and_one_event(self):
        events = np.arange(11)
        truth = np.array([[[100, 100], [103, 100]]] * len(events))
        baseline = v.errors(truth[:, 1:], truth, 1)
        candidate = v.errors(truth[:, 1:], truth, 1)
        self.assertFalse(v.compare(candidate, baseline, events)["proxy_gate"])
        baseline["km"] = np.sqrt(events + 1) / 4
        candidate["km"] = baseline["km"] / 2
        gains = baseline["km"] / 2
        draws = np.random.default_rng(62).integers(
            len(events), size=(5000, len(events))
        )
        ci = np.quantile(gains[draws].mean(axis=1), [0.025, 0.975])
        result = v.compare(candidate, baseline, events)
        self.assertTrue(result["proxy_confidence"])
        self.assertEqual(result["bootstrap_valid"], 1)
        np.testing.assert_equal(result["gain_ci_km"], ci.round(5))
        self.assertEqual(result["min_loo_km"], round(gains[:-1].mean(), 5))
        self.assertEqual(result["event_km"], round(gains.mean(), 5))
        self.assertEqual(result["lk_km"], round(2 * gains.mean(), 5))
        single = v.compare(candidate, baseline, np.zeros_like(events))
        self.assertIsNone(single["min_loo_km"])

    def test_paired_event_medians_and_deletion(self):
        truth = np.array([[[100, 100], [102, 100]]] * 6)
        baseline = v.errors(truth[:, 1:], truth, 1)
        candidate = v.errors(truth[:, 1:], truth, 1)
        baseline["km"] = np.array([4, 10, 5, 1, 99, 9])
        candidate["km"] = np.array([1, 7, 2, 3, 99, 9])
        candidate["valid"][4] = False
        baseline["valid"][5] = False
        result = v.compare(candidate, baseline, np.array(list("aaabcd")))
        self.assertEqual(result["paired"], 4)
        self.assertEqual(result["events"], 2)
        self.assertEqual(result["event_km"], 2.5)
        self.assertEqual(result["lk_km"], 3)
        self.assertEqual(result["gain_ci_km"], [-2, 3])
        self.assertEqual(result["min_loo_km"], -2)
        self.assertEqual(result["worst_event"], "b")
        self.assertEqual(result["coverage"], 0.83333)
        self.assertFalse(result["proxy_gate"])

    def test_proxy_gate_thresholds_are_jointly_required(self):
        truth = np.array([[[100, 100], [104, 100]]] * 20)
        baseline = v.errors(truth[:, 1:], truth, 1)
        baseline["km"][:] = 20

        def check(value, *, lost=0, tail=None, failed_angle=False):
            candidate = v.errors(truth[:, 1:], truth, 1)
            candidate["km"][:] = value
            candidate["valid"][:lost] = False
            if tail is not None:
                candidate["km"][-3:] = tail
            candidate["within30"][0] = not failed_angle
            return v.compare(candidate, baseline, np.arange(20))["proxy_gate"]

        self.assertTrue(check(19, lost=1))
        self.assertTrue(check(10, tail=21))
        self.assertFalse(check(19.01))
        self.assertFalse(check(10, lost=2))
        self.assertFalse(check(10, tail=21.01))
        self.assertFalse(check(10, failed_angle=True))

    def test_proxy_tail_uses_the_90th_percentile_on_both_sides(self):
        truth = np.array([[[100, 100], [104, 100]]] * 20)
        baseline = v.errors(truth[:, 1:], truth, 1)
        candidate = v.errors(truth[:, 1:], truth, 1)
        # For 20 pairs p90 interpolates 10% into the gap between ranks 18 and 19.
        for ref, trial, passed in (
            ([2] * 20, [1] * 18 + [8] * 2, True),
            ([2] * 18 + [6] * 2, [1] * 17 + [3] * 3, False),
        ):
            baseline["km"][:] = ref
            candidate["km"][:] = trial
            result = v.compare(candidate, baseline, np.arange(20))
            self.assertEqual(result["proxy_gate"], passed)

    def test_gain_interval_touching_zero_blocks_confidence(self):
        truth = np.array([[[100, 100], [104, 100]]] * 10)
        baseline = v.errors(truth[:, 1:], truth, 1)
        candidate = v.errors(truth[:, 1:], truth, 1)
        baseline["km"][:] = 2
        candidate["km"][:] = [1] * 2 + [2] * 8
        result = v.compare(candidate, baseline, np.arange(10))
        self.assertTrue(result["proxy_gate"])
        self.assertEqual(result["gain_ci_km"][0], 0)
        self.assertGreater(result["min_loo_km"], 0)
        self.assertFalse(result["proxy_confidence"])

    def test_zero_leave_one_out_gain_blocks_confidence_despite_positive_draws(self):
        events = np.arange(10)
        truth = np.array([[[100, 100], [104, 100]]] * len(events))
        baseline = v.errors(truth[:, 1:], truth, 1)
        candidate = v.errors(truth[:, 1:], truth, 1)
        candidate["km"][:] = 0.5
        baseline["km"][:] = np.nextafter(0.5, 1.0)
        baseline["km"][0] = 20.5
        # Every bootstrap draw improves, but the small gains vanish when
        # summed with the largest before subtracting it for the deletion check.
        gains = baseline["km"] - candidate["km"]
        self.assertTrue((gains > 0).all())
        self.assertEqual(gains.sum() - gains.max(), 0)
        result = v.compare(candidate, baseline, events)
        self.assertTrue(result["proxy_gate"])
        self.assertEqual(result["min_loo_km"], 0)
        self.assertFalse(result["proxy_confidence"])

    def test_proxy_confidence_requires_ten_paired_storms_even_with_many_links(self):
        events = np.repeat(np.arange(10), 5)
        truth = np.array([[[100, 100], [104, 100]]] * len(events))
        baseline = v.errors(truth[:, 1:] + [2, 0], truth, 1)
        candidate = v.errors(truth[:, 1:] + [1, 0], truth, 1)
        self.assertTrue(v.compare(candidate, baseline, events)["proxy_confidence"])
        baseline["valid"][events == 9] = False
        result = v.compare(candidate, baseline, events)
        self.assertEqual((result["paired"], result["events"]), (45, 9))
        self.assertGreater(result["gain_ci_km"][0], 0)
        self.assertTrue(result["proxy_gate"])
        self.assertFalse(result["proxy_confidence"])


class SceneTests(unittest.TestCase):
    def test_texture_resolution_contrast_and_intensity_change(self):
        scenes = {
            name: (seeds[0], end)
            for name, seeds, _, end in v.fixtures(np.ones((65, 65)))
        }
        blob = scenes["blob-0-0"][0]
        band = scenes["band-0-0"][0]
        self.assertEqual(blob.shape, (65, 65))
        self.assertEqual(blob[21, 38], 1)
        self.assertEqual(blob[32, 38], 10)
        self.assertEqual(band.shape, (65, 65))
        np.testing.assert_equal(
            blob[[32, 32, 41, 27, 27, 22], [32, 26, 32, 38, 33, 38]],
            [14, 5, 5, 9, 15, 6],
        )
        np.testing.assert_equal(band[[32, 36, 35, 38], [32, 32, 40, 49]], [7, 0, 4, 7])
        np.testing.assert_array_equal(
            scenes["weak"][0], (blob > 0).astype(int), strict=True
        )
        for name, scale in (("grow", 1.5), ("fade", 0.5)):
            seed, end = scenes[name]
            self.assertIsNone(end)
            np.testing.assert_equal(seed[3], blob)
            np.testing.assert_allclose(seed[13], blob * scale)

    def test_tracks_have_signed_motion_at_prescribed_scan_times(self):
        scenes = {
            name: (paths, end) for name, _, paths, end in v.fixtures(np.zeros((65, 65)))
        }

        def point(case, index):
            return scenes[case][0][0][index]

        np.testing.assert_allclose(point("patch-5-90", 0), [149, 164])
        np.testing.assert_allclose(point("band-2-0", 20), [164, 130])
        np.testing.assert_allclose(point("weak", 6), [170, 161])
        np.testing.assert_allclose(point("accelerate", 13), [206, 178.7])
        np.testing.assert_allclose(point("rotate", 13), [185.612092, 197.658839])
        np.testing.assert_equal(point("exit", 8), [328, 164])
        self.assertEqual(scenes["exit"][1], 5)
        for name, x in (("parallel", 173), ("opposing", 155)):
            np.testing.assert_equal(
                [path[6] for path in scenes[name][0]], [[173, 111], [x, 217]]
            )

    def test_render_rotation_and_identity_loss_on_second_future_scan(self):
        seed = np.zeros((65, 65))
        seed[32, 52] = 16
        path = np.full((21, 2), [123, 144])
        rotated = v.render([seed], [path], 18, "rotate")
        y, x = np.indices(rotated.shape)
        center = [np.average(a, weights=rotated) for a in (x, y)]
        np.testing.assert_allclose(
            center, [123 + 20 * np.cos(1.5), 144 + 20 * np.sin(1.5)], atol=0.1
        )
        seed[32, 52] = 19
        seed[32, 32] = -2
        for name, expected in (("vanish", []), ("split", [131, 155])):
            before = v.render([seed], [path], 4, name)
            self.assertEqual(before.dtype, np.float32)
            self.assertEqual(before[144, 143], 16)
            self.assertEqual(before.sum(), 16)
            after = v.render([seed], [path], 5, name)
            np.testing.assert_equal(np.flatnonzero(after[144]), expected)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.root / "vectors"
        self.out.mkdir()
        (self.root / "decoded").mkdir()
        self.enterContext(patch.object(v, "DATA", self.root))
        self.enterContext(patch.object(v, "OUT", self.out))
        self.enterContext(patch.object(u, "OUT", self.root))

    def scan(self, x, t):
        rank = np.zeros((328, 328), np.uint8)
        rank[126:133, x - 3 : x + 4] = 9
        # LK outlier detection needs several distinct velocities outside the landmark area.
        step = max(-3, min(0, (x - 130) // 2))
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                y, col = 55 + i * (26 + step), 140 + j * (26 + step)
                rank[y : y + 7, col : col + 7] = 5
        # A weak translating band sets the global shift without creating more rank-5 cores.
        rank[
            240:300, x + np.array([0, 2, 7, 11, 13, 19, 26, 29, 37, 41, 47, 50, 55])
        ] = 1
        sha = sha256(rank).hexdigest()
        rank.tofile(self.root / "decoded" / f"{sha}.bin")
        return {"t": t, "sha": sha, "active": True, "area": 49}

    def test_sampling_stratifies_events_and_respects_spacing(self):
        index, groups = {}, {}
        sample = self.scan(130, 0)
        for event in range(18):
            for offset in range(0, 181, 15):
                key = f"{event:02}-{offset:03}"
                index[key] = {**sample, "t": offset, "area": 100 + event}
                groups[key] = 17 - event
        chosen = v.sample(index, groups, dense=False)
        self.assertEqual(chosen, v.sample(index, groups, dense=False))
        strata = [(17 - event) // 6 for event in chosen]
        self.assertEqual(strata, [0, 1, 2] * 4)
        unavailable = next(iter(chosen))
        blank = self.scan(20, 0)
        for key, event in groups.items():
            if event == unavailable:
                index[key]["sha"] = blank["sha"]
        replacement = v.sample(index, groups, dense=False)
        self.assertNotIn(unavailable, replacement)
        self.assertEqual(len(replacement), 12)
        for stamps in chosen.values():
            self.assertEqual(len(stamps), 5)
            self.assertTrue(np.all(np.diff([index[s]["t"] for s in stamps]) >= 30))
        cases = [
            sample,
            self.scan(20, 15),
            {**sample, "t": 20},
            {**sample, "active": False},
        ]
        self.assertEqual(
            v.sample(dict(enumerate(cases)), dict.fromkeys(range(4), "a"), dense=True),
            {"a": [0]},
        )

    def test_evidence_has_a_canonical_encoding_and_rejects_nonfinite_scores(self):
        path = self.root / "scores.json"
        v.write(path, {"z": 1, "a": 2})
        self.assertEqual(path.read_text(), '{\n  "a": 2,\n  "z": 1\n}\n')
        with self.assertRaises(ValueError):
            v.write(path, {"z": float("nan")})

    def test_sparse_sample_fills_from_other_strata_until_cap_or_exhaustion(self):
        blank = self.scan(20, 0)
        active = self.scan(130, 0)
        for available in (0, 9, 14):
            with self.subTest(available=available):
                index = {
                    i: {**(active if i < available else blank), "area": i + 100}
                    for i in range(21)
                }
                chosen = v.sample(index, {i: i for i in index}, dense=False)
                self.assertEqual(len(chosen), min(12, available))
                self.assertTrue(set(chosen) <= set(range(available)))

    def test_blind_sheet_labels_exactly_four_five_minute_scans(self):
        scans = [np.zeros((328, 328), np.uint8)] * 5
        with patch.object(v.ImageDraw.ImageDraw, "text", autospec=True) as text:
            v.sheet(self.root / "blind.png", scans, [164, 164])
        with Image.open(self.root / "blind.png") as panel:
            self.assertEqual(panel.getpixel((40, 40)), (255, 255, 255))
            self.assertEqual(panel.getpixel((41, 40)), (22, 24, 32))
            self.assertEqual(panel.getpixel((40, 41)), (22, 24, 32))
        self.assertEqual(
            [call.args[2] for call in text.call_args_list],
            ["+0 min", "+5 min", "+10 min", "+15 min"],
        )

    def test_synthetic_patch_orientation_and_exit_at_five_scans(self):
        source = np.zeros((328, 328), np.uint8)
        source[118, 143] = 16
        source.tofile(self.root / "decoded/marker.bin")

        def fixtures(seed):
            self.assertEqual(seed.shape, (65, 65))
            self.assertEqual(seed[32, 52], 16)
            origin = np.tile([164.0, 164.0], (21, 1))
            yield "rotate", [seed], [origin], None
            exiting = origin + [139, 0] + np.arange(-3, 18)[:, None] * [5, 0]
            yield "exit", [seed], [exiting], 5
            yield "earlier", [seed], [exiting + [5, 0]], None

        def predict(history, names, start):
            if start[0, 0] == 164:
                y, x = np.unravel_index(history[0].argmax(), history[0].shape)
                np.testing.assert_equal([x, y], [183, 158])
            return {
                arm: start[:, None] + np.arange(1, 18)[:, None] * [speed, 0]
                for arm, speed in zip(names, (5, 4.5), strict=True)
            }

        with (
            patch.object(v, "fixtures", fixtures),
            patch.object(v, "forecast", predict),
        ):
            result = v.synthetic(
                {"202402051755": {"sha": "marker"}}, ["east", "slower"]
            )
        self.assertFalse(result["at_15"]["exit"]["slower"]["predicted_exit_by_25"])
        early = result["at_15"]["earlier"]["slower"]
        self.assertEqual((early["n"], early["px"]), (1, 1.5))
        with np.load(self.out / "synthetic.npz") as data:
            path = data["truth"][data["cases"] == "earlier"][0]
            np.testing.assert_equal(path[3], [323, 164])
            self.assertTrue(np.isnan(path[4:]).all())
        self.assertEqual(
            result["at_15"]["exit"]["east"],
            {
                "n": 1,
                "lost": 0,
                "deg": 0,
                "px": 0,
                "within30": 1,
                "predicted_exit_by_25": True,
            },
        )

    def test_synthetic_persistence_and_identity_censoring(self):
        forecast = v.forecast

        def warn_once(raw, names, start):
            if not warn_once.called:
                warnings.warn("synthetic diagnostic", stacklevel=2)
                warn_once.called = True
            return forecast(raw, names, start)

        warn_once.called = False
        with (
            patch.object(v, "forecast", warn_once),
            self.assertWarnsRegex(UserWarning, "synthetic diagnostic"),
        ):
            summary = v.synthetic({"202402051755": self.scan(120, 0)}, ["still"])
        self.assertEqual(
            list(summary["warnings"].values()), [{"synthetic diagnostic": 1}]
        )
        self.assertEqual(summary["tracks"], 87)
        self.assertEqual(
            summary["sha"],
            sha256((self.out / "synthetic.npz").read_bytes()).hexdigest(),
        )
        for texture in ("blob", "band", "patch"):
            self.assertEqual(summary["at_15"][texture]["still"]["n"], 25)
        self.assertEqual(
            summary["at_15"]["exit"]["still"],
            {
                "n": 1,
                "lost": 0,
                "px": 15,
                "within30": 0,
                "deg": None,
                "predicted_exit_by_25": False,
            },
        )
        for speed in (0, 0.5, 2, 5):
            for lead in (15, 25, 40, 70):
                row = summary["by_speed"][str(speed)][str(lead)]["still"]
                self.assertEqual(row["px"], lead * speed / 5)
                self.assertEqual(row["lost"], 0)
                self.assertEqual(row["within30"], 0 if lead * speed / 5 >= 2 else None)
        self.assertEqual(summary["at_15"]["opposing"]["still"]["px"], 9)
        with np.load(self.out / "synthetic.npz") as data:
            self.assertEqual(data["truth"].shape, (87, 18, 2))
            self.assertEqual(data["still"].shape, (87, 17, 2))
            for case, stop in (("exit", 5), ("vanish", 2), ("split", 2)):
                path = data["truth"][data["cases"] == case][0]
                self.assertTrue(np.isfinite(path[:stop]).all())
                self.assertTrue(np.isnan(path[stop:]).all())

    def test_missing_scans_censor_later_truth_and_missing_origins_abort(self):
        origin = minute("202601021200")
        index = {
            str(i): self.scan(130 + 2 * i, origin + 5 * i)
            for i in (-3, -2, -1, 0, 1, 3)
        }
        splits = self.root / "splits.json"
        splits.write_text(json.dumps({"selection": {"0": "storm"}}))
        result = v.real("selection", index, ["lk"], dense=True)
        self.assertEqual(result["status"], {"gap": 1})
        first = result["by_scan_minute"]["5"]["lk"]
        self.assertEqual(first["n"], 1)
        for minute_key in ("10", "15"):
            censored = result["by_scan_minute"][minute_key]["lk"]
            self.assertEqual(censored["events"], 0)
            self.assertNotIn("proxy_gate", censored)
        with (
            patch.object(v, "forecast", return_value={"lk": np.zeros((1, 17, 2))}),
            self.assertRaisesRegex(ValueError, "^No forecasts or missing arm$"),
        ):
            v.real("selection", index, ["lk", "rank"], dense=True)
        index["0"] = self.scan(20, origin)
        with self.assertRaisesRegex(
            ValueError, "^Lost alignment between forecasts and landmarks$"
        ):
            v.verify(self.out / "selection-dense", index, {}, {"storm": ["0"]}, True)
        with self.assertRaisesRegex(ValueError, "No forecasts"):
            v.real("selection", index, ["lk"], dense=True)

    def test_blind_contacts_index_the_selected_landmark_across_storms(self):
        origin = minute("202601021200")
        image = np.zeros((328, 328), np.uint8)
        for i in range(6):
            image[110 + 20 * i : 115 + 20 * i, 140:145] = 9
        image.tofile(self.root / "decoded/cells.bin")
        index = {
            f"{i:02}": {
                "t": origin + 5 * i,
                "sha": "cells",
                "active": True,
                "area": 150,
            }
            for i in range(-3, 16)
        }
        events = {"00": "a", "06": "b", "12": "c"}
        (self.root / "splits.json").write_text(json.dumps({"selection": events}))
        with (
            patch.object(v, "forecast", return_value={"lk": np.zeros((6, 17, 2))}),
            patch.object(v, "sheet") as sheet,
        ):
            result = v.real("selection", index, ["lk"])
        folder = self.out / "selection"
        tracks = json.loads((folder / "tracks.json").read_text())
        contacts = json.loads((folder / "contact.json").read_text())
        draws = np.random.default_rng(62).integers(6, size=3)
        self.assertEqual(result["tracks"], 18)
        for i, (event, call) in enumerate(
            zip(events.values(), sheet.call_args_list, strict=True)
        ):
            filename, row = contacts[event]
            self.assertEqual(row, 6 * i + draws[i])
            self.assertEqual(filename, call.args[0].name)
            self.assertEqual(tracks[row]["event"], event)
            self.assertEqual(tracks[row]["path"][0], call.args[2])

    def test_dense_replay_keeps_adjacent_quarter_hours_without_future_scans(self):
        origin = minute("202601021200")
        index = {
            str(i): self.scan(130 - 2 * abs(i), origin + 5 * i) for i in range(-3, 4)
        }
        (self.root / "splits.json").write_text(
            json.dumps({"selection": {"0": "storm", "3": "storm"}})
        )
        sparse = v.real("selection", index, ["lk"])
        dense = v.real("selection", index, ["lk", "smooth"], dense=True)
        self.assertEqual(sparse["origins"], 1)
        self.assertEqual(dense["origins"], 2)
        folder = self.out / "selection-dense"
        rows, _ = u.tracks("selection")
        self.assertEqual([row["stamp"] for row in rows], ["0", "3"])
        self.assertEqual([len(row["path"]) for row in rows], [4, 1])
        with np.load(folder / "forecasts.npz") as saved:
            self.assertEqual(saved["smooth"].shape, (2, 17, 2))
            self.assertTrue(np.isfinite(saved["smooth"]).all())

    def test_reject_replaced_forecasts_even_if_sample_and_split_match(self):
        origin = minute("202601021200")
        index = {str(i): self.scan(130 + 2 * i, origin + 5 * i) for i in range(-3, 1)}
        (self.root / "splits.json").write_text(
            json.dumps({"selection": {"0": "storm"}})
        )
        v.real("selection", index, ["lk"], dense=True)
        folder = self.out / "selection-dense"
        _, paths = u.tracks("selection")
        np.savez(folder / "forecasts.npz", lk=paths + 1)
        with self.assertRaisesRegex(ValueError, "Changed input or forecasts"):
            v.verify(folder, index, {}, {"storm": ["0"]}, True)

    def test_nonfinite_region_cannot_replace_uncertainty_report(self):
        report = self.root / "uncertainty.json"
        report.write_text("{}")
        with (
            patch.object(u, "RESULTS", self.root),
            patch.object(u, "locked_selection"),
            patch.object(u, "tracks", return_value=([], [])),
            patch.object(u, "region", return_value={"multiplier": np.inf}),
            self.assertRaisesRegex(ValueError, "Out of range float"),
        ):
            u.main()
        self.assertEqual(report.read_text(), "{}")

    def test_uncertainty_report_calibrates_only_on_development(self):
        for block, errors in (
            ("development", range(1, 10)),
            ("selection", [4, 8]),
            ("confirmation", [7, 10]),
        ):
            folder = self.out / f"{block}-dense"
            folder.mkdir()
            tracks = [
                {
                    "event": str(i),
                    "path": [[100 + (3 + error) * step, 100] for step in range(15)],
                }
                for i, error in enumerate(errors)
            ]
            paths = np.array(
                [[[100 + 3 * step, 100] for step in range(1, 15)]] * len(tracks)
            )
            file = folder / "forecasts.npz"
            np.savez(file, lk=paths)
            (folder / "tracks.json").write_text(json.dumps(tracks))
            (folder / "frozen.json").write_text(
                json.dumps({file.name: sha256(file.read_bytes()).hexdigest()})
            )
        with (
            patch.object(u, "RESULTS", self.root),
            patch.object(u, "locked_selection") as lock,
        ):
            u.main()
        lock.assert_called_once_with()
        report = json.loads((self.root / "uncertainty.json").read_text())
        self.assertEqual(set(report), {"5", "10", "15", "25", "40", "70"})
        for lead, methods in report.items():
            step = int(lead) // 5
            for level, radius, observed in (
                ("0.5", 5 * step, [0.5, 0]),
                ("0.9", 9 * step, [1, 0.5]),
            ):
                self.assertEqual(methods["fixed"][level]["multiplier"], radius)
                self.assertAlmostEqual(
                    methods["travel"][level]["multiplier"],
                    radius / np.hypot(2, 0.45 * step),
                )
                for method in ("fixed", "travel"):
                    row = methods[method][level]
                    self.assertEqual(row["calibration"], 9)
                    self.assertEqual(
                        [
                            row["results"][b]["coverage"]
                            for b in ("selection", "confirmation")
                        ],
                        observed,
                    )

    def test_cutoff_keeps_only_the_three_remaining_scans(self):
        origin = minute("202603010000") - 20
        index = {str(i): self.scan(130 + 2 * i, origin + 5 * i) for i in range(-3, 5)}
        index["bad"] = {"error": "clock"}
        (self.root / "splits.json").write_text(
            json.dumps({"selection": {"0": "storm"}})
        )
        result = v.real("selection", index, ["lk", "shift"])
        folder = self.out / "selection"
        raw = (folder / "tracks.json").read_bytes()
        self.assertEqual(result["hashes"]["tracks.json"], sha256(raw).hexdigest())
        self.assertEqual((result["events"], result["origins"]), (1, 1))
        self.assertEqual(json.loads(raw)[0]["stamp"], "0")
        self.assertEqual(len(json.loads(raw)[0]["path"]), 4)
        self.assertEqual(
            json.loads((folder / "contact.json").read_text()),
            {"storm": ["blind-01.png", 0]},
        )
        for step in (5, 10, 15):
            self.assertEqual(result["by_scan_minute"][str(step)]["shift"]["px_50"], 0)

    def test_blind_and_dense_replays_reject_changed_evidence(self):
        origin = minute("202601021200")
        index = {str(i): self.scan(130 + 2 * i, origin + 5 * i) for i in range(-3, 21)}
        splits = self.root / "splits.json"
        splits.write_text(json.dumps({"selection": {"0": "storm"}}))
        for dense in (False, True):
            result = v.real("selection", index, ["lk", "still"], dense=dense)
            self.assertEqual(result["status"], {"complete": 1})
            self.assertEqual(result["tracks"], 1)
            self.assertEqual(
                set(result["by_scan_minute"]), {str(t) for t in range(5, 86, 5)}
            )
            for step in range(1, 18):
                row = result["by_scan_minute"][str(5 * step)]["still"]
                self.assertEqual(row["px_50"], 2 * step)
                self.assertEqual(row["ade_px"], step + 1)
                self.assertEqual(row["undefined_angles"], 1)
                self.assertEqual(row["within30"], 0)
        with Image.open(self.out / "selection/blind-01.png") as sheet:
            self.assertEqual(sheet.size, (400, 400))
            self.assertEqual(sheet.getpixel((100, 89)), (255, 255, 255))
            self.assertNotEqual(sheet.getpixel((300, 89)), (255, 255, 255))
            for i in range(4):
                x, y = 200 * (i % 2), 200 * (i // 2)
                self.assertEqual(sheet.getpixel((x + 80, y + 60)), (255, 255, 255))
                tile = np.array(sheet)[y : y + 200, x : x + 200]
                np.testing.assert_equal(tile[50, 50], [22, 24, 32])
                rows, cols = np.where((tile == v.LEGEND[8]).all(axis=2))
                self.assertEqual((rows.min(), rows.max()), (94, 107))
                self.assertEqual((cols.min(), cols.max()), (94 + 4 * i, 107 + 4 * i))
        folder = self.out / "selection-dense"
        items, paths = u.tracks("selection")
        self.assertEqual(items[0]["path"][-1], [164, 129])
        self.assertEqual(paths.shape, (1, 17, 2))
        self.assertEqual(json.loads((folder / "contact.json").read_text()), {})
        splits.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed input"):
            v.verify(folder, index, {}, {"storm": ["0"]}, True)
        (folder / "tracks.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "Track count"):
            u.tracks("selection")
        (folder / "forecasts.npz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Forecast file"):
            u.tracks("selection")


class RegionTests(unittest.TestCase):
    def test_matching_uses_moving_complete_endpoints_only(self):
        raw = [
            {"event": "one", "path": [[1, 1], [9, 9], [3, 1]]},
            {"event": "one", "path": [[1, 1], [9, 9], [5, 1]]},
            {"event": "slow", "path": [[1, 1], [9, 9], [1, 2]]},
            {"event": "gap", "path": [[1, 1], [9, 9]]},
        ]
        paths = np.array([[[1, 1], [4, 5]]] * 4)
        err, travel, n = u.errors(raw, paths, 2)
        np.testing.assert_allclose(err, np.sqrt([17, 17]))
        np.testing.assert_equal(travel, [5, 5])
        self.assertEqual(n, 1)

    def test_conformal_radius_scales_with_travel_and_counts_missing_as_misses(self):
        train = np.array([10, 4, 1, 6, np.nan]), np.zeros(5), 2
        tests = {
            "later": (np.array([6, 10, np.nan]), np.array([0, 20, 40]), 2),
            "empty": (np.empty(0), np.empty(0), 0),
        }
        self.assertIsNone(u.region(train, tests, True, 0.9))
        for adaptive, multiplier, coverage, area in (
            (False, 6, 1 / 3, 36),
            (True, 3, 2 / 3, 76.5),
        ):
            result = u.region(train, tests, adaptive, 0.5)
            self.assertEqual(result["calibration"], 4)
            self.assertEqual(result["multiplier"], multiplier)
            later = result["results"]["later"]
            self.assertEqual(later["coverage"], coverage)
            self.assertEqual(later["valid"], 2)
            self.assertAlmostEqual(later["mean_area_px2"], np.pi * area)
            empty = result["results"]["empty"]
            self.assertIsNone(empty["coverage"])
            self.assertIsNone(empty["mean_area_px2"])
