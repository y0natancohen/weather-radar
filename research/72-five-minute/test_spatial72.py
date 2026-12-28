from __future__ import annotations

import base64
import hashlib
import unittest

import numpy as np
import spatial72 as s


def sample():
    n = 12
    return {
        "issue": np.arange(n) * 300 + 1735689600,
        "split": np.repeat([0, 1, 2], 4),
        "weight": np.arange(n) + 1,
        "label": np.zeros((n, 13), int),
    }


class SpatialModels(unittest.TestCase):
    def test_radar_input_cutoff(self):
        key = hashlib.sha256(b"on time").hexdigest()
        scans = {
            "radar": {"300": [[1100, "v1"], [1200, key], [1201, "late"]]},
            "images": {key: base64.b64encode(b"on time")},
        }
        self.assertEqual(s.received_image(scans, 20, 15), b"on time")
        scans["images"][key] = base64.b64encode(b"edited")
        with self.assertRaisesRegex(ValueError, "Changed receipt"):
            s.received_image(scans, 20, 15)
        scans["radar"]["300"] = [[1201, "late"]]
        with self.assertRaisesRegex(ValueError, "after issue"):
            s.received_image(scans, 20, 15)

    def test_reject_invalid_physical_projections(self):
        panel = {"issue": np.array([1]), "tracks": np.zeros((1, 3, 3, 4))}
        motion = np.zeros((1, 13, 2, 4))
        s.check_motion(panel, motion)
        motion[0, 4, 0, 0] = 1.1
        with self.assertRaisesRegex(ValueError, "Invalid flow"):
            s.check_motion(panel, motion)
        motion.fill(0)
        motion[0, 3, 0, 0] = 0.1
        with self.assertRaises(AssertionError):
            s.check_motion(panel, motion)

    def test_lead_indices_and_ignored_tracker(self):
        x = np.arange(23)[None, :].astype(float)
        tracks = np.zeros((1, 3, 3, 4))
        summary = np.broadcast_to(np.arange(3)[None, :, None], (1, 3, 14))
        design = s.design(x, tracks, summary)
        np.testing.assert_array_equal(s.LEADS, [5, 10, 20, 25, 35, 40, 45, 50, 55])
        np.testing.assert_allclose(design[0, :, 0] * 60, s.LEADS)
        np.testing.assert_allclose(design[0, :, 6], [1, 2, 4, 5, 6.5, 7, 7.5, 8, 8.5])
        np.testing.assert_allclose(
            design[0, :, -1], [0, 0, 1 / 3, 2 / 3, 7 / 6, 8 / 6, 9 / 6, 10 / 6, 11 / 6]
        )
        tracks[:, :, 2] = np.nan
        np.testing.assert_array_equal(design, s.design(x, tracks, summary))

    def test_three_steps_from_scan_to_five_minute_target(self):
        mask = np.zeros((328, 328), np.float32)
        mask[123 + s.Y, 123 + s.X - 3] = 1
        flow = np.zeros((2, 328, 328), np.float32)
        flow[0] = 1
        forecast = s.transport.forecast([(mask, mask)] * 4, flow, s.STEPS)
        np.testing.assert_array_equal(np.flatnonzero(s.summarize(forecast)[:, 0]), [1])

    def test_motion_matches_frozen_geography(self):
        mask = np.zeros((13, 82, 82))
        mask[:, s.Y, s.X] = 1
        result = s.summarize((mask, 8 * mask))
        np.testing.assert_allclose(result[:, :2], np.tile([1, 8], (13, 1)))
        np.testing.assert_allclose(result[[3, 6, 12], 2], s.t.WEIGHTS[:, 12, 12])
        self.assertTrue((np.diff(result[:, 2]) < 0).all())

    def test_incomplete_centers_removed_at_correct_scope(self):
        data = sample()
        data["label"][1, 1] = -1
        data["label"][2, 0] = -1
        data["label"][3, [0, 2]] = 4
        rows, complete, target, w = s.training(data)
        np.testing.assert_array_equal(np.flatnonzero(rows), np.arange(4))
        np.testing.assert_array_equal(complete.sum(axis=1), [9, 8, 0, 9])
        np.testing.assert_array_equal(
            target.argmax(axis=1)[-9:], [2, 3, 2, 2, 2, 2, 2, 2, 2]
        )
        np.testing.assert_allclose(w * 9, np.repeat([1, 2, 4], [9, 8, 9]))

    def test_spatial_fit_rejects_missing_or_different_targets(self) -> None:
        for tag in ({}, {"target_id": "trailing"}):
            with (
                self.subTest(tag=tag),
                self.assertRaisesRegex(ValueError, "complete centered"),
            ):
                s.fit({}, None, None, {**sample(), **tag}, None)

    def test_reject_split_violation(self):
        data = sample()
        data["issue"][3] = (s.t.replay.midnight(1) - 60) * 60
        with self.assertRaisesRegex(ValueError, "2026"):
            s.training(data)

    def test_inference_does_not_observe_verification_labels(self):
        data = sample()
        rng = np.random.default_rng(72)
        data["label"][:4, 0] = [0, 0, 1, 1]
        data["label"][:4, 1:] = rng.integers(0, 2, (4, 12))
        predictors = rng.normal(size=(12, 9, 3))
        p = s.fit_predict(predictors, data)
        data["label"][4:] = -1
        data["weight"][4:] *= 100
        np.testing.assert_allclose(
            p, s.fit_predict(predictors, data), rtol=0, atol=1e-12
        )
        self.assertEqual((12, 9), p.shape)
        self.assertTrue(((p >= 0) & (p <= 1)).all())


if __name__ == "__main__":
    unittest.main()
