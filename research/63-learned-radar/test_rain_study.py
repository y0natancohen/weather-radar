import json
import unittest
from unittest.mock import patch

import numpy as np
import rain_study as study


class TestTransfer(unittest.TestCase):
    def test_transfer_reference_matches_report(self):
        report = json.loads((study.HERE / "rain.json").read_bytes())
        self.assertEqual(report["reference"], study.t.checksum(study.REF / "transfer.json"))

    def test_continuous_scores_and_center_match_reference_geometry(self):
        rng = np.random.default_rng(63)
        patches = rng.integers(
            0, 256, size=(3, 3, 25, 25, study.learned.CHANNELS), dtype=np.uint8
        )
        rank = rng.random((len(patches), 3, 4))
        stamps = np.full(len(patches), study.CUTOFF - 1)
        predicted = study.project(
            stamps, patches, rank, {"method": "smooth2", "cut": 0.9}
        )
        for n, row in enumerate(patches):
            field = np.zeros((3, 82, 82))
            field[study.PATCH] = row[..., 2] / 255
            ref = study.t.summaries((field, field))[:, ::2]
            np.testing.assert_allclose(predicted[n, :, ::2] ** 2, ref, atol=1e-7)
        np.testing.assert_array_equal(predicted[..., 1::2], rank[..., 1::2])

    def test_neural_models_never_read_pre_cutoff_inputs(self):
        rank = np.full((4, 3, 4), 0.7)
        stamps = study.CUTOFF + np.array([-1, 10, -500, 0])
        patches = np.arange(4)
        for key in ("single", "dual"):
            with patch.object(study.learned, "infer") as infer:
                infer.return_value = np.full((2, 3, 25, 25), 0.25), None
                value = study.project(stamps, patches, rank, {"method": key})
                np.testing.assert_array_equal(infer.call_args.args[0], [1, 3])
                np.testing.assert_array_equal(value[[0, 2]], rank[[0, 2]])
                np.testing.assert_allclose(value[[1, 3], :, ::2], 0.5)
                np.testing.assert_array_equal(value[..., 1::2], 0.7)

    def test_invalid_projection_cannot_score(self):
        for value in (np.nan, -1, 1.01):
            with patch.object(study.learned, "infer") as infer:
                infer.return_value = np.full((1, 3, 25, 25), value), None
                with self.assertRaisesRegex(ValueError, "Invalid forecast patch"):
                    study.project(
                        np.array([study.CUTOFF]),
                        np.zeros(1),
                        np.zeros((1, 3, 4)),
                        {"method": "dual"},
                    )
