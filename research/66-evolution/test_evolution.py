"""Numerical parity for frozen radar inference and paired measurements."""

import importlib
import json
import unittest

import evolution
import numpy as np

run = importlib.import_module("research.66-evolution.run")


def load(name):
    return json.loads((evolution.HERE / name).read_bytes())


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.fit = load("fit.json")
        self.x = np.random.default_rng(66).integers(
            0, 241, (2, 3, 82, 82, 15), dtype=np.uint8
        )

    def test_crop_reproduces_full_field_and_cutoff(self):
        p, cuts = evolution.predict(self.x)
        patch, local_cuts = evolution.predict(self.x[:, :, 34:45, 37:48], self.fit)
        region = p[:, :, 34:45, 37:48]
        np.testing.assert_allclose(patch, region, atol=1e-6)
        np.testing.assert_array_equal(local_cuts, cuts)
        np.testing.assert_array_equal(
            patch >= local_cuts[:, None, None], region >= cuts[:, None, None]
        )
        area, _ = evolution.learned.infer(self.x, self.fit["area"])
        dual, _ = evolution.learned.infer(self.x, evolution.NETWORK)
        rank = self.x[..., 0] / 255
        broad = self.x[..., 3] / 255
        expected = area + 0.35 * (rank - broad)
        expected[:, 2] = area[:, 2] + 0.5 * (dual[:, 2] - broad[:, 2])
        np.testing.assert_allclose(p, np.clip(expected, 0, 1), atol=1e-6)

    def test_adaptive_blend_and_growth(self):
        x = np.zeros((1, 3, 1, 2, 15), np.uint8)
        x[..., 0] = 255
        x[:, :, :, 1, 4] = 255
        x[:, :, :, 0, 3] = 255
        x[:, :, :, 1, 11] = 255
        variants = evolution.candidates(
            x, {"method": "dual", "layers": [[[[0] * 18], [0]]]}
        )
        dual = variants["retuned"]
        np.testing.assert_allclose(
            variants["adaptive"][..., 0], 0.5 * dual[..., 0] + 0.5
        )
        np.testing.assert_allclose(variants["adaptive"][..., 1], dual[..., 1])
        np.testing.assert_allclose(
            variants["growth"], np.clip(dual + [0.35, -0.35], 0, 1), atol=1e-7
        )
        np.testing.assert_allclose(variants["rank_detail"][0, 0, 0], [0.5, 0.85])

    def test_training_uses_whole_neighborhood_and_discards_missing_leads(self):
        y = np.zeros(self.x.shape[:-1], np.uint8)
        y[:, 0] = 1
        y[:, 1] = 255
        y[:, 2, ::3, ::3] = 8
        design, labels = run.training_samples(self.x, y, np.random.default_rng(66))
        self.assertEqual(len(labels), 2 * 2 * 96)
        np.testing.assert_array_equal(design[:, -2], 0)
        np.testing.assert_allclose(labels, np.where(design[:, -1], 1 / 9, 1))

    def test_invalid_inputs(self):
        for sample in [
            self.x[:, 0],
            self.x[:, :2],
            self.x[..., :14],
            self.x.astype(float),
        ]:
            with self.assertRaises(ValueError):
                evolution.predict(sample, self.fit)
        for cuts in [[0, 0.3, 0.3], [0.1, 0.2], [0.2, 0.3, np.nan]]:
            with self.assertRaises(ValueError):
                evolution.predict(self.x, {**self.fit, "cuts": cuts})

    def test_replay_uses_same_masks_and_excludes_missing_targets(self):
        y = np.zeros(self.x.shape[:-1], np.uint8)
        y[:, :, 35:42, 36:49] = 8
        y[0, 1] = 255
        baseline = np.zeros((2, 3, 3, run.fields.SIZE))
        rows = run.batch(self.x, y, baseline, self.fit)
        self.assertFalse(rows[0, :, 1].any())
        p, cuts = evolution.predict(self.x)
        for i, j in zip(*np.where(y[:, :, 0, 0] != 255), strict=True):
            expected = run.fields.score(
                (p[i, j] >= cuts[j]).astype(np.float32),
                self.x[i, j, :, :, 1].astype(np.float32) / 15,
                y[i, j],
            )
            np.testing.assert_array_equal(rows[i, 0, j], expected)
        y[0, 1, 35, 36] = 4
        with self.assertRaisesRegex(ValueError, "partial"):
            run.batch(self.x, y, baseline, self.fit)
        y[0, 1, 35, 36] = 255
        baseline[0, 0, 1, 0] = 1
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            run.batch(self.x, y, baseline, self.fit)

    def test_recorded_results_use_selection_only(self):
        results = load("results.json")
        self.assertEqual(
            results["fit_sha256"],
            run.radar_inputs.digest((evolution.HERE / "fit.json").read_bytes()),
        )
        for j, h in enumerate(run.benchmark.LEADS):
            scores = self.fit["selection"]["scores"]
            best = max(evolution.METHODS, key=lambda k: scores[k][j])
            self.assertEqual(self.fit["methods"][j], best)
            self.assertEqual(
                self.fit["cuts"][j], self.fit["selection"]["cuts"][best][j]
            )
            self.assertAlmostEqual(
                scores[best][j],
                results["selection"]["scores"]["selected"]["leads"][h]["fss"],
                12,
            )
            for block in ("selection", "confirmation", "receipts"):
                replay = results[block]["scores"]
                self.assertEqual(
                    replay["selected"]["leads"][h], replay[best]["leads"][h]
                )
        for block in ("selection", "confirmation", "receipts"):
            run.verify(results[block], block)
        self.assertIn(
            "insufficient observed storms",
            results["confirmation"]["reference_failures"],
        )
