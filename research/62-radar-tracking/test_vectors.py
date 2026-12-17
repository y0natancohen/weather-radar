"""Small deterministic transport and truth checks."""

import unittest

import numpy as np
import vectors as v
from transport import forecast


def shifted(dx, dy):
    return np.broadcast_to(
        np.array([dx, dy], np.float32)[:, None, None], (2, v.SIZE, v.SIZE)
    )


def image(*centers):
    rank = np.zeros((v.SIZE, v.SIZE), np.float32)
    for x, y in centers:
        rank[y - 2 : y + 3, x - 2 : x + 3] = 8
    return rank


class VectorTests(unittest.TestCase):
    def test_geometry(self):
        xy = np.array([164.0, 164.0])
        east, north = v.east_north(xy, xy + [1, -1])
        self.assertTrue(590 < east < 630)
        self.assertTrue(590 < north < 630)
        a = np.deg2rad([359, 1])
        self.assertAlmostEqual(v.angle(*np.stack([np.sin(a), np.cos(a)], 1)), 2)

    def test_prescribed(self):
        rank = image((164, 164))
        frame = (rank > 0).astype(np.uint8), rank
        for dx, dy in ((0, 0), (1, 0), (0, -1), (-4, 3), (0.5, 0.5)):
            path = v.march(shifted(dx, dy), [[164, 164]])[0]
            np.testing.assert_allclose(path, 164 + np.arange(1, 18)[:, None] * [dx, dy])
            p, _ = forecast([frame] * 4, shifted(dx, dy), [1])
            y, x = np.indices((82, 82))
            self.assertAlmostEqual(np.average(x, weights=p[0]), 41 + dx, delta=0.1)
            self.assertAlmostEqual(np.average(y, weights=p[0]), 41 + dy, delta=0.1)
            if dx == int(dx):
                np.testing.assert_array_equal(
                    p[0], image((164 + dx, 164 + dy))[123:205, 123:205] > 0
                )
        self.assertTrue(np.isnan(v.march(shifted(1, 0), [[327, 164]])).all())

    def test_ambiguous_and_lost(self):
        cells = v.cores(image((164, 164)))
        actual, why = v.annotate(
            cells, [image((167, 164)), image((171, 164), (162, 164))]
        )
        self.assertEqual(why, ["ambiguous"])
        self.assertEqual(actual, [[[164.0, 164.0], [167.0, 164.0]]])
        _, why = v.annotate(cells, [image()])
        self.assertEqual(why, ["lost"])
        _, why = v.annotate(cells, [])
        self.assertEqual(why, ["gap"])
        _, why = v.annotate(v.cores(image((164, 164), (172, 164))), [image((168, 164))])
        self.assertEqual(why, ["ambiguous"] * 2)

    def test_missing_fails(self):
        truth = np.array([[[164, 164], [166, 164]]] * 4, float)
        truth[-1, 1, 0] = 165
        pred = np.array([[[166, 164]], [[np.nan, np.nan]], [[164, 164]], [[165, 164]]])
        errors = v.errors(pred, truth, 1)
        result = v.compare(errors, errors, np.array([1, 1, 2, 2]))
        self.assertEqual(result["within30"], 0.33333)
        self.assertEqual(result["undefined_angles"], 2)
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["slow_n"], 1)
        self.assertFalse(result["proxy_gate"])

    def test_zero_flow_fractional_origin(self):
        truth = np.array([[[164.67, 164.23], [166.67, 166.23]]])
        path = v.march(shifted(0, 0), truth[:, 0])
        e = v.errors(path, truth, 1)
        self.assertFalse(e["within30"][0])
        self.assertTrue(np.isnan(e["deg"][0]))

    def test_evolution(self):
        scenes = {k: (s, t) for k, s, t, end in v.fixtures(np.zeros((65, 65)))}
        for name in ("split", "vanish", "exit"):
            seeds, paths = scenes[name]
            self.assertTrue(v.render(seeds, paths, 3, name).any())
            later = v.render(seeds, paths, 14, name)
            self.assertEqual(len(v.cores(later)), 2 if name == "split" else 0)
            self.assertEqual(bool(later.any()), name == "split")

    def test_confidence_requires_ten_events(self):
        truth = np.array([[[164, 164], [167, 164]]] * 10)
        baseline = v.errors(truth[:, :1], truth, 1)
        e = v.errors(truth[:, 1:], truth, 1)
        result = v.compare(e, baseline, np.arange(10))
        self.assertTrue(result["proxy_confidence"])
        result = v.compare(e, baseline, np.arange(10) % 9)
        self.assertTrue(result["proxy_gate"])
        self.assertFalse(result["proxy_confidence"])
