from __future__ import annotations

import unittest
from io import BytesIO

import numpy as np
from issued72 import DAY, verified
from metrics72 import paired, rolling, score
from models72 import (
    FRACTION,
    LEAD,
    Panel,
    choose,
    convex_weight,
    cutoff,
    interpolation,
    mix,
)
from pydantic import ValidationError
from rain_target import TARGET


def example():
    n = 24
    label = np.zeros((n, 13), int)
    label[::3] = 2
    label[0, 1] = -1
    p = np.full((n, 4), 0.25)
    return Panel(
        issue=np.arange(n) * 300,
        label=label,
        prob=p,
        mass=np.stack([1 - p, *(p / 4,) * 4], axis=2),
        weight=np.where(np.arange(n) % 4, 1, 3),
        split=np.full(n, 2),
        group=np.arange(n) // 2,
        receipt=np.ones(n, bool),
    )


class TestEvaluation(unittest.TestCase):
    def test_saved_panels_require_the_centered_target(self) -> None:
        data = example().model_dump(exclude_none=True)
        for tag in ({}, {"target_id": "trailing"}):
            with self.subTest(tag=tag), BytesIO() as stream:
                np.savez(stream, **data, **tag)
                stream.seek(0)
                with self.assertRaisesRegex(ValueError, "complete centered"):
                    Panel.load(stream)
        with BytesIO() as stream:
            np.savez(stream, **data, target_id=TARGET)
            stream.seek(0)
            np.testing.assert_array_equal(Panel.load(stream).label, data["label"])

    def test_actual_offsets(self):
        p = interpolation(np.array([[0.35, 0.93, 0.63, 0.32]]))
        np.testing.assert_allclose(
            p["linear"][0, [2, 3, 6, 7]], [0.83, 0.73, 0.475, 0.423333333333]
        )
        self.assertEqual(p["nearest"][0, 6], 0.63)
        for a in interpolation(np.array([[0, 1, 0, 1]])).values():
            self.assertTrue(((a >= 0) & (a <= 1)).all())

    def test_conservation(self):
        d = example()
        self.assertEqual(LEAD.tolist(), [5, 10, 20, 25, 35, 40, 45, 50, 55])
        m = mix(d.mass, FRACTION)
        np.testing.assert_allclose(m.sum(2), 1)
        np.testing.assert_allclose(1 - m[:, :, 0], interpolation(d.prob)["linear"])

    def test_validation(self):
        d = example().model_dump()
        for k, value in (
            ("issue", 300),
            ("mass", 0.5),
            ("label", -2),
            ("prob", np.nan),
            ("weight", 0),
        ):
            changed = d[k].copy()
            changed[0] = value
            with self.assertRaises((ValidationError, AssertionError)):
                Panel(**{**d, k: changed})

    def test_selection_weight_and_missing(self):
        d = example()
        a = np.zeros(d.y.shape)
        b = (d.y > 0).astype(float)
        b[0, 0] = 1
        np.testing.assert_allclose(convex_weight(d, a, b, FRACTION), 1)
        np.testing.assert_allclose(convex_weight(d, a, a, FRACTION), FRACTION)
        choice, overall = choose(d, {"bad": a, "good": b})
        self.assertEqual((choice, overall), (["good"] * 9, "good"))
        self.assertEqual(cutoff(d, b), [1.0] * 9)

    def test_paired_and_missing(self):
        d = example()
        p = {"linear": mix(d.prob, FRACTION), "perfect": (d.y > 0).astype(float)}
        cuts = {k: [0.5] * 9 for k in p}
        meta, rows = score(d, p, {"linear": mix(d.mass, FRACTION)}, cuts, True)
        self.assertEqual(meta["n"], [23] + [24] * 8)
        self.assertEqual(meta["wet"], [7] + [8] * 8)
        self.assertEqual(meta["groups"], 12)
        by_key = {(r["method"], r["lead"]): r for r in rows}
        self.assertEqual(by_key["linear", "mean"]["low"], 0)
        self.assertLess(by_key["perfect", "mean"]["high"], 0)
        self.assertEqual(by_key["perfect", "5"]["f1"], 1)
        np.testing.assert_allclose(
            by_key["linear", "5"]["brier"],
            np.average((0.25 - (d.y[1:, 0] > 0)) ** 2, weights=d.weight[1:]),
        )
        np.testing.assert_allclose(
            by_key["linear", "mean"]["brier"], -by_key["perfect", "mean"]["delta"]
        )

    def test_whole_block_bootstrap(self):
        d = example()
        loss = np.broadcast_to((d.group % 3)[:, None, None], (24, 9, 1))
        _, metrics = paired(d, loss)
        self.assertGreater(metrics["high"][-1, 0], metrics["low"][-1, 0])
        self.assertGreaterEqual(metrics["high_adjusted"][0, 0], metrics["high"][0, 0])

    def test_horizon(self):
        d = example()
        report = rolling(d, {"linear": mix(d.prob, FRACTION)})
        self.assertEqual(report[15]["minutes"], [15, 30, 45, 60])
        self.assertEqual(report[5]["minutes"], [5, 20, 35, 50])
        self.assertEqual(report[25]["minutes"], [25, 40, 55])

    def test_revision_and_missing(self):
        gauge = {i * 60: [(i, 300, 0.0)] for i in range(5)}
        gauge[60].append((6, DAY * 2 + 1, 1.0))
        self.assertEqual(verified(gauge, 120, 3 * DAY), (True, 0))
        self.assertEqual(verified(gauge, 120, DAY), (False, 0))
        gauge[60].append((7, DAY * 2, 0.1))
        self.assertEqual(verified(gauge, 120, 3 * DAY), (True, 1))
        del gauge[60]
        self.assertEqual(verified(gauge, 120, 3 * DAY), (True, -1))
