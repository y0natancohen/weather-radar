"""Sampling and spatial bounds for the radar case browser."""

import json
import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from fields import SIZE

atlas = import_module(f"research.{Path(__file__).parent.name}.atlas")


class AtlasTests(unittest.TestCase):
    def test_top_gains_are_supported_distinct_storms_then_seeded_samples(self):
        keys = [f"202601{i:02}0000" for i in range(1, 16)]
        groups = {k: f"storm{i}" for i, k in enumerate(keys)}
        groups[keys[1]] = groups[keys[0]]
        rows = np.zeros((len(keys), len(atlas.NAMES), 14, SIZE))
        base = rows[:, atlas.NAMES.index("combined"), 13]
        path = rows[:, atlas.NAMES.index("spread"), 13]
        for stats in (base, path):
            stats[:, [0, 2]] = [15, 1]
            stats[:, [6, 15]] = [10, 1]
        base[:7, 5] = np.arange(7, 0, -1)
        path[0, 2] = 0
        base[-1, 5] = 10
        path[-1, 15] = 0
        with TemporaryDirectory() as tmp, patch.object(atlas, "OUT", Path(tmp)):
            (Path(tmp) / "splits.json").write_text(json.dumps({"selection": groups}))
            folder = Path(tmp) / "selection"
            folder.mkdir()
            np.savez(folder / "cases.npz", stats=rows, keys=keys)
            cases = atlas.pick("selection")
        gains = [0, 2, 3, 4, 5]
        ordered = [*range(7, 14), *range(6, -1, -1)]
        remaining = [
            int(i)
            for i in np.random.default_rng(62).permutation(ordered)
            if i not in gains
        ]
        self.assertEqual(
            [(label, keys.index(key)) for label, key, _, _ in cases],
            [("Gain", i) for i in gains] + [("Sample", i) for i in remaining[:5]],
        )

    def test_arrows_sample_lk_grid_and_end_inside_the_crop(self):
        flow = np.zeros((2, 328, 328))
        for x, y, u, v in (
            (15, 25, -15, -25),
            (65, 65, -1, 0),
            (5, 5, 0.5, 0),
            (55, 5, 11, 0),
            (5, 55, 0, 11),
            (6, 5, 1, 0),
            (5, 6, 0, 1),
        ):
            flow[:, 131 + y, 131 + x] = u, v
        frame = np.zeros((328, 328))
        history = [(frame, frame)] * 4
        with (
            patch.object(atlas, "quartet", return_value=history),
            patch.object(atlas, "flows", return_value={"lk": flow}) as flows,
            patch.object(atlas, "forecast", return_value=(np.zeros((1, 82, 82)),)),
            patch.object(atlas, "read", return_value=(frame, frame)),
        ):
            item = atlas.render("selection", ("Gain", "202602031115", 0, 1))
        flows.assert_called_once_with(history, ["lk"])
        self.assertEqual(item["arrows"], [[15, 25, 0, 0], [65, 65, 64, 65]])
