import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import numpy as np
import transport as tr

HERE = Path(__file__).resolve().parent


def local_module(path):
    spec = spec_from_file_location(path.stem, path)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def sample_frames():
    frames = []
    for i in range(4):
        r = np.zeros((328, 328), np.float32)
        r[155:175, 140 + i * 2 : 165 + i * 2] = 5
        r[142:151, 190 + i * 2 : 201 + i * 2] = 11
        frames.append(((r > 0).astype(np.uint8), r))
    return frames


class ReplayTests(unittest.TestCase):
    def test_reference(self):
        frames = sample_frames()
        steps = (1, 2, 3, 5, 8, 14)
        with patch.object(sys, "path", [str(HERE.parent), *sys.path]):
            features = local_module(HERE.parent / "05-sequence/features.py").features
            reference = features(frames, steps)
        flow = tr.flows(frames, ["lk"])["lk"]
        combined = tr.forecast(frames, flow, steps, "combined")[0]
        np.testing.assert_allclose(
            combined[:, 8:-8, 8:-8], reference["combined"], atol=1e-7
        )

    def test_off_grid_and_bad_inputs(self):
        frames = sample_frames()
        flow = np.full((2, 328, 328), 10, np.float32)
        counts = []
        tr.forecast(frames, flow, [5, 14], support=counts)
        self.assertEqual(counts[0], 0)
        self.assertGreater(counts[1], 0)
        for steps in ([0], [2, 1], [1, 1], [18]):
            with self.assertRaises(ValueError):
                tr.forecast(frames, flow, steps)
        with self.assertRaises(ValueError):
            tr.flows(frames[:-1])

    def test_future_access_happens_after_forecasts(self):
        replay = local_module(HERE / "replay.py")
        t = 1000
        calls = []

        def generator(*args):
            calls.append("predict")
            yield (
                np.zeros((2, 82, 82), np.float32),
                np.zeros((2, 82, 82), np.float32),
                [0, 0],
            )
            calls.append("finished")

        def read(k):
            calls.append(k)
            return sample_frames()[0]

        with (
            patch.object(replay, "predict", generator),
            patch.object(replay, "read", read),
            patch.object(replay, "index", return_value={1010: {}}),
        ):
            stats, obs, *_ = replay.issue(t, ["still"], [1, 2])
        self.assertEqual(calls, [985, 990, 995, 1000, "predict", "finished", 1010])
        self.assertTrue(np.isnan(stats[0, 0]).all())
        self.assertTrue((obs[1] == -1).all())
        self.assertTrue(np.isfinite(stats[0, 1]).all())

    def test_selection_guardrails(self):
        replay = local_module(HERE / "replay.py")
        with patch.dict(sys.modules, {"replay": replay}):
            select = local_module(HERE / "report.py").choose
        base = {"fss": 0.5, "brier": 0.1, "core_csi": 0.3, "central_csi": 0.2}
        rows = {
            "combined": base,
            "still": {**base, "fss": 0.4},
            "rank": {**base, "fss": 0.7, "core_csi": 0.28},
        }
        self.assertEqual(select(rows)["name"], "combined")
        self.assertEqual(select(rows)["maximum"], "rank")
        rows["rank"]["core_csi"] = 0.3
        self.assertEqual(select(rows)["name"], "rank")
