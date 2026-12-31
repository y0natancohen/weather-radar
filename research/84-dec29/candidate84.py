"""Offline Coast occurrence candidate. Keep the configured champion isolated."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "serving"))
import predictor

MODEL = "coast84_motion25"


def correct(wet, motion):
    return predictor.blend(wet, motion, 0.25)


class MotionPredictor(predictor.QuarterPredictor):
    def __init__(self):
        super().__init__(dict(predictor.CONFIG, model=MODEL))

    def predict(self, grid, coast, now):
        source = grid.copy()
        motion = source.pop("coast_motion")
        if len(motion) != 3 or not all(map(predictor.probability, motion)):
            raise ValueError("Expected Coast motion at +15, +30 and +60")
        result = super()._assemble(source, coast, now)
        if result["coast_cell"] is not None:
            x, y = result["coast_cell"]
            for row, flow in zip(result["leads"][1:], motion, strict=True):
                line = row["wet_probability"][y]
                line[x] = correct(line[x], flow)
            result["intermediate"] = predictor.timeline(result["leads"], grid["motion"])
        predictor.validate_snapshot(result, self.config)
        return result
