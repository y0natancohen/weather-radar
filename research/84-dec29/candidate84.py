"""Model and prior policy for the matched Coast comparison."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "serving"))
import predictor

MODEL = "coast84_motion25"


def correct(wet, motion):
    return predictor.blend(wet, motion, 0.25)


PRIOR = Path(__file__).resolve().parents[1] / "82-quarter"
BASELINE = predictor.QuarterPredictor(json.loads((PRIOR / "champion.json").read_bytes()))
PRIOR_POLICY = json.loads((PRIOR / "thresholds.json").read_bytes())
