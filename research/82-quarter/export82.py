"""Fit the preselected quarter-weight model on historical wet windows."""

import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "81-wet-center"))
from models81 import conversion, dataset, fit
from rain_target import RATE_TARGET


def export(root, destination):
    panel, x, _, train, w, mm, peak = dataset(root)
    idx = np.flatnonzero(train & (peak >= 0))
    mean = np.digitize(mm.mean(1), fit.RATE_THRESHOLDS)
    # Only the classifier sees the discount. The mean-to-peak table uses the original population.
    mapping = conversion(idx, mean, peak, w)
    weights = w * np.where(mm[:, 2] > 0, 1.0, 0.25)
    columns, scaler, model, probability = fit.logistic(x, idx, mean, weights, 3 * len(panel["issue"]))
    with np.load(root / "fits/forecasts.npz") as predictions:
        verified = predictions["soft25_mean_through"][:, 1:3]
    mass = (probability[:, :2] @ mapping) * (1 - verified[:, :, :1])
    np.testing.assert_allclose(mass, verified[:, :, 1:], rtol=0, atol=1e-12)
    result = dict(
        target=RATE_TARGET,
        columns=columns.tolist(),
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=model.coef_.tolist(),
        intercept=model.intercept_.tolist(),
        mapping=mapping.tolist(),
    )
    with destination.open("x") as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
