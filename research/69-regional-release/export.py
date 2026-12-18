"""Export and verify Phase 65 dual-flow and conditional fits on both original panels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "65-transitions")]
from panel import design

from research.rain_target import TARGET
from serving import transitions


def regressions(panel):
    now, future = panel["labels"][:, [0, 2]].T
    train = panel["train"][:, 1] & (now >= 0) & (future >= 0)
    if np.any(train & (panel["validation"][:, 1] | panel["test"][:, 1])):
        raise ValueError("Overlapping conditional training rows")
    x = design(panel["x"], panel["tracks"], 1)[:, 1:]
    coefficients = []
    intercepts = []
    for y, use in (
        (now, train),
        (future, train & (now == 0)),
        (future, train & (now > 0)),
    ):
        model = LogisticRegression(C=0.5, max_iter=2000, tol=1e-9)
        model.fit(x[use], y[use] > 0, sample_weight=panel["weights"][use])
        np.testing.assert_array_equal(model.classes_, [False, True])
        if model.n_iter_[0] >= model.max_iter:
            raise ValueError("Conditional fit did not converge")
        coefficients.append(model.coef_[0].tolist())
        intercepts.append(float(model.intercept_[0]))
    return coefficients, intercepts


def export(root):
    with np.load(root / "panel.npz") as panel:
        coefficients, intercepts = regressions(panel)
    with np.load(root / "neural/fits.npz") as fits:
        if int(fits["nn_dual_classes"]) != 4:
            raise ValueError("Expected four neural outcomes")
        fit = transitions.validate(
            {
                "target_id": TARGET,
                "channels": transitions.CHANNELS,
                "classes": transitions.CLASSES,
                "seeds": list(transitions.network.SEEDS),
                "width": transitions.network.WIDTH,
                "mean": fits["nn_dual_mean"].tolist(),
                "scale": fits["nn_dual_scale"].tolist(),
                "params": fits["nn_dual_params"].tolist(),
                "coefficients": coefficients,
                "intercepts": intercepts,
            }
        )
    for name, reference in (("panel", "predictions"), ("coast", "coast")):
        with (
            np.load(root / f"{name}.npz") as data,
            np.load(root / f"neural/{reference}.npz") as nn,
            np.load(root / f"transition-{name}.npz") as direct,
        ):
            for archive in (nn, direct):
                np.testing.assert_array_equal(data["issue"], archive["issue"])
            x, tracks = data["x"], data["tracks"]
            pred = transitions.neural(x, tracks, fit=fit)
            p30 = transitions.conditional(design(x, tracks, 1)[:, 1:], fit=fit)
            np.testing.assert_allclose(pred, nn["nn_dual"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                p30, direct["conditional"][:, 1], rtol=0, atol=1e-12
            )
            print(
                name,
                len(x),
                np.max(abs(pred - nn["nn_dual"])),
                np.max(abs(p30 - direct["conditional"][:, 1])),
            )
    transitions.FIT_PATH.write_text(json.dumps(fit, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root)
