"""Compare direct rain, joint transitions and conditionally mixed rain models."""

import argparse
from pathlib import Path

import numpy as np
from panel import HORIZONS, design, load, save
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def mix(now, onset, persistence):
    return (1 - now) * onset + now * persistence


def transition_models(x, labels, weight, mask, j):
    now, future = labels[:, 0], labels[:, j + 1]
    eligible = mask & (now >= 0) & (future >= 0)

    # At issue time the centered gauge window is incomplete, so the gate must use radar alone.
    def fit(target, use):
        estimator = LogisticRegression(C=0.5, max_iter=2000, tol=1e-9)
        estimator.fit(x[: len(use)][use], target[use], sample_weight=weight[use])
        if np.any(estimator.n_iter_ >= estimator.max_iter):
            raise RuntimeError("Transition regression did not converge")
        return estimator.predict_proba(x)

    y = (future > 0).astype(int)
    joint = fit(2 * (now > 0) + y, eligible)
    if joint.shape[1] != 4:
        raise ValueError("Training requires all four transitions")
    gate = fit(now > 0, eligible)[:, 1]
    start = fit(y, eligible & (now == 0))[:, 1]
    persist = fit(y, eligible & (now > 0))[:, 1]
    return {
        "binary": fit(y, eligible)[:, 1],
        "joint": joint[:, 1] + joint[:, 3],
        "conditional": mix(gate, start, persist),
    }


def context(x, tracks, patch):
    if patch.shape != (len(x), 3, 25, 25, 15) or patch.dtype != np.uint8:
        raise ValueError("Expected aligned 25-pixel radar patches")
    center = patch[:, :, 12, 12].astype(float) / 255
    movement = center[:, :, [3, 4, 9, 11, 12, 13]]
    change = center[:, :, 3] - center[:, :, 11]
    # Decreasing coverage along a projected path distinguishes receding fronts.
    path = np.diff(np.sqrt(x[:, 0:12:3]), axis=1)
    return np.column_stack(
        [
            np.sqrt(x),
            tracks[:, :, :2].reshape(len(x), -1),
            movement.reshape(len(x), -1),
            change,
            path,
        ]
    )


def predict(train, target, patches):
    n = len(train["issue"])
    x, tracks = (np.concatenate([train[k], target[k]]) for k in ["x", "tracks"])
    y = train["labels"]
    weights = train["weights"]
    rich = context(x, tracks, patches)
    out = {}
    for j, _ in enumerate(HORIZONS):
        mask = train["train"][:, j]
        simple = design(x, tracks, j)[:, 1:]
        for prefix, features in [("", simple), ("context_", rich)]:
            pred = transition_models(features, y, weights, mask, j)
            for method, p in pred.items():
                out.setdefault(prefix + method, []).append(p)
        model = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=80,
            max_leaf_nodes=7,
            min_samples_leaf=35,
            l2_regularization=3,
            early_stopping=False,
            random_state=65,
        )
        model.fit(rich[:n][mask], y[mask, j + 1] > 0, sample_weight=weights[mask])
        out.setdefault("boost", []).append(model.predict_proba(rich)[:, 1])
    return {k: np.column_stack(v) for k, v in out.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    panel, coast, patches = load(root)
    save(root, panel, coast, predict(panel, coast, patches), "transition")
