"""Lead-aware neural forecasts from the Phase 65 radar panels."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

CUTOFF = int(datetime(2025, 4, 2, tzinfo=UTC).timestamp() / 60)
METHODS = ("nn_binary", "nn_joint", "nn_context", "nn_dual")
SEEDS = (65, 165, 265)
WIDTH = 8
PENALTY = 3.0


def training(panel, method):
    rows = np.all(panel["train"], axis=1) & np.all(panel["labels"] >= 0, axis=1)
    if method == "nn_dual":
        rows &= panel["issue"] >= CUTOFF
    if not rows.any() or np.any(panel["validation"][rows] | panel["test"][rows]):
        raise ValueError("Empty or overlapping training cohort")
    return rows


def outcomes(labels, joint):
    if labels.ndim != 2 or labels.shape[1] != 4 or not np.isin(labels, range(5)).all():
        raise ValueError("Expected four complete centered rain classes")
    future = (labels[:, 1:] > 0).astype(int)
    if joint:
        future += 2 * (labels[:, :1] > 0)
    return np.eye(4 if joint else 2)[future.ravel()]


def context(archive, issue):
    with np.load(archive) as data:
        np.testing.assert_array_equal(data["issue"], issue)
        patch = data["features"]
    if patch.shape != (len(issue), 3, 25, 25, 15) or patch.dtype != np.uint8:
        raise ValueError("Expected Phase 63 patch bank")
    center = patch[:, :, 12, 12, 2:14].astype(float) / 255
    # Diagnose approaching rain even when the center pixel misses the storm.
    peak = patch[..., 1].max(axis=(2, 3)) / 255
    spread = patch[..., 1].std(axis=(2, 3), dtype=np.float32) / 255
    return np.concatenate([center, peak[..., None], spread[..., None]], axis=-1)


def features(x, tracks, method, patch=None):
    n = len(x)
    if x.shape != (n, 23) or tracks.shape != (n, 3, 3, 4):
        raise ValueError("Incorrect Phase 65 dimensions")
    parts = [
        np.broadcast_to(np.eye(3), (n, 3, 3)),
        np.broadcast_to(x[:, None, [0, 1, 2, 12, 13]], (n, 3, 5)),
        x[:, 3:12].reshape(n, 3, 3),
        x[:, 14:].reshape(n, 3, 3),
        tracks[:, :, :2].reshape(n, 3, 8),
    ]
    if method == "nn_dual":
        parts.append(tracks[:, :, 2, ::2])
    elif method == "nn_context":
        if patch is None or patch.shape != (n, 3, 14):
            raise ValueError("Expected spatial radar summaries")
        parts.append(patch)
    elif method not in METHODS:
        raise ValueError("Unknown neural arm")
    values = np.concatenate(parts, axis=-1)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite radar features")
    return values


def forward(params, x, classes, *, multiply=np.matmul):
    width = x.shape[1] * WIDTH
    hidden = np.tanh(multiply(x, params[:width].reshape(-1, WIDTH)))
    combined = np.column_stack([x, hidden])
    scores = multiply(combined, params[width:].reshape(-1, classes))
    return scores, hidden, combined


def objective(params, x, y, weights):
    classes = y.shape[1]
    scores, hidden, combined = forward(params, x, classes)
    logp = log_softmax(scores, axis=1)
    residual = (np.exp(logp) - y) * weights[:, None]
    delta = (residual @ params[-WIDTH * classes :].reshape(WIDTH, classes).T) * (
        1 - hidden**2
    )
    grad = np.concatenate([(x.T @ delta).ravel(), (combined.T @ residual).ravel()])
    penalty = params.copy()
    # Column zero is a constant. Exclude both bias vectors from shrinkage.
    penalty[:WIDTH] = 0
    start = x.shape[1] * WIDTH
    penalty[start : start + classes] = 0
    value = -weights @ np.sum(y * logp, axis=1) + PENALTY * (penalty @ penalty) / 2
    return value, grad + PENALTY * penalty


def standardize(matrix, mean, scale):
    z = ((matrix - mean) / scale).clip(-6, 6)
    return np.concatenate([np.ones((*z.shape[:2], 1)), z], axis=-1)


def fit(matrix, rows, labels, weights, joint):
    y = outcomes(labels[rows], joint)
    w = np.repeat(weights[rows] / 3, 3)
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Invalid training weights")
    train = matrix[rows].reshape(len(y), -1)
    mean = np.average(train, weights=w, axis=0)
    scale = np.sqrt(np.average((train - mean) ** 2, weights=w, axis=0)).clip(min=0.2)
    x = standardize(matrix[rows], mean, scale).reshape(len(y), -1)
    classes = y.shape[1]
    size = WIDTH * x.shape[1] + (WIDTH + x.shape[1]) * classes
    members = []
    for seed in SEEDS:
        params = np.random.default_rng(seed).normal(0, 0.1, size)
        result = minimize(
            objective,
            params,
            args=(x, y, w),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 4000, "ftol": 1e-7, "maxcor": 25},
        )
        if not result.success:
            raise RuntimeError(result.message)
        members.append(result.x)
    return mean, scale, np.stack(members), classes


def infer(matrix, mean, scale, params, classes):
    z = standardize(matrix, mean, scale)
    predictions = []
    for member in params:
        logits, _, _ = forward(member, z.reshape(-1, z.shape[-1]), classes)
        p = softmax(logits, axis=1)[:, 1::2].sum(axis=1).reshape(-1, 3)
        if not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Invalid forecast probabilities")
        predictions.append(p)
    return np.mean(predictions, axis=0)


def validation(panel, p):
    scores = []
    for i, use in enumerate(panel["validation"].T):
        y = panel["labels"][use, i + 1]
        if (y < 0).any():
            raise ValueError("Incomplete validation labels")
        scores.append(
            float(np.average((p[use, i] - (y > 0)) ** 2, weights=panel["weights"][use]))
        )
    return scores


def run(root, archive):
    folder = root / "neural"
    folder.mkdir(exist_ok=True)
    with np.load(root / "panel.npz") as data:
        panel = dict(data)
    with np.load(root / "coast.npz") as data:
        coast = {k: data[k] for k in ("issue", "x", "tracks")}
    n = len(panel["issue"])
    issue, x, tracks = [np.concatenate((panel[k], coast[k])) for k in coast]
    bank = context(archive, issue)
    scores = {"current": validation(panel, panel["current"])}
    regional = {"issue": panel["issue"]}
    spatial = {"issue": coast["issue"]}
    fits = {}
    for method in METHODS:
        mask = training(panel, method)
        values = features(x, tracks, method, bank)
        rows = np.flatnonzero(mask)
        # Coast labels never enter the optimizer, even on overlapping issues.
        trained = fit(
            values, rows, panel["labels"], panel["weights"], method != "nn_binary"
        )
        for name, value in zip(
            ("mean", "scale", "params", "classes"), trained, strict=True
        ):
            fits[f"{method}_{name}"] = value
        p = infer(values, *trained)
        regional[method], spatial[method] = p[:n], p[n:]
        scores[method] = validation(panel, p[:n])
        print(method, int(mask.sum()), scores[method], flush=True)
    np.savez(folder / "fits.npz", **fits)
    np.savez(folder / "predictions.npz", **regional)
    np.savez(folder / "coast.npz", **spatial)
    (folder / "validation.json").write_text(
        json.dumps(scores, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    run(args.root, args.archive)
