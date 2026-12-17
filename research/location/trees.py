"""Compare location-aware tree ensembles with a fixed chronological model search."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import gps_study as study
import numpy as np
from decisions import best_threshold

SEED = 2407
SETTINGS = (
    "forest",
    "forest_wet",
    "extra",
    "extra_wet",
    "extra_smooth",
    "boost",
    "boost_wet",
    "boost_smooth",
)


def estimator(name):
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )

    if name not in SETTINGS:
        raise ValueError("Unknown tree configuration")
    options = {
        "class_weight": {0: 1, 1: 2} if name.endswith("_wet") else None,
        "random_state": SEED,
    }
    if name.startswith("boost"):
        smooth = name.endswith("_smooth")
        return HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.055,
            max_leaf_nodes=4 if smooth else 8,
            min_samples_leaf=60 if smooth else 30,
            l2_regularization=6,
            early_stopping=False,
            **options,
        )
    options.update(n_estimators=192, n_jobs=1, max_features=0.4)
    if name.startswith("extra"):
        return ExtraTreesClassifier(
            min_samples_leaf=20 if name.endswith("_smooth") else 4, **options
        )
    return RandomForestClassifier(min_samples_leaf=12, **options)


def design(x, names):
    if len(set(names)) != len(names) or x.shape[-2:] != (4, len(names)):
        raise ValueError("Expected unique feature names with four horizons")
    raw = x[..., [i for i, n in enumerate(names) if not n.startswith("refit")]]
    if not np.isfinite(raw).all():
        raise ValueError("Invalid prediction input")
    lead = np.broadcast_to(np.array([0, 15, 30, 60]), raw.shape[:-1])
    onehot = np.broadcast_to(np.eye(4), (*raw.shape[:-1], 4))
    displacement = x[..., names.index("speed")] * (lead / 5)
    return np.concatenate(
        [raw, lead[..., None], onehot, displacement[..., None]], axis=-1
    )


def fit(name, x, y):
    if (
        x.shape[:-1] != y.shape
        or y.ndim != 2
        or y.shape[1] != 4
        or not np.isin(y, [-1, 0, 1, 2, 3, 4]).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid training panel")
    known = y >= 0
    wet = (y[known] > 0).astype(int)
    if len(np.unique(wet)) != 2:
        raise ValueError("Training requires wet and dry labels")
    return estimator(name).fit(x[known], wet)


def predict(model, x):
    p = model.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(x.shape[:-1])
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid tree probability")
    return p


def oof(name, x, y, issues):
    if len(y) != len(issues) or (np.diff(issues) <= 0).any():
        raise ValueError("Issues must be unique and chronological")
    scores = np.full(y.shape, np.nan)
    for train, test in study.ml.folds(issues):
        if (
            issues[train].max() + study.ml.GAP >= issues[test].min()
            or np.isfinite(scores[test]).any()
        ):
            raise ValueError("Invalid chronological split")
        scores[test] = predict(fit(name, x[train], y[train]), x[test])
    return scores


def brier(p, y):
    if (
        p.shape != y.shape
        or y.ndim != 2
        or y.shape[1] != 4
        or not np.isin(y, [-1, 0, 1, 2, 3, 4]).all()
    ):
        raise ValueError("Invalid forecast labels")
    present = ~np.isnan(p).all(axis=1)
    keep = present[:, None] & (y >= 0)
    if not keep.any(axis=0).all() or not ((p[present] >= 0) & (p[present] <= 1)).all():
        raise ValueError("Incomplete probabilities")
    return np.mean((p - (y > 0)) ** 2, axis=0, where=keep)


def thresholds(p, y):
    brier(p, y)
    return np.array(
        [
            best_threshold(
                [
                    (float(prob), int(label > 0))
                    for prob, label in zip(col, truth, strict=True)
                    if label >= 0 and np.isfinite(prob)
                ]
            )
            for col, truth in zip(p.T, y.T, strict=True)
        ]
    )


def run(folder):
    start = monotonic()
    radar, weather, truth, reference = study.load(folder)
    train = truth["train"]
    issues = truth["issue"][train]
    names = [*radar["names"].tolist(), *weather["names"].tolist()]
    labels = truth["labels"][:, 0]
    y = labels[train]
    x = design(study.features(radar, weather, "normal"), names)
    oofs = {key: oof(key, x[train, 0], y, issues) for key in SETTINGS}
    losses = {key: brier(p, y) for key, p in oofs.items()}
    winner = min(SETTINGS, key=lambda k: losses[k][1:].mean())
    cutoffs = thresholds(oofs[winner], y)
    print("Winner", winner, "OOF thresholds", cutoffs, flush=True)
    if (labels[~train] < 0).any():
        raise ValueError("Incomplete evaluation labels")
    archive = {
        "issue": truth["issue"][~train],
        "thresholds": cutoffs,
        "choice": winner,
        "benchmark": study.ml.CONTENT_SHA256,
        "pixels": radar["pixels"],
        "train_issue": issues,
        "oof": oofs[winner],
    }

    def report(key, p):
        result = brier(p, labels[~train])
        print(key, "Now/+15/+30/+60", result, "future", result[1:].mean(), flush=True)

    report(
        "release",
        np.column_stack([1 - radar["probs"][~train, 0, 0, 0], reference["coast"]]),
    )
    for key in SETTINGS:
        model = fit(key, x[train, 0], y)
        p = predict(model, x[~train])
        print(
            key,
            "OOF future",
            losses[key][1:].mean(),
            "OOF now",
            losses[key][0],
            flush=True,
        )
        report(key, p[:, 0])
        if key == winner:
            archive["p"] = p
            for mask in ("coast", "all", "delay"):
                masked = design(study.features(radar, weather, mask), names)
                out = predict(model, masked[~train])
                archive["p_no_station" if mask == "all" else f"p_{mask}"] = out
                report(f"without_{mask}" if mask != "delay" else mask, out[:, 0])
                if mask != "delay":
                    refitted = fit(key, masked[train, 0], y)
                    report(
                        f"refit_without_{mask}", predict(refitted, masked[~train, 0])
                    )
    with NamedTemporaryFile(dir=folder, prefix="weather-trees-", delete=False) as tmp:
        path = Path(tmp.name)
        try:
            np.savez(tmp, **archive)
            tmp.flush()
            path.replace(folder / "trees.npz")
        finally:
            path.unlink(missing_ok=True)
    print("Seconds", monotonic() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
