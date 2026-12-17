"""Train a five-class Now estimate and compare it on chronological splits."""
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "57-now"))
from fit import ZONE, features, fit, sample
from champion import load_model
from rain_target import labels as rain_labels
from nowcast import coefficients


def historical():
    with gzip.open(HERE / "local.csv.gz") as f:
        rows = np.loadtxt(f, delimiter=",")
    with gzip.open(HERE.parent / "57-now/projections.csv.gz") as f:
        issues = np.loadtxt(f, delimiter=",", skiprows=1, usecols=0)
    np.testing.assert_array_equal(rows[:, 0], issues)
    counts, ranks = rows[:, [1, 3]], rows[:, [2, 4]]
    if not np.isin(counts, np.arange(10)).all() or not ((counts <= ranks) & (ranks <= 16*counts)).all():
        raise ValueError("Invalid historical radar neighborhoods")
    growth, rank, persistence, labels, weights, _ = sample()
    return issues, features(growth, rank, persistence), rows[:, 1:]/9, labels, weights


def splits(issues):
    january, july = [datetime(2026, month, 1, tzinfo=ZONE).timestamp()/60 for month in (1, 7)]
    return (issues+2 < january, (issues-25 >= january) & (issues+2 < july), issues-25 >= july)


def log_loss(probabilities, labels, weights):
    likelihood = np.where(labels == 0, probabilities[:, 0], probabilities[:, 1:].sum(axis=1))
    return np.average(-np.log(likelihood), weights=weights)


def select(x, local, y, w, train, validation):
    candidates = []
    for columns in ([], [0, 2], [1, 3], [0, 1, 2, 3]):
        for root in ([False, True] if columns else [False]):
            observed = local[:, columns]
            design = np.column_stack([x, np.sqrt(observed) if root else observed])
            for penalty in (0.25, 1, 4, 16):
                # Dividing the data weights scales the relative L2 penalty in the frozen fitter.
                beta = fit(design[train], np.eye(5)[y[train]], w[train]/penalty)
                probs = softmax(design[validation] @ beta, axis=1)
                loss = log_loss(probs, y[validation], w[validation])
                candidates.append((loss, columns, root, penalty))
    return min(candidates, key=lambda row: row[0])


def recent():
    with gzip.open(HERE / "recent.csv.gz") as f:
        rows = np.loadtxt(f, delimiter=",")
    y = rain_labels(rows[:, 8:].ravel(), np.arange(len(rows))*5+2)
    if (y < 0).any() or not (np.diff(rows[:, 0]) > 0).all():
        raise ValueError("Missing recent gauge minutes or unordered issues")
    return features(*rows[:, 1:4].T), rows[:, 4:8]/9, y, np.ones(len(y))


def score(x, local, y, w, beta):
    old = json.loads((HERE.parent / "07-point/lock.json").read_bytes())["finalist"]["maps"]["5/5"]
    z = (x[:, 1]**2-old["mean"][0])/old["scale"][0]
    q = 1/(1+np.exp(-old["beta"][0]-old["beta"][1]*z))
    frozen = np.array(json.loads((HERE.parent / "57-now/model.json").read_bytes()))
    wet = y > 0
    print(len(y), "rows,", wet.sum(), "wet, weighted prevalence", np.average(wet, weights=w))
    for name, probs in [
        ("single-minute", np.column_stack([1-q, q[:, None]*load_model()[1]])),
        ("phase57", softmax(x @ frozen, axis=1)),
        ("local", softmax(np.column_stack([x, np.sqrt(local[:, [1, 3]])]) @ beta, axis=1)),
    ]:
        rain = probs[:, 1:].sum(axis=1)
        errors = (probs - np.eye(5)[y]).cumsum(axis=1)[:, :4]**2
        print(name, "log loss, Brier, RPS, mean rain", log_loss(probs, y, w),
              np.average(np.column_stack([errors[:, 0], errors.mean(axis=1), rain]), axis=0, weights=w))
        for group, mask in (("wet", wet), ("dry", ~wet), ("forecast below 1%", rain < .01)):
            if mask.any():
                print(group, mask.sum(), "forecast, observed, below 1%, above 50%",
                      np.average(np.column_stack([rain, wet, rain < .01, rain > .5])[mask],
                                 weights=w[mask], axis=0))


if __name__ == "__main__":
    issue, x, local, y, w = historical()
    train, validation, test = splits(issue)
    loss, columns, root, penalty = select(x, local, y, w, train, validation)
    print("train, validation, loss, columns, square root, penalty",
          train.sum(), validation.sum(), loss, columns, root, penalty)
    if columns != [1, 3] or not root:
        raise ValueError("Selected features differ from the serving model")
    refit = train | validation
    design = np.column_stack([x, np.sqrt(local[:, columns])])
    # The default loss tolerance can stop before the low-magnitude
    # coefficients converge across BLAS implementations.
    beta = fit(design[refit], np.eye(5)[y[refit]], w[refit]/penalty, ftol=1e-14)
    np.testing.assert_allclose(beta, coefficients(), atol=1e-5, rtol=1e-4)
    score(x[test], local[test], y[test], w[test], coefficients())
    score(*recent(), coefficients())
