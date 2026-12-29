"""Export the Phase 79 tapered fit and independent replay probabilities."""
import csv
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RESEARCH.parent), str(RESEARCH / "76-station-calibration")]
from serving.tapered import summarize
import station_fit as station
from rain_target import RATE_TARGET, RATE_THRESHOLDS, labels, rate_labels
from replay_station import FUTURE, PANEL_SHA256, checksum

PATCH = "2611cf9da8598b64a1b10f136447cee7a0d34d3f610fb59757f59b75c0527ac3"
PATCH_EVAL = "193b9ad9708db620957a95e038a7b2130e0bad90579993746179df62d3210727"
TRAIN_HASH = "d972fb40c94a8d067b096970aa3fca544319a087e1e0736679d6b559144872d9"


def readings(keys):
    needed = set(keys.ravel())
    gauge = {}
    with gzip.open(station.GAUGE, "rt") as stream:
        for row in csv.DictReader(stream):
            minute = int(datetime.fromisoformat(row["target"]).timestamp() // 60)
            if minute in needed:
                if minute in gauge:
                    raise ValueError("Duplicate gauge minute")
                gauge[minute] = float(row["mm"])
    return np.asarray([[gauge[k] for k in row] for row in keys])


def load(training, matched):
    for path, digest in ((training, TRAIN_HASH), (matched, PANEL_SHA256), (station.GAUGE, station.GAUGE_SHA)):
        if checksum(path) != digest:
            raise ValueError(f"Unexpected input {path.name}")
    with np.load(matched) as data:
        panel = dict(data)
    with np.load(training) as data:
        d = dict(data)
    x = np.column_stack((np.sqrt(d["x"]), d["tracks"][:, :, :2].reshape(len(d["issue"]), 24)))
    common, left, right = np.intersect1d(d["issue"], panel["issue"] // 60, return_indices=True)
    if len(common) != 814:
        raise ValueError("Changed radar overlap")
    np.testing.assert_allclose(x[left], panel["x"][right], rtol=0, atol=1e-12)
    use = d["train"] | d["validation"]
    i, j = np.where(use)
    train = d["train"][i, j]
    issue = d["issue"][i]
    target = issue + np.array(FUTURE)[j]
    if (d["test"][use].any() or (d["train"] & d["validation"]).any()
            or target[train].max() + 2 >= issue[~train].min() - 25
            or target[~train].max() + 2 >= panel["issue"].min() // 60 - 25):
        raise ValueError("Training, development or benchmark overlap")
    keys = target[:, None] + np.arange(-2, 3)
    mm = readings(keys)
    centers = 5 * np.arange(len(i)) + 2
    total = labels(mm.ravel(), centers)
    y = rate_labels(mm.ravel(), centers)
    np.testing.assert_array_equal(total, d["labels"][i, j + 1])
    if (y < 0).any() or not np.array_equal(y > 0, total > 0):
        raise ValueError("Incomplete or inconsistent training windows")
    # Development and replay rows never contribute to scaling or model fitting.
    design = np.vstack((x[i], np.repeat(panel["x"], 3, axis=0)))
    lead = np.r_[j, np.tile(np.arange(3), len(panel["issue"]))]
    return panel, design, lead, train, d["weights"][i].astype(float), mm, y


def features(x, lead):
    if x.shape != (len(lead), 47) or not np.isfinite(x).all():
        raise ValueError("Invalid radar panel")
    i = np.arange(len(x))
    identity = np.eye(3)[lead]
    point = x[:, 3:12].reshape(-1, 3, 3)[i, lead]
    local = x[:, 12:14]
    area = x[:, 14:23].reshape(-1, 3, 3)[i, lead]
    motion = x[:, 23:].reshape(-1, 3, 8)[i, lead]
    temporal = np.column_stack([point, x[:, :3], local, local[:, 0] - local[:, 1]])
    return np.column_stack([identity, temporal, area, motion])


def logistic(x, idx, labels, w, n):
    weights = w[idx] / w[idx].mean()
    columns = np.flatnonzero(np.ptp(x[idx], axis=0) > 0)
    x = x[:, columns]
    scaler = StandardScaler().fit(x[idx], sample_weight=weights)
    z = scaler.transform(x).clip(-6, 6)
    fit = LogisticRegression(C=.05, max_iter=1000, tol=1e-7)
    fit.fit(z[idx], labels[idx], sample_weight=weights)
    np.testing.assert_array_equal(fit.classes_, np.arange(4))
    return columns, scaler, fit, fit.predict_proba(z[-n:]).reshape(-1, 3, 4)


def export(root, path, predictions):
    panel, design, lead, train, w, mm, y = load(root / "train.npz", root / "eval.npz")
    if checksum(root / "patches.npz") != PATCH or checksum(root / "patch_eval.npz") != PATCH_EVAL:
        raise ValueError("Unknown radar patches")
    with np.load(root / "train.npz") as data, np.load(root / "patches.npz") as archive:
        np.testing.assert_array_equal(archive["issue"][:len(data["issue"])], data["issue"])
        i, j = np.where(data["train"] | data["validation"])
        historical = summarize(archive["features"][i, j])
    with np.load(root / "patch_eval.npz") as data:
        np.testing.assert_array_equal(data["issue"], panel["issue"])
        matched = summarize(data["patches"].reshape(-1, 25, 25, 15))
    x = np.column_stack([features(design, lead), np.vstack([historical, matched])])
    idx = np.flatnonzero(train & (y > 0))
    proxy = np.digitize(mm.mean(1), RATE_THRESHOLDS)
    counts = np.full((4, 4), .5)
    np.add.at(counts, (proxy[idx], y[idx] - 1), w[idx])
    mapping = counts / counts.sum(1, keepdims=True)
    columns, scaler, fit, probability = logistic(x, idx, proxy, w, len(matched))
    center = np.flatnonzero(train & (mm[:, 2] > 0))
    _, _, _, control = logistic(x, center, y - 1, w, len(matched))
    result = dict(target=RATE_TARGET, columns=columns.tolist(), mean=scaler.mean_.tolist(),
                  scale=scaler.scale_.tolist(), coef=fit.coef_.tolist(),
                  intercept=fit.intercept_.tolist(), mapping=mapping.tolist())
    path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    np.savez(predictions, spatial=probability @ mapping, wet_center=control)


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
