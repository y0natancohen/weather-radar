"""Reconstruct the Phase 64 cohort, keeping split and as-of checks from Phase 63."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / "63-learned-radar"))
import rain_study as study
from rain_study import t

HORIZONS = tuple(t.LEADS)


def design(x, tracks, j):
    base = t.design(x, j)[1]
    if j:
        base = np.column_stack((base, tracks[:, j, j]))
    return base


def reconstruct(args):
    data, outputs, _ = study.verified_inputs(args)
    all_tracks = np.stack(
        [outputs[key] for key in ("rank", "combined", "tracker")], axis=2
    )
    all_x = np.vstack([data["regional"], data["coast"]])
    issue = data["stamps"]
    y = np.column_stack(
        [t.labels(data["mm"], issue + h - data["start"]) for h in (0, *HORIZONS)]
    )
    groups = np.column_stack(
        [
            t.clusters(data["mm"], issue + h - data["start"], data["start"])[0]
            for h in HORIZONS
        ]
    )
    path = R.parent / "serving/regional.json"
    fit = json.loads(path.read_bytes())
    report = json.loads((R / "64-regional/results.json").read_bytes())
    if t.checksum(path) != report["model_sha256"]:
        raise ValueError("Phase 64 model mismatch")
    t.require_target(fit)
    n = len(data["regional"])
    scores = []
    masks = []
    for j, h in enumerate(HORIZONS):
        full = design(all_x, all_tracks, j)
        p = 1 - softmax(full @ fit["coefficients"][str(h)], axis=1)[:, 0]
        scores.append(p)
        train, val, test = [
            m & (y[:n, j + 1] >= 0) for m in t.replay.splits(issue[:n], h)
        ]
        masks.append((train, val, test))
        with np.load(R / f"64-regional/lead{h}.npz") as frozen:
            use = val | test
            np.testing.assert_array_equal(issue[:n][use] * 60, frozen["issue"])
            np.testing.assert_array_equal(data["weights"][use], frozen["weight"])
            np.testing.assert_allclose(
                full[:n][use], frozen["features"], atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(p[:n][use], frozen["p"], atol=1e-10, rtol=0)
            p[np.flatnonzero(use)] = frozen["p"]
    shared = {
        "x": all_x,
        "tracks": all_tracks,
        "labels": y,
        "groups": groups,
        "issue": issue,
        "current": np.column_stack(scores),
    }
    panel = {k: v[:n] for k, v in shared.items()}
    train, validation, test = np.stack(masks, axis=2)
    panel.update(
        train=train,
        validation=validation,
        test=test,
        weights=data["weights"],
        receipt=np.arange(n) >= data["n"],
    )
    coast = {k: v[n:] for k, v in shared.items()}
    coast["test"] = data["test"]
    for name, payload in (("panel", panel), ("coast", coast)):
        print(name, len(payload["issue"]), payload["test"].sum(axis=0), flush=True)
        np.savez(args.destination / f"{name}.npz", **payload)


def load(directory):
    with (
        np.load(directory / "panel.npz") as a,
        np.load(directory / "coast.npz") as b,
        np.load(directory / "inputs/patches.npz") as p,
    ):
        np.testing.assert_array_equal(p["issue"], np.r_[a["issue"], b["issue"]])
        return dict(a), dict(b), p["features"]


def save(directory, train, coast, pred, stem):
    n = len(train["issue"])
    for name, d, idx in [
        ("panel", train, slice(None, n)),
        ("coast", coast, slice(n, None)),
    ]:
        np.savez(
            directory / f"{stem}-{name}.npz",
            issue=d["issue"],
            **{k: p[idx] for k, p in pred.items()},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "input", "output", "evidence", "destination"):
        parser.add_argument("--" + field, type=Path, required=True)
    arguments = parser.parse_args()
    arguments.panel = arguments.output / "panel.npz"
    arguments.destination.mkdir(parents=True, exist_ok=True)
    reconstruct(arguments)
