"""Paired station/lead-balanced verification with network-wide weather blocks."""

import json
from pathlib import Path

import numpy as np
from sources import CACHE

HERE = Path(__file__).resolve().parent
FOLDS = ("coast", "kfar", "dagan", "ashdod", "hadera")
META = {"rows", "fields", "availability"}


def verify(rows, p, reference, mask):
    r = rows[mask]
    if not len(r):
        return None
    y = r[:, 3]
    pred = p[mask]
    loss = (pred - y) ** 2
    ref = (reference[mask] - y) ** 2
    # Group by verification time, so simultaneous sites and overlapping leads travel together.
    times = rows[:, 0] + rows[:, 2] // 5 + 1
    wet = np.unique(times[rows[:, 3] > 0])
    t = times[mask]
    blocks = -(t // 288) - 1
    if len(wet):
        for i, storm in enumerate(
            np.split(wet, np.flatnonzero(np.diff(wet) > 144) + 1)
        ):
            blocks[(t >= storm[0] - 72) & (t <= storm[-1] + 72)] = i
    block_ids, b = np.unique(blocks, return_inverse=True)
    groups, g = np.unique(r[:, 1:3], axis=0, return_inverse=True)
    size = (len(block_ids), len(groups))

    def totals(w):
        return np.bincount(b * size[1] + g, weights=w, minlength=np.prod(size)).reshape(
            size
        )

    counts = totals(np.ones(len(y)))

    def macro(v):
        return float(np.mean(totals(v).sum(0) / counts.sum(0)))

    gain = totals(ref - loss)
    draws = np.random.default_rng(4709).multinomial(
        size[0], np.ones(size[0]) / size[0], size=1500
    )
    denom = draws @ counts
    eligible = np.all(denom > 0, axis=1)
    interval = None
    if size[0] >= 2 and eligible.sum() >= 100:
        boot = np.mean((draws[eligible] @ gain) / denom[eligible], axis=1)
        interval = list(np.quantile(boot, [0.025, 0.975]))
    return {
        "cases": len(y),
        "wet": int(y.sum()),
        "blocks": size[0],
        "wet_blocks": int(sum(block_ids >= 0)),
        "unique_wet_windows": len(np.unique(r[y > 0, 0] + r[y > 0, 2] // 5)),
        "cells": size[1],
        "model": macro(loss),
        "radar": macro(ref),
        "gain": macro(ref - loss),
        "ci": interval,
        "wet_probability": float(pred.mean()),
        "wet_frequency": float(y.mean()),
        "dry_probability": float(pred[y == 0].mean()) if np.any(y == 0) else None,
        "wet_case_probability": float(pred[y == 1].mean()) if np.any(y == 1) else None,
    }


def read_fold(fold, width, split, mode, delay):
    tag = f"{fold}-{width}"
    choice = json.loads((HERE / f"lock-{tag}.json").read_text())["winner"][mode]
    with np.load(CACHE / f"pred-{tag}-{split}-{mode}-{delay}.npz") as p:
        return p["rows"], p[choice], p["radar"], p["all_masked"], choice


def report(folds, width, split, mode, delay, names):
    rec = [read_fold(f, width, split, mode, delay) for f in folds]
    r, p, ref, all_model = [np.concatenate([o[i] for o in rec]) for i in range(4)]
    active = (r[:, 4] > 0) & (r[:, 5] > 0)
    cases = {
        "active": active,
        "scheduled": np.ones(len(r), bool),
        "valid_radar": r[:, 5] > 0,
    }
    out = {k: verify(r, p, ref, m) for k, m in cases.items()}
    out["all_masked"] = verify(r, all_model, ref, active)
    if delay:
        base_records = [read_fold(f, width, split, mode, 0) for f in folds]
        normal = np.concatenate([o[0] for o in base_records])
        np.testing.assert_array_equal(r[:, :4], normal[:, :4])
        current = np.concatenate([o[1] for o in base_records])
        fixed = normal[:, 4].astype(bool) & normal[:, 5].astype(bool)
        lagged = verify(r, p, current, fixed)
        lagged["normal_delay_model"] = lagged.pop("radar")
        out["extra_delay_on_normal_gate"] = lagged
    out["choices"] = {f: o[-1] for f, o in zip(folds, rec)}
    out["sites"] = {
        names[j]: verify(r, p, ref, active & (r[:, 1] == j)) for j in np.unique(r[:, 1])
    }
    out["leads"] = {
        int(h): verify(r, p, ref, active & (r[:, 2] == h)) for h in np.unique(r[:, 2])
    }
    if len(folds) == 1:
        path = CACHE / f"pred-{folds[0]}-{width}-{split}-{mode}-{delay}.npz"
        with np.load(path) as a:
            out["available"] = dict(zip(a["fields"], a["availability"], strict=True))
            if not delay:
                out["radar_network"] = verify(r, a["radar_network"], ref, active)
                out["arms"] = {
                    k: verify(r, a[k], ref, active)["model"]
                    for k in a.files
                    if k not in META
                }
    return out


def main():
    with np.load(CACHE / "panel.npz") as panel:
        names = panel["names"]
    out = {}
    for split in ("test", "spring", "city"):
        for mode in ("full", "hidden"):
            for delay in (0, 10):
                for width in (10, 15) if split == "city" else (10,):
                    key = f"{split}-{width}-{mode}-{delay}"
                    out[key] = report(["pooled"], width, split, mode, delay, names)
        if split != "city":
            for delay in (0, 10):
                out[f"{split}-strict-{delay}"] = report(
                    FOLDS, 10, split, "hidden", delay, names
                )
    (HERE / "scores.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
