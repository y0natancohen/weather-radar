"""Mechanical paired comparison of the candidate and incumbent."""

import json
import sys
import numpy as np


def metrics(days):
    a = np.asarray(days).sum(axis=0)
    csi = np.divide(
        a[:, :, 0], a[:, :, 1], out=np.full(a.shape[:2], np.nan), where=a[:, :, 1] > 0
    )
    brier = a[:, :, 3] / a[:, :, 4]
    return dict(
        weighted=(0.6 * csi[:, 0] + 0.4 * csi[:, 1]).tolist(),
        central=csi[:, 0].tolist(),
        outer=csi[:, 1].tolist(),
        home=csi[:, 2].tolist(),
        brier=(0.6 * brier[:, 0] + 0.4 * brier[:, 1]).tolist(),
    )


def compare(candidate, baseline):
    c, b = metrics(candidate), metrics(baseline)
    delta = np.subtract(c["weighted"], b["weighted"])
    return dict(
        gain15=float(delta[2]),
        central15=c["central"][2] - b["central"][2],
        gain30=float(delta[3]),
        gain60=float(delta[4]),
    )


def safe(d):
    return d["central15"] >= 0 and min(d["gain30"], d["gain60"]) >= -0.01


def judge(selection, test, coverage):
    candidate, baseline = np.array(test)
    diff = compare(candidate, baseline)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        blocks = len(candidate) // 2
        starts = 2 * rng.integers(0, blocks, size=blocks)
        ix = np.column_stack((starts, starts + 1)).ravel()
        draws.append(compare(candidate[ix], baseline[ix])["gain15"])
    valid = np.asarray(draws)[np.isfinite(draws)]
    interval = (
        np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else [None, None]
    )
    passed = (
        coverage
        and safe(selection)
        and safe(diff)
        and min(selection["gain15"], diff["gain15"]) >= 0.01
        and len(valid) >= 1900
        and interval[0] > 0
    )
    return dict(
        verdict="PROMOTE" if passed else "HOLD",
        selection=selection,
        test=diff,
        paired_interval=interval,
        valid_draws=len(valid),
        coverage_passed=coverage,
    )


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        d = json.load(f)
    print(json.dumps(judge(d["selection"], d["test"], d["coverage"]), indent=2))
