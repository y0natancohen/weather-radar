"""Paired diagnostics for the location study. Counts are rain windows, not events."""

import numpy as np
from gps_model import LEADS


def mix(wet, reference):
    shares = reference[..., 1:]
    return np.concatenate(
        [(1 - wet)[..., None], wet[..., None] * shares / shares.sum(-1, keepdims=True)],
        axis=-1,
    )


def losses(y, p):
    if (
        p.shape != (*y.shape, 5)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(axis=-1), 1, atol=1e-9, rtol=0)
        or not np.isin(y, [-1, 0, 1, 2, 3, 4]).all()
    ):
        raise ValueError("Bad labels or distribution")
    cdf = p.cumsum(axis=-1)[..., :4]
    return (cdf - (y[..., None] <= np.arange(4))) ** 2


def metrics(y, p, thresholds=None):
    from decisions import counts

    loss = losses(y, p)
    report = {}
    for i, h in enumerate(LEADS):
        eligible = y[:, i] >= 0
        if not eligible.any():
            continue
        q = 1 - p[eligible, i, 0]
        target = y[eligible, i] > 0
        bins = np.minimum((10 * q).astype(int), 9)
        ece = np.abs(np.bincount(bins, weights=q - target)).sum() / len(q)
        stats = {
            "n": len(q),
            "wet": int(target.sum()),
            "forecast": float(q.mean()),
            "ece": float(ece),
            "brier": float(loss[eligible, i, 0].mean()),
            "rps": float(loss[eligible, i].mean()),
        }
        if thresholds is not None:
            stats.update(counts(zip(q, target, strict=True), thresholds[i]))
        report[str(h)] = stats
    if all(str(h) in report for h in LEADS[1:]):
        report["future"] = {
            metric: float(np.mean([report[str(h)][metric] for h in LEADS[1:]]))
            for metric in ("brier", "rps")
        }
    return report


def paired(y, p, base, issues, storms):
    if (y < 0).any():
        raise ValueError("Expected complete paired panel")
    delta = losses(y, p)[..., 0] - losses(y, base)[..., 0]
    _, days = np.unique(issues // 86400, return_inverse=True)
    n = days.max() + 1
    rng = np.random.default_rng(20261217)
    sampled = rng.integers(0, n, size=(5000, n))

    def summary(diff):
        sums = np.bincount(days, weights=diff)
        means = sums[sampled].sum(axis=1) / np.bincount(days)[sampled].sum(axis=1)
        return {
            "delta": float(np.mean(diff)),
            "interval": np.quantile(means, [0.025, 0.975]).tolist(),
        }

    out = {"future": summary(delta[:, 1:].mean(axis=-1))}
    for j, h in enumerate(LEADS):
        row = summary(delta[:, j])
        for storm in np.unique(storms[:, j]):
            mask = storms[:, j] == storm
            row[f"storm_{storm}" if storm else "dry"] = {
                "n": int(mask.sum()),
                "delta": float(delta[mask, j].mean()),
            }
        if j:
            for name, now, target in (
                ("onset", False, True),
                ("continuing", True, True),
                ("cessation", True, False),
                ("dry_both", False, False),
            ):
                mask = ((y[:, 0] > 0) == now) & ((y[:, j] > 0) == target)
                row[name] = {
                    "n": int(mask.sum()),
                    "delta": float(delta[mask, j].mean()) if mask.any() else None,
                }
        out[str(h)] = row
    return out


def attainable(y, p, baseline):
    """Can any cutoff reduce both mistakes on these labels? Never export a fitted cutoff."""
    if (y < 0).any():
        raise ValueError("Expected a complete diagnostic panel")
    out = {}
    for j, h in enumerate(LEADS):
        reference = baseline[str(h)]
        q = 1 - p[:, j, 0]
        wet = y[:, j] > 0
        sorted_idx = np.argsort(-q)
        ends = np.r_[np.diff(q[sorted_idx]) != 0, True]
        fp = np.cumsum(~wet[sorted_idx])[ends]
        fn = wet.sum() - np.cumsum(wet[sorted_idx])[ends]
        if q.max() < 1:
            fp, fn = np.r_[0, fp], np.r_[wet.sum(), fn]
        permitted = fn[fp < reference["fp"]]
        out[str(h)] = {
            "can_reduce_both": bool(np.any(permitted < reference["fn"])),
            "fewest_misses_with_fewer_false_alarms": int(permitted.min())
            if len(permitted)
            else None,
        }
    return out
