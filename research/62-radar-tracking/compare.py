"""Geographic pooling and paired event-block inference for radar fields."""

import numpy as np
from fields import (
    BINS,
    CELLS,
    CUTS,
    GRID,
    LOSS,
    N_BINS,
    OVERLAP,
    POINTS,
    SIZE,
    WIDTHS,
    ZONES,
)

WEIGHTS = (0.6, 0.4)
DRAWS = 5000
SEED = 62


def _ratio(x, y):
    return float(x / y) if y else None


def _weighted(first, second):
    if first is None or second is None:
        return None
    return WEIGHTS[0] * first + WEIGHTS[1] * second


def _confusion(counts, size):
    hits, false, missed = map(int, counts)
    return {
        "hits": hits,
        "false": false,
        "missed": missed,
        "correct_clear": size - hits - false - missed,
        "csi": _ratio(hits, hits + false + missed),
        "precision": _ratio(hits, hits + false),
        "recall": _ratio(hits, hits + missed),
        "f1": _ratio(2 * hits, 2 * hits + false + missed),
        "area_bias": _ratio(hits + false, hits + missed),
    }


def _echo(row, size):
    result = _confusion(row[:3], size)
    result["fss1"] = result["f1"]
    for width, (err, ref) in zip(WIDTHS, row[3:].reshape(-1, 2)):
        result[f"fss{width}"] = _ratio(ref - err, ref)
    return result


def _loss(loss, counts, bins, size):
    wet, clear, absolute = loss
    hits, false, missed = counts
    return {
        "brier": float((wet + clear) / size),
        "wet_brier": _ratio(wet, hits + missed),
        "clear_brier": _ratio(clear, size - hits - missed),
        "rank_mae": _ratio(absolute, hits + false + missed),
        "reliability": [
            {
                "lower": i / N_BINS,
                "count": int(n),
                "mean_prob": _ratio(p, n),
                "observed": _ratio(o, n),
            }
            for i, (n, p, o) in enumerate(bins)
        ],
    }


def _validate(stats):
    if (
        stats.ndim != 2
        or stats.shape[1] != SIZE
        or not len(stats)
        or not np.isfinite(stats).all()
    ):
        raise ValueError(f"expected nonempty, finite n×{SIZE} statistics")


def summarize(stats):
    """Pool by zone before applying fixed geographic weights. Undefined scores stay null."""
    _validate(stats)
    return summarize_totals(stats.sum(axis=0, dtype=np.float64), len(stats))


def summarize_totals(sums, n):
    if n <= 0 or sums.shape != (SIZE,) or not np.isfinite(sums).all():
        raise ValueError(
            "Expected finite pooled statistics and a positive origin count"
        )
    overlaps = sums[OVERLAP].reshape(3, 2, 9)
    losses = sums[LOSS].reshape(2, 3)
    reliability = sums[BINS].reshape(2, N_BINS, 3)
    grid = sums[GRID].reshape(9, 3)
    by_cut = {}
    for cut, rows in zip(CUTS, overlaps):
        zones = [_echo(row, n * size) for row, size in zip(rows, CELLS)]
        names = [
            "csi",
            "precision",
            "recall",
            "f1",
            "area_bias",
            "fss1",
            "fss5",
            "fss9",
            "fss17",
        ]
        if cut == 1:
            for i, zone in enumerate(zones):
                zone.update(_loss(losses[i], rows[i, :3], reliability[i], n * CELLS[i]))
            names.extend(["brier", "wet_brier", "clear_brier", "rank_mae"])
        weighted = {key: _weighted(zones[0][key], zones[1][key]) for key in names}
        by_cut[str(cut)] = dict(zip(ZONES, zones), weighted=weighted)
    lattice = _confusion(grid.sum(axis=0), n * len(POINTS))
    lattice["points"] = {
        f"grid_{x}_{y}": _confusion(row, n) for (x, y), row in zip(POINTS, grid)
    }
    primary = by_cut["1"]
    return dict(
        origins=n,
        fss=primary["weighted"]["fss9"],
        **primary["weighted"],
        central_csi=primary["central"]["csi"],
        core_csi=by_cut["9"]["weighted"]["csi"],
        by_cut=by_cut,
        lattice_csi=lattice["csi"],
        lattice=lattice,
    )


def fss_terms(stats):
    rows = stats[..., OVERLAP].reshape(*stats.shape[:-1], 3, 2, 9)[..., 0, :, :]
    return np.stack((rows[..., 6] - rows[..., 5], rows[..., 6]), axis=-1)


def _terms(stats):
    """n × metric × zone × (numerator, denominator), additive before weighting."""
    rows = stats[:, OVERLAP].reshape(-1, 3, 2, 9)[:, 0]
    losses = stats[:, LOSS].reshape(-1, 2, 3)
    terms = np.empty((len(stats), 3, 2, 2))
    terms[:, 0] = fss_terms(stats)
    terms[:, 1, :, 0] = rows[:, :, 0]
    terms[:, 1, :, 1] = rows[:, :, :3].sum(axis=-1)
    terms[:, 2, :, 0] = losses[:, :, :2].sum(axis=-1)
    terms[:, 2, :, 1] = CELLS
    return terms


def _gains(totals):
    num, den = totals[..., 0], totals[..., 1]
    zone = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    scores = zone @ WEIGHTS
    return (scores[..., 0, :] - scores[..., 1, :]) * [1, 1, -1]


def _number(x):
    return float(x) if np.isfinite(x) else None


def paired(candidate, baseline, groups):
    """Resample whole paired events. Positive gains favor the candidate, including Brier."""
    _validate(candidate)
    _validate(baseline)
    groups = np.asarray(groups)
    if candidate.shape != baseline.shape or groups.shape != (len(candidate),):
        raise ValueError("require one common event id per pair of origins")

    def observed_counts(a):
        counts = a[:, OVERLAP].reshape(-1, 3, 2, 9)
        return counts[..., 0] + counts[..., 2]

    if not np.array_equal(observed_counts(candidate), observed_counts(baseline)):
        raise ValueError("paired fields disagree on observed echo counts")
    ids, index = np.unique(groups, return_inverse=True)
    n = len(ids)
    blocks = np.zeros((n, 2, 3, 2, 2))
    np.add.at(blocks[:, 0], index, _terms(candidate))
    np.add.at(blocks[:, 1], index, _terms(baseline))
    pooled = blocks.sum(axis=0)
    full = _gains(pooled)
    events = _gains(blocks)
    leave = _gains(pooled - blocks)
    rng = np.random.default_rng(SEED)
    samples = np.empty((DRAWS, 3))
    # Keep draw storage bounded even on multi-year calendars.
    chunk = max(1, 100000 // n)
    for start in range(0, DRAWS, chunk):
        count = min(chunk, DRAWS - start)
        draws = rng.integers(n, size=(count, n))
        samples[start : start + count] = _gains(blocks[draws].sum(axis=1))
    result = {"groups": n, "draws": DRAWS, "seed": SEED}
    for j, name in enumerate(("fss", "csi", "brier")):
        valid = samples[np.isfinite(samples[:, j]), j]
        supported = events[np.isfinite(events[:, j]), j]
        result[name] = {
            "gain": _number(full[j]),
            "ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
            "valid_fraction": len(valid) / DRAWS,
            "equal_event_gain": float(supported.mean()) if len(supported) else None,
            "valid_events": len(supported),
            "leave_one_out": {str(k): _number(v) for k, v in zip(ids, leave[:, j])},
        }
    return result
