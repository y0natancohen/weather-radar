"""Replay dry-minute sampling against frozen forecasts on the complete supported clock."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DENOMINATORS = {"dry_missing_history": 30, "dry_recent_rain": 8, "dry_no_recent_rain": 60}


def allocate(relative, budget):
    lo, hi = 0., 1. / relative.min()
    for _ in range(70):
        mid = (lo + hi) / 2
        if np.minimum(1., mid * relative).sum() < budget:
            lo = mid
        else:
            hi = mid
    rates = np.minimum(1., hi * relative)
    if not np.isclose(rates.sum(), budget):
        raise ValueError("Dry sampling budgets differ")
    return rates


def replay(rates, dry_loss, wet_sum, n_wet, true_gain):
    rng = np.random.default_rng(1501)
    estimated = []
    for _ in range(40):
        weights = (rng.random((100, len(rates))) < rates) / rates
        estimated.append((weights @ dry_loss + wet_sum) / (weights.sum(axis=1) + n_wet))
    gains = np.concatenate(estimated)
    return dict(draws=len(gains), expected_dry=float(rates.sum()),
                bias=float(gains.mean()-true_gain), rmse=float(np.sqrt(np.mean((gains-true_gain)**2))),
                wrong_sign=float(np.mean(gains * true_gain < 0)),
                gain_q025_q50_q975=np.quantile(gains, [.025,.5,.975]).tolist())


def main():
    with gzip.open(HERE / "predictions.csv.gz", "rt") as stream:
        rows = [r for r in csv.DictReader(stream) if r["supported"] == "1" and r["y"] != ""]
    y = np.array([int(r["y"]) for r in rows])
    p = np.array([float(r["p_growth"]) for r in rows])
    q = np.array([float(r["p_challenger"]) for r in rows])
    diff = (p-y)**2-(q-y)**2
    dry = y == 0
    rates = np.array([1 / DENOMINATORS[r["stratum"]] for r in rows if r["y"] == "0"])
    risk = p[dry]
    relative = .5*rates/rates.sum() + .5*risk/risk.sum()
    results = {}
    for multiple in (1, 2, 4):
        budget = multiple*rates.sum()
        for name, probs in [("gauge", allocate(rates, budget)), ("gauge_radar", allocate(relative, budget))]:
            results[f"{name}_{multiple}x"] = replay(probs,diff[dry],diff[~dry].sum(),int(y.sum()),diff.mean())
    out = dict(paired=len(rows), wet=int(y.sum()), actual_gain=float(diff.mean()), simulations=results)
    (HERE / "sampling.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()
