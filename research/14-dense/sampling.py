"""Replace one diagnostic day's sampled loss with its census, and replay the sampling design."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WINTER = HERE.parent / "13-winter"
MODELS = ("growth", "live", "challenger")


def main():
    full = json.loads((HERE / "dense.json").read_text())["rows"]
    day = [r for r in full if r["supported"] and r["y"] is not None]
    old = json.loads((WINTER / "manifest.json").read_text())["rows"]
    selected = {r["scan"]:r for r in old if r["weighted"] and r["supported"]}
    expected = {s for s in selected if s in {r["scan"] for r in full}}
    found = {r["scan"] for r in day if r["original_weight"] is not None}
    if found != expected or any(r["original_weight"] != selected[r["scan"]]["weight"] for r in day if r["scan"] in found):
        raise ValueError("Paired day sample changed")
    baseline = json.loads((WINTER / "scores.json").read_text())["panels"]["weighted"]["metrics"]
    mass = sum(r["weight"] for r in selected.values())
    weights = np.asarray([r["original_weight"] or 0 for r in day])
    scores = {}
    for k in MODELS:
        losses = np.array([(r["p_"+k] - r["y"])**2 for r in day])
        total = mass * baseline["scores"][k]["brier"]
        replaced = total - weights @ losses + losses.sum()
        scores[k] = replaced / (mass - weights.sum() + len(day))
    delta = np.array([(r["p_growth"]-r["y"])**2-(r["p_challenger"]-r["y"])**2 for r in day])
    denominator = np.array([{"wet":1,"dry_missing_history":30,"dry_recent_rain":8,"dry_no_recent_rain":60}[r["stratum"]] for r in day])
    original = 1 / denominator
    dry = np.array([r["y"] == 0 for r in day])
    # Both designs retain all wet targets and have the same expected dry verification cost.
    risk = np.array([r["p_growth"] for r in day])
    relative = .5 * original[dry] / original[dry].sum() + .5 * risk[dry] / risk[dry].sum()
    budget = original[dry].sum()
    lo, hi = 0., 1. / relative.min()
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.minimum(1., mid * relative).sum() < budget:
            lo = mid
        else:
            hi = mid
    risk_design = original.copy()
    risk_design[dry] = np.minimum(1., hi * relative)
    if not np.isclose(risk_design[dry].sum(), budget):
        raise ValueError("Mismatched expected dry sample budget")
    simulations = {}
    for name, probabilities in [("gauge_only", original), ("gauge_and_radar", risk_design)]:
        rng = np.random.default_rng(1402)
        gains = []
        for _ in range(20):
            draws = (rng.random((500, len(day))) < probabilities) / probabilities
            included = draws.sum(axis=1)
            gains.extend((draws[included > 0] @ delta / included[included > 0]).tolist())
        gains = np.asarray(gains)
        simulations[name] = dict(samples=len(gains), expected_dry=budget,
                                 rmse=float(np.sqrt(np.mean((gains-delta.mean())**2))),
                                 wrong_sign_frequency=float(np.mean(delta.mean()*gains<0)),
                                 gain_quantiles=np.quantile(gains,[.025,.5,.975]).tolist())
    result = dict(supported=len(day), original_supported=len(found),
                  winter_brier_replacing_one_day=scores,
                  winter_relative_gain=1-scores["challenger"]/scores["growth"],
                  full_day_gain=float(delta.mean()), realized_sample_gain=float(np.average(delta,weights=weights)),
                  simulations=simulations)
    (HERE/"sampling.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
