"""Fit an ordinal recalibration and audit dry/wet performance at +15 minutes."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "33-storms"))
import experiment as storms


def main():
    prior = storms.prior
    batch = storms.load()
    coeff = json.loads((prior.HERE / "model.json").read_text())["growth_coefficients"]["15"]
    shares = np.array(prior.old_training()["baseline"]["15"][1:])
    shares /= shares.sum()

    def predict(x, offsets):
        wet = expit(logit(prior.growth_probability(x[:, 0], coeff)) + offsets[0])
        mix = softmax(np.log(shares) + offsets[1] * np.arange(4))
        return np.column_stack((1 - wet, wet[:, None] * mix))

    _, labels, _, weights, features = batch["train"]
    chosen = weights > 0

    def objective(offsets):
        return 100 * storms.score(predict(features[chosen], offsets), labels[chosen], weights[chosen])

    fit = minimize(objective, np.zeros(2), method="L-BFGS-B", bounds=[(-3, 3)] * 2)
    if not fit.success:
        raise RuntimeError(fit.message)
    report = {"offsets": fit.x.tolist(), "splits": {}}
    for split, (t, y, g, w, x) in batch.items():
        chosen = w > 0
        t, y, g, w, x = (a[chosen] for a in (t, y, g, w, x))
        wet = y > 0
        ref = predict(x, [0, 0])
        p = predict(x, fit.x)
        results = {"dry_n": int(sum(~wet)), "wet_n": int(sum(wet)),
                   "observed_wet": np.average(wet, weights=w)}
        for name, probs in [("champion", ref), ("challenger", p)]:
            errors = prior.ranked_errors(probs, y).mean(axis=1)
            results[name] = {"rps": np.average(errors, weights=w),
                             "dry_rps": errors[~wet].mean(), "wet_rps": errors[wet].mean(),
                             "predicted_wet": np.average(1 - probs[:, 0], weights=w)}
        if split == "confirmation":
            results["comparison"] = storms.metrics(p, ref, t, y, g, w)
            dry_only = np.zeros_like(ref)
            dry_only[:, 0] = 1
            results["always_dry_rps"] = storms.score(dry_only, y, w)
        report["splits"][split] = results
    (HERE / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
