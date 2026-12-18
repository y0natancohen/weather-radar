"""Check the frozen choices at the second station, without fitting on its labels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import transfer_rain
from compare_rain import HERE, HORIZONS, combine, write
from panel import design, load, t
from scipy.special import softmax

sys.path.insert(0, str(HERE.parent / "65-transitions"))
import neural
import transitions


def predict(root, site):
    previous = json.loads((HERE.parent / "64-regional/secondary.json").read_bytes())
    model = HERE.parents[1] / "serving/regional.json"
    if previous["model_sha256"] != t.checksum(model):
        raise ValueError("Invalid regional fit")
    beta = json.loads(model.read_bytes())["coefficients"]
    current = []
    for j, h in enumerate(HORIZONS):
        scores = design(site["x"], site["tracks"], j) @ beta[str(h)]
        p = 1 - softmax(scores, axis=1)[:, 0]
        current.append(p)
    train, _, patch = load(root)
    n = len(train["issue"])
    patch = np.concatenate([patch[:n], site["patch"]])
    with np.load(root / "neural/fits.npz") as fit:
        nn = neural.infer(
            neural.features(site["x"], site["tracks"], "nn_dual"),
            fit["nn_dual_mean"],
            fit["nn_dual_scale"],
            fit["nn_dual_params"],
            int(fit["nn_dual_classes"]),
        )
    arms = {
        "current": np.column_stack(current),
        "nn_dual": nn,
        "conditional": transitions.predict(train, site, patch)["conditional"][n:],
        "evolution": transfer_rain.forecast(train, site, patch)["evolution"][n:],
    }
    return arms


def run(root):
    with np.load(root / "site.npz") as rows:
        site = dict(rows)
    chosen = json.loads((HERE / "selection.json").read_bytes())
    previous = json.loads((HERE.parent / "64-regional/secondary.json").read_bytes())
    arms = combine(predict(root, site), chosen)
    scores = {}
    for j, h in enumerate(HORIZONS):
        y = site["labels"][:, j]
        m = y >= 0
        if np.bincount(y[m], minlength=5).tolist() != previous["class_counts"][str(h)]:
            raise ValueError("Different secondary sample")
        np.testing.assert_allclose(
            np.mean((arms["current"][m, j] - (y[m] > 0)) ** 2),
            previous["scores"]["candidate"][str(h)]["brier"],
            atol=1e-8,
            rtol=0,
        )
        scores[str(h)] = {
            "n": int(m.sum()),
            "wet": int((y > 0).sum()),
            "brier": {
                k: float(np.mean((p[m, j] - (y[m] > 0)) ** 2)) for k, p in arms.items()
            },
        }
    return {
        "site": previous["site"],
        "target_id": previous["target_id"],
        "unique_targets": previous["unique_targets"],
        "selection": t.checksum(HERE / "selection.json"),
        "leads": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    result = run(parser.parse_args().root)
    write(HERE / "secondary.json", result)
    print(result["leads"])
