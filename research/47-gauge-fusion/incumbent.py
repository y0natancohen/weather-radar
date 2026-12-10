"""Pair Coast forecasts to the established five-class reference on its own issue-time gate."""

import argparse
import json
import pickle

import numpy as np
from experiment import HERE, assemble, predict
from features47 import Network
from panel import CACHE, CLOCK
from results import verify


def evaluate(r, p, baseline, alpha, mask):
    result = verify(r, alpha * p + (1 - alpha) * baseline, baseline, mask)
    result["incumbent"] = result.pop("radar")
    return result


def main(archive):
    net = Network()
    winner = json.loads((HERE / "lock-pooled-10.json").read_text())["winner"]["full"]
    model = pickle.loads((CACHE / "fits-pooled-10" / (winner + ".pkl")).read_bytes())
    out = {"fusion": winner}
    with np.load(archive) as ref:
        for split, other in (("select", "selection"), ("test", "confirmation")):
            x, n, r = assemble(net, split, [net.sites.index("coast")], (), "full")
            p = predict(model, x, n, winner)
            period = ref["split"]
            lookup = {
                (t, h): i
                for i, (t, h) in enumerate(zip(ref["issue"], ref["lead"]))
                if period[i] == other
            }
            matched = [
                (i, lookup[key])
                for i, (t, _, h, *_) in enumerate(r)
                if (key := (CLOCK[t] * 60, h)) in lookup
            ]
            i, j = np.array(matched).T
            y = ref["y"][j] > 0
            if not np.array_equal(y, r[i, 3]):
                raise ValueError(
                    f"Ground truth differs on {np.sum(y != r[i, 3])} paired rows"
                )
            r, p = r[i], p[i]
            active = ref["active"][j]
            baseline = 1 - ref["reference"][j, 0]

            if split == "select":
                grid = {
                    a: evaluate(r, p, baseline, a, active)["model"]
                    for a in (0, 0.25, 0.5, 0.75, 1)
                }
                alpha = min(grid, key=grid.get)
                out.update(weight=alpha, selection_grid=grid)
            out[split] = {
                "matched": len(r),
                "active": evaluate(r, p, baseline, alpha, active),
                "fusion_alone": evaluate(r, p, baseline, 1, active),
                "all_matched": evaluate(r, p, baseline, alpha, np.ones(len(r), bool)),
                "leads": {
                    int(h): evaluate(r, p, baseline, alpha, active & (r[:, 2] == h))
                    for h in np.unique(r[:, 2])
                },
            }
    (HERE / "coast-comparison.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    main(parser.parse_args().archive)
