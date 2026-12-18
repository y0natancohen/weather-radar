"""Transfer the regional models to the Phase 67 receipts without changing thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_rain import HERE, HORIZONS, combine, t, write
from site_score import predict


def run(root):
    with np.load(root / "delayed.npz") as rows:
        site = dict(rows)
    chosen = json.loads((HERE / "selection.json").read_bytes())
    ref = json.loads((HERE.parent / "67-latency/results.json").read_bytes())
    t.require_target(ref)
    arms = combine(predict(root, site), chosen)
    np.testing.assert_allclose(arms["current"], site["adjusted"], atol=1e-8, rtol=0)
    result = {}
    for name, active in (
        ("strict", site["extra"] == 0),
        ("delayed", site["extra"] > 0),
    ):
        result[name] = {}
        for j, h in enumerate(HORIZONS):
            y = site["labels"][:, j]
            use = active & (y >= 0)
            wet = y[use] > 0
            earlier = ref[name]["leads"][str(h)]
            if (len(wet), int(wet.sum())) != (earlier["n"], earlier["wet"]):
                raise ValueError("Verification rows changed")
            scores = {}
            for k, p in arms.items():
                a = p[use, j]
                loss = (a - wet) ** 2
                delta = loss - (arms["current"][use, j] - wet) ** 2
                days = (site["issue"][use] + h) // 1440
                rows = list(zip(a.tolist(), wet.tolist(), strict=True))
                scores[k] = dict(
                    brier=float(loss.mean()),
                    **t.counts(rows, chosen[str(h)]["cutoffs"][k]),
                    omit_day_delta=[
                        float(delta[days != day].mean()) for day in np.unique(days)
                    ],
                )
            np.testing.assert_allclose(
                scores["current"]["brier"],
                earlier["metrics"]["adjusted"]["brier"],
                atol=1e-9,
                rtol=0,
            )
            result[name][str(h)] = {
                "n": len(wet),
                "wet": int(wet.sum()),
                "scores": scores,
            }
            print(
                name,
                h,
                len(wet),
                [
                    (k, round(scores[k]["brier"], 5), round(scores[k]["f1"], 4))
                    for k in ("current", "mixture", "nn_dual")
                ],
            )
    return {
        "target_id": t.TARGET,
        "selection": t.checksum(HERE / "selection.json"),
        "cohorts": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write(HERE / "delayed.json", run(parser.parse_args().root))
