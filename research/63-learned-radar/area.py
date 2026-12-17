"""Post hoc test of neural localization at rank LK's predicted area."""

import json
import sys
from pathlib import Path

import numpy as np
from learned import HERE, infer
from measure import save, sums, terms
from radar_inputs import shards


def match(scores, coverage):
    if scores.shape != coverage.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid input maps")
    a = scores.reshape(-1, 82 * 82)
    b = coverage.reshape(a.shape)
    out = np.zeros(a.shape, np.uint8)
    for row, p, q in zip(out, a, b, strict=True):
        n = int((q >= 128).sum())
        if n:
            row[np.lexsort((255 - q, -p))[:n]] = 1
    return out.reshape(scores.shape)


def run(root, block):
    model = json.loads((HERE / "arms.json").read_bytes())["dual"]
    stats = np.zeros((3, 3, 2, 2))
    for _, x, y in shards(root, block):
        p, _ = infer(x, model)
        q = x[..., 0]
        for i, mask in enumerate((q >= 128, p >= model["cut"], match(p, q))):
            for j in range(3):
                valid = y[:, j, 0, 0] != 255
                if valid.any():
                    stats[i, j] += terms(sums(mask[valid, j]), sums(y[valid, j] > 0))
    scores = stats[..., 0] / stats[..., 1] @ np.array([0.6, 0.4])
    old = json.loads((HERE / (block + ".json")).read_bytes())["scores"]
    for row, k in zip(scores[:2], ["rank", "dual"], strict=True):
        np.testing.assert_allclose(
            row, [v["fss"] for v in old[k]["leads"].values()], atol=1e-12, rtol=0
        )
    return {"leads": scores[2].tolist(), "mean_fss": scores[2].mean()}


if __name__ == "__main__":
    save(
        HERE / "area.json",
        {k: run(Path(sys.argv[1]), k) for k in ["confirmation", "selection"]},
    )
