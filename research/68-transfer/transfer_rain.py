"""Transfer continuous Phase 66 coverage into the Phase 64 rain design."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / k) for k in ("65-transitions", "66-evolution")]
import evolution
from panel import HORIZONS, load, save, study, t


def projections(stamps, patches, rank, fit):
    candidates = {k: rank.copy() for k in ("evolution", "area", "rank_detail")}
    use = np.flatnonzero(stamps >= study.CUTOFF)
    for start in range(0, len(use), 64):
        idx = use[start : start + 64]
        scores = evolution.candidates(patches[idx], fit["area"])
        scores["evolution"] = np.stack(
            [scores[name][:, j] for j, name in enumerate(fit["methods"])], axis=1
        )
        for k, track in candidates.items():
            p = scores[k]
            if p.shape != (len(idx), 3, 25, 25) or not np.all((p >= 0) & (p <= 1)):
                raise ValueError("Invalid transferred forecast")
            track[idx, :, 0] = np.sqrt(p[:, :, 12, 12])
            track[idx, :, 2] = np.sqrt(np.einsum("nhyx,hyx->nh", p, t.WEIGHTS))
    return candidates


def forecast(train, coast, patches):
    path = evolution.HERE / "fit.json"
    ref = json.loads((evolution.HERE / "results.json").read_bytes())
    fit = json.loads(path.read_bytes())
    if (
        ref["fit_sha256"] != t.checksum(path)
        or fit["dual_sha256"] != evolution.DUAL_SHA256
    ):
        raise ValueError("Radar transfer fit differs from standalone evaluation")
    x, stamps, tracks = (
        np.concatenate([train[key], coast[key]]) for key in ("x", "issue", "tracks")
    )
    projected = projections(stamps, patches, tracks[:, :, 0], fit)
    output = {k: [] for k in projected}
    for j, _ in enumerate(HORIZONS):
        mask = train["train"][:, j]
        y = np.eye(5)[train["labels"][mask, j + 1]]
        base = t.design(x, j)[1]
        for name, tr in projected.items():
            features = np.column_stack([base, tr[:, j]])
            beta = t.replay.fit(features[: len(mask)][mask], y, train["weights"][mask])
            output[name].append(1 - softmax(features @ beta, axis=1)[:, 0])
    return {k: np.column_stack(v) for k, v in output.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    panel, coast, patches = load(root)
    save(root, panel, coast, forecast(panel, coast, patches), "tracker")
