"""Supplementary echo probability model, fitted only to earlier radar maps."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from compare import paired, summarize
from fields import score
from inventory import minute
from radar_run import DIR, OUT, RESULTS, digest, locked_selection
from replay import index, predict, quartet, read
from report import METRICS, dump
from scipy.optimize import minimize

ARMS = ("lk", "rank", "combined", "spread")
STEPS = (5, 8, 14)
WEIGHT = np.full((66, 66), 0.4 / 4100)
WEIGHT[25:41, 25:41] = 0.6 / 256
CUTS = ("20250401", "20250701", "20251001", "20260101")


def fit(gram):
    k = len(gram) - 1
    initial = np.ones(k) / k

    def loss(w):
        d = np.r_[w, -1]
        return d @ gram @ d

    result = minimize(
        loss,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * k,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(result.message)
    w = np.clip(result.x, 0, 1)
    return w / w.sum()


def gram_matrix(inputs, truth):
    values = np.stack([*inputs, truth > 0], axis=-1)[8:-8, 8:-8].reshape(
        -1, len(inputs) + 1
    )
    return (values.T * WEIGHT.ravel()) @ values


def sample(args):
    cv2.setNumThreads(1)
    t, w = args
    bank = list(predict(quartet(t), ARMS, STEPS))
    data = np.array([[p, r] for p, r, _ in bank])
    if w is not None:
        blend = np.clip(np.einsum("ha,achij->chij", w, data), 0, 16)
        blend[0] = np.clip(blend[0], 0, 1)
    result = []
    for h, step in enumerate(STEPS):
        if t + 5 * step not in index():
            result.append(None)
            continue
        y = read(t + 5 * step)[1][123:205, 123:205]
        if w is None:
            result.append(gram_matrix(data[:, 0, h], y))
        else:
            result.append([score(*z[:, h], y) for z in (*data, blend)])
    return result


def train(pool, splits):
    groups = splits["development"]
    last = {}
    for k, g in groups.items():
        last[g] = minute(k) + 70
    keys = [k for k in groups if k[-2:] in ("00", "30")]
    results = list(pool.map(sample, [(minute(k), None) for k in keys], chunksize=12))
    fits = {}
    for cut in CUTS:
        grams = [
            r
            for k, r in zip(keys, results, strict=True)
            if last[groups[k]] < minute(cut + "0000") - 30
        ]
        weights, counts = [], []
        for rows in zip(*grams, strict=True):
            valid = [row for row in rows if row is not None]
            weights.append(fit(np.mean(valid, axis=0)).tolist())
            counts.append(len(valid))
        fits[cut] = {"counts": counts, "weights": weights}
    return {
        "arms": ARMS,
        "cuts": fits,
        "transport": digest((DIR / "transport.py").read_bytes()),
    }


def evaluate(pool, splits, block, model):
    if block == "confirmation":
        locked_selection()
    groups = splits[block]
    keys = [k for k in groups if int(k[-2:]) % 15 == 0]
    w = np.array(model["cuts"][CUTS[-1]]["weights"])
    jobs = [(minute(k), w) for k in keys]
    results = list(pool.map(sample, jobs, chunksize=12))
    output = {}
    for step, rows in zip(STEPS, zip(*results, strict=True), strict=True):
        a = np.array([row for row in rows if row is not None])
        g = [groups[k] for k, row in zip(keys, rows, strict=True) if row is not None]
        stats = {
            name: {k: v for k, v in summarize(a[:, j]).items() if k in METRICS}
            for j, name in enumerate((*ARMS, "consensus"))
        }
        comparison = paired(a[:, -1], a[:, 2], g)
        for m in ("brier", "fss", "csi"):
            comparison[m].pop("leave_one_out")
        output[str(step * 5 - 10)] = {"summary": stats, "against_combined": comparison}
    return output


def export(model):
    directory = OUT / "transfer"
    data = []
    for i, name in enumerate(("lk_pure", "rank_pure", "lk_combined", "lk_spread")):
        with np.load(directory / f"{name}.npz") as z:
            if i == 0:
                stamps, inputs = z["issue"], z["inputs"]
            if (
                str(z["source"]) != model["transport"]
                or z["inputs"] != inputs
                or not np.array_equal(stamps, z["issue"])
            ):
                raise ValueError("Mismatched forecasts")
            data.append(z["projected"])
    weights = np.full((len(stamps), 3, len(ARMS)), 1 / len(ARMS))
    for cut in CUTS:
        weights[stamps >= minute(cut + "0000")] = model["cuts"][cut]["weights"]
    projected = np.einsum("nha,anhc->nhc", weights, np.stack(data))
    np.savez_compressed(
        directory / "consensus_pure.npz",
        issue=stamps,
        inputs=inputs,
        source=model["transport"],
        projected=projected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "evaluate", "export"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    splits = json.loads((OUT / "splits.json").read_text())
    path = RESULTS / "weights.json"
    if args.stage == "export":
        export(json.loads(path.read_text()))
    elif args.stage == "train":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            dump(path, train(pool, splits))
    else:
        model = json.loads(path.read_text())
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for b in ("selection", "confirmation"):
                dump(RESULTS / f"consensus-{b}.json", evaluate(pool, splits, b, model))
