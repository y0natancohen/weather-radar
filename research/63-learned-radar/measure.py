"""Choose cutoffs on selection, then replay the frozen arms on historical confirmation."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from learned import HERE, REF, SMOOTH, STEPS, infer
from radar_inputs import OUT, digest, jobs_for, load, schedule

sys.path.insert(0, str(REF))
import fields
import tracker_benchmark as benchmark

CUTS = (0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.50)
CONTROLS = ("combined", "rank", "still")


def sums(x):
    # Images adjoin vertically only outside every scored neighborhood.
    return cv2.boxFilter(
        x.astype(np.uint8).reshape(-1, 82), cv2.CV_32F, (9, 9), normalize=False
    ).reshape(-1, 82, 82)


def terms(p, o):
    def zone(crop):
        a, b = p[:, *crop], o[:, *crop]
        return np.array(
            [
                np.sum(a * b, dtype=np.float64) * 2,
                np.sum(a * a + b * b, dtype=np.float64),
            ]
        )

    inner = zone(fields.INNER)
    return np.stack((inner, zone(fields.DOMAIN) - inner))


def sweep(probs, y):
    result = np.zeros((len(CUTS), 3, 2, 2))
    for j in range(3):
        valid = y[:, j, 0, 0] != 255
        truth = sums(y[valid, j] > 0) if valid.any() else None
        if truth is None:
            continue
        p = probs[valid, j]
        for i, cut in enumerate(CUTS):
            result[i, j] = terms(sums(p >= cut), truth)
    return result


def grid(job, configs):
    x, y = load(job)
    return np.stack([sweep(infer(x, c)[0], y) for c in configs.values()])


def official(job, root, configs, signature):
    block, keys, valid = job
    x, y = load(job)
    stats = np.full((len(keys), len(configs) + len(CONTROLS), 3, fields.SIZE), np.nan)
    with np.load(root / block / (keys[0] + ".npz")) as old:
        if old["keys"].tolist() != keys or str(old["signature"]) != signature:
            raise ValueError("Unpaired reference archive")
        methods = [old["names"].tolist().index(k) for k in CONTROLS]
        steps = [old["steps"].tolist().index(k) for k in STEPS]
        stats[:, : len(CONTROLS)] = old["stats"][:, methods][:, :, steps]
    for m, c in enumerate(configs.values(), len(CONTROLS)):
        p, r = infer(x, c)
        for i, j in zip(*np.where(valid)):
            stats[i, m, j] = fields.score(
                (p[i, j] >= c["cut"]).astype(np.float32), r[i, j], y[i, j]
            )
    if not np.array_equal(
        np.isfinite(stats), np.broadcast_to(valid[:, None, :, None], stats.shape)
    ):
        raise ValueError("Mismatched targets")
    return np.nan_to_num(stats)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tune(pool, jobs, retrained):
    configs = {k: {"method": k} for k in SMOOTH}
    frozen = json.loads((HERE / "arms.json").read_bytes())
    for k in ("single", "dual"):
        configs[k] = (
            json.loads((OUT / (k + ".json")).read_text()) if retrained else frozen[k]
        )
    curve = sum(pool.map(partial(grid, configs=configs), jobs))
    if np.any(curve[..., 1] <= 0):
        raise ValueError("Empty FSS denominator")
    leads = (curve[..., 0] / curve[..., 1]) @ np.array([0.6, 0.4])
    for c, rows in zip(configs.values(), leads):
        c["cut"] = CUTS[int(np.argmax(rows.mean(axis=-1)))]
        print(c["method"], c["cut"], rows.mean(axis=-1).max(), flush=True)
    return configs, {"cuts": CUTS, "leads": dict(zip(configs, leads.tolist()))}


def replay(root, block, workers, retrained):
    groups, index = schedule(root, block)
    jobs, valid = jobs_for(list(groups), index, block)
    baseline = json.loads((REF / (block + ".json")).read_text())
    selection = block == "selection"
    with ProcessPoolExecutor(
        workers, initializer=cv2.setNumThreads, initargs=(1,)
    ) as pool:
        if selection:
            configs, grid_result = tune(pool, jobs, retrained)
        else:
            if retrained:
                raise ValueError("Confirmation only accepts the published selection")
            frozen = json.loads((HERE / "selection.json").read_bytes())
            raw = (HERE / "arms.json").read_bytes()
            if digest(raw) != frozen["arms_sha256"]:
                raise ValueError("Frozen configurations changed")
            configs = json.loads(raw)
            configs.pop("smooth")
            grid_result = None
        methods = [*CONTROLS, *configs]
        calc = partial(
            official, root=root, configs=configs, signature=baseline["signature"]
        )
        totals = {}
        for (_, keys, _), batch in zip(jobs, pool.map(calc, jobs), strict=True):
            for k, row in zip(keys, batch, strict=True):
                group = groups[k]
                if group not in totals:
                    totals[group] = np.zeros_like(row)
                totals[group] += row

    def assess(winner):
        order = [winner] + [k for k in methods if k != winner]
        idx = [methods.index(k) for k in order]
        return benchmark.assess(
            order, {g: v[idx] for g, v in totals.items()}, valid.sum(axis=0)
        )

    scores = assess("rank")["scores"]
    for k in CONTROLS:
        for h, value in scores[k]["leads"].items():
            old = baseline["leads"][h]["scores"][k]
            if old["origins"] != value_count(valid, h) or value["fss"] != old["fss"]:
                raise ValueError("Reference mismatch")

    def key(k):
        return scores[k]["mean_fss"]

    if selection:
        for k in configs:
            idx = CUTS.index(configs[k]["cut"])
            np.testing.assert_allclose(
                grid_result["leads"][k][idx],
                [v["fss"] for v in scores[k]["leads"].values()],
                atol=1e-12,
                rtol=0,
            )
        winner = max(methods, key=key)
        save(OUT / "arms.json", dict(configs, smooth=configs[max(SMOOTH, key=key)]))
        signature = digest((OUT / "arms.json").read_bytes())
    else:
        winner = frozen["primary"]
        signature = frozen["arms_sha256"]
    result = assess(winner)
    print(block, winner, [(k, round(key(k), 6)) for k in methods], flush=True)
    result["primary"] = winner
    result["arms_sha256"] = signature
    if selection:
        result["sweep"] = grid_result
    save(OUT / (block + ".json"), result)


def value_count(valid, h):
    return int(valid[:, benchmark.LEADS.index(h)].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("block", choices=["selection", "confirmation"])
    parser.add_argument("workers", type=int)
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    replay(args.root, args.block, args.workers, args.retrained)
