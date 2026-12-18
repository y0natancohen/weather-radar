"""Replay the area and location experiment on Phase 63 radar archives."""

import argparse
import base64
import gzip
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import cv2
import evolution
import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "63-learned-radar"
REF = HERE.parent / "62-radar-tracking"
WORK = HERE.parents[1] / ".radar-week/66"
sys.path[:0] = [str(PREV), str(REF)]
import fields
import learned
import measure
import radar_inputs
import receipts
import replay
import tracker_benchmark as benchmark

from research.models import image_fields


def init(root):
    cv2.setNumThreads(1)
    radar_inputs.OUT = root


def load_ledger(path):
    raw = path.read_bytes()
    if (
        radar_inputs.digest(raw)
        != json.loads((PREV / "receipts.json").read_bytes())["ledger_sha256"]
    ):
        raise ValueError("Changed receipt ledger")
    ledger = json.loads(gzip.decompress(raw))
    return {int(t): v for t, v in ledger["radar"].items()}, ledger["images"]


def receipt_inputs(path):
    radar, images = load_ledger(path)

    @lru_cache(64)
    def read(t):
        sha = radar[t][0][1]
        value = base64.b64decode(images[sha], validate=True)
        if radar_inputs.digest(value) != sha:
            raise ValueError("Invalid tile")
        return image_fields(io.BytesIO(value))

    cv2.setNumThreads(1)
    for number, (t, past) in enumerate(receipts.available(radar)):
        if number % 100 == 0:
            print("Receipt inputs", number, flush=True)
        frames = [read(k) for k in past]
        x = learned.features(frames)
        stats = np.zeros((3, 3, fields.SIZE))
        y = np.full(x.shape[:-1], 255, np.uint8)
        for j, step in enumerate(learned.STEPS):
            if t + step * 300 in radar:
                y[j] = read(t + step * 300)[1][123:205, 123:205]
        for i, (p, r, _) in enumerate(
            replay.predict(frames, measure.CONTROLS, learned.STEPS)
        ):
            for j in np.flatnonzero(y[:, 0, 0] != 255):
                stats[i, j] = fields.score(p[j], r[j], y[j])
        yield t, x, y, stats


def cache_receipts(root):
    records = list(receipt_inputs(root / "recent.gz"))
    t, x, y, stats = zip(*records, strict=True)
    np.savez(WORK / "receipt.npz", t=t, x=x, y=y, stats=stats)
    print("Receipt origins", len(records), flush=True)


def training_samples(x, y, rng):
    i, j = np.indices(x.shape[:2])
    # Only centers with a complete 9x9 window may contribute to the target.
    idx = (i[..., None], j[..., None], *rng.integers(4, 78, size=(2, *x.shape[:2], 96)))
    valid = y[idx] != 255
    observed = (y > 0) & (y != 255)
    fractions = measure.sums(observed.reshape(-1, 82, 82)).reshape(y.shape) / 81
    return learned.design(x[idx], "dual")[valid], fractions[idx][valid]


def train(root):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn

    rng = np.random.default_rng(66)
    mx.random.seed(66)
    rows = []
    labels = []
    for _, x, y in radar_inputs.shards(root, "development"):
        design, fractions = training_samples(x, y, rng)
        rows.append(design)
        labels.append(fractions)
    features = np.concatenate(rows)
    target = np.concatenate(labels)
    print("Training centers", len(features), "mean fraction", target.mean(), flush=True)
    model = nn.Sequential(
        nn.Linear(18, 24), nn.ReLU(), nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1)
    )
    opt = optim.Adam(learning_rate=0.004)

    def loss(model, a, b):
        return nn.losses.binary_cross_entropy(
            model(a)[:, 0], b, with_logits=True, reduction="mean"
        )

    update = nn.value_and_grad(model, loss)
    a, b = mx.array(features), mx.array(target)
    for epoch in range(16):
        order = mx.array(rng.permutation(len(features)).astype(np.int32))
        for start in range(0, len(features), 8192):
            k = order[start : start + 8192]
            obj, grads = update(model, a[k], b[k])
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, obj)
        if epoch in (0, 7, 15):
            print(epoch, loss(model, a, b).item(), flush=True)
    config = {
        "method": "dual",
        "layers": [
            [l.weight.tolist(), l.bias.tolist()]
            for l in model.layers
            if isinstance(l, nn.Linear)
        ],
    }
    measure.save(WORK / "area.json", config)


def sweep(job, area):
    x, y = radar_inputs.load(job)
    variants = evolution.candidates(x, area)
    return np.stack([measure.sweep(variants[name], y) for name in evolution.METHODS])


def tune(root, archive, workers):
    groups, index = radar_inputs.schedule(root, "selection")
    jobs, valid = radar_inputs.jobs_for(list(groups), index, "selection")
    area = json.loads((WORK / "area.json").read_bytes())
    curve = np.zeros((len(evolution.METHODS), len(measure.CUTS), 3, 2, 2))
    with ProcessPoolExecutor(workers, initializer=init, initargs=(archive,)) as pool:
        for i, part in enumerate(pool.map(partial(sweep, area=area), jobs)):
            curve += part
            if i % 10 == 0:
                print("Selection", i + 1, len(jobs), flush=True)
    if (curve[..., 1] <= 0).any():
        raise ValueError("No observed echoes")
    scores = (curve[..., 0] / curve[..., 1]) @ np.array([0.6, 0.4])
    cuts = np.asarray(measure.CUTS)
    best = scores.max(axis=1)
    midx = best.argmax(axis=0)
    result = {
        "methods": [evolution.METHODS[i] for i in midx],
        "cuts": cuts[scores.argmax(axis=1)[midx, np.arange(3)]].tolist(),
        "area": area,
        "dual_sha256": evolution.DUAL_SHA256,
        "training_block": "development",
        "selection": {
            "origins": valid.sum(axis=0).tolist(),
            "scores": dict(zip(evolution.METHODS, best.tolist(), strict=True)),
            "cuts": dict(
                zip(
                    evolution.METHODS, cuts[scores.argmax(axis=1)].tolist(), strict=True
                )
            ),
            "selected": best.max(axis=0).tolist(),
        },
    }
    old = json.loads((PREV / "selection.json").read_text())
    np.testing.assert_allclose(
        scores[0, measure.CUTS.index(evolution.NETWORK["cut"])],
        [r["fss"] for r in old["scores"]["dual"]["leads"].values()],
        rtol=0,
        atol=1e-12,
    )
    measure.save(HERE / "fit.json", result)
    print(
        "Selected",
        result["methods"],
        result["cuts"],
        result["selection"]["selected"],
        flush=True,
    )


NAMES = ["selected", *measure.CONTROLS, "dual", *evolution.METHODS]


def batch(x, y, baseline, fit):
    predictions = evolution.candidates(x, fit["area"])
    ranks = x[..., 1].astype(np.float32) / 15
    valid = y[:, :, 0, 0] != 255
    if (y[valid] > 16).any() or (y[~valid] != 255).any():
        raise ValueError("Invalid target ranks or partial target masks")
    result = np.zeros((len(x), len(NAMES), 3, fields.SIZE))
    result[:, 1:4] = baseline
    choices = fit["selection"]["cuts"]
    for idx, name in enumerate(NAMES[4:], 4):
        if name == "dual":
            p = predictions["retuned"]
            thresholds = evolution.NETWORK["cut"]
        else:
            p = predictions[name]
            thresholds = choices[name]
        binary = (
            p >= np.asarray(thresholds, dtype=np.float32).reshape(-1, 1, 1)
        ).astype(np.float32)
        for i, j in zip(*np.where(valid)):
            result[i, idx, j] = fields.score(binary[i, j], ranks[i, j], y[i, j])
    for j, name in enumerate(fit["methods"]):
        result[:, 0, j] = result[:, NAMES.index(name), j]
    if not np.isfinite(result).all() or result.transpose(0, 2, 1, 3)[~valid].any():
        raise ValueError("Unpaired target masks")
    return result


def evaluate(job, root, signature, fit):
    x, y = radar_inputs.load(job)
    baseline = measure.official(job, root, {}, signature)
    return batch(x, y, baseline, fit)


def historical(root, archive, block, workers, fit):
    groups, index = radar_inputs.schedule(root, block)
    jobs, valid = radar_inputs.jobs_for(list(groups), index, block)
    signature = json.loads((REF / (block + ".json")).read_bytes())["signature"]
    totals = {}
    with ProcessPoolExecutor(workers, initializer=init, initargs=(archive,)) as pool:
        calc = partial(evaluate, root=root, signature=signature, fit=fit)
        for i, ((_, keys, _), rows) in enumerate(
            zip(jobs, pool.map(calc, jobs), strict=True)
        ):
            for key, row in zip(keys, rows, strict=True):
                group = groups[key]
                if group not in totals:
                    totals[group] = np.zeros_like(row)
                totals[group] += row
            if i % 10 == 0:
                print(block, i + 1, len(jobs), flush=True)
    report = benchmark.assess(NAMES, totals, valid.sum(axis=0))
    # Other challenger variants are diagnostics, not promotion controls.
    report["reference_failures"] = benchmark.assess(
        NAMES[:4], {k: v[:4] for k, v in totals.items()}, valid.sum(axis=0)
    )["failures"]
    del report["failures"]
    verify(report, block)
    report["central"] = central(sum(totals.values()))
    return report


def central(totals):
    hits, false, misses = (
        totals[..., fields.OVERLAP]
        .reshape(len(NAMES), 3, 3, 2, 9)[:, :, 0, 0, :3]
        .transpose(2, 0, 1)
    )
    return {
        name: {
            "hits": hits[i].astype(int).tolist(),
            "false": false[i].astype(int).tolist(),
            "misses": misses[i].astype(int).tolist(),
            "area_ratio": ((hits[i] + false[i]) / (hits[i] + misses[i])).tolist(),
        }
        for i, name in enumerate(NAMES)
    }


def verify(report, block):
    old = json.loads((PREV / (block + ".json")).read_bytes())
    if report["origins"] != old["origins"]:
        raise ValueError("Verification counts differ from Phase 63")
    for name in NAMES[1:5]:
        for h, score in report["scores"][name]["leads"].items():
            for metric in benchmark.METRICS:
                np.testing.assert_allclose(
                    score[metric],
                    old["scores"][name]["leads"][h][metric],
                    rtol=0,
                    atol=1e-12,
                )
    print(
        block,
        {k: round(v["mean_fss"], 6) for k, v in report["scores"].items()},
        flush=True,
    )


def recent(root, fit):
    expected = list(receipts.available(load_ledger(root / "recent.gz")[0]))
    with np.load(WORK / "receipt.npz") as f:
        x, y, stats = f["x"], f["y"], f["stats"]
        np.testing.assert_array_equal(f["t"], [t for t, _ in expected])
    totals = np.zeros((len(NAMES), 3, fields.SIZE))
    for i in range(0, len(x), 32):
        k = slice(i, i + 32)
        totals += batch(x[k], y[k], stats[k], fit).sum(axis=0)
    counts = (y[:, :, 0, 0] != 255).sum(axis=0)
    report = {"origins": counts.tolist(), "scores": {}, "central": central(totals)}
    for name, values in zip(NAMES, totals, strict=True):
        leads = {}
        for h, row, n in zip(benchmark.LEADS, values, counts, strict=True):
            metrics = benchmark.summarize_totals(row, n)
            leads[h] = {k: metrics[k] for k in benchmark.METRICS}
        report["scores"][name] = {"mean_fss": benchmark.mean_fss(leads), "leads": leads}
    verify(report, "receipts")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "action",
        choices=[
            "train",
            "cache",
            "select",
            "selection",
            "confirmation",
            "receipts",
            "report",
        ],
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    init(args.archive)
    if args.action == "train":
        return train(args.root)
    if args.action == "cache":
        return cache_receipts(args.root)
    if args.action == "select":
        return tune(args.root, args.archive, args.workers)
    raw = (HERE / "fit.json").read_bytes()
    fit = json.loads(raw)
    sha = radar_inputs.digest(raw)
    if fit["dual_sha256"] != evolution.DUAL_SHA256:
        raise ValueError("Parent network changed")
    for j, name in enumerate(fit["methods"]):
        if fit["selection"]["cuts"][name][j] != fit["cuts"][j]:
            raise ValueError("Selected cutoff differs from scoring cutoff")
    if args.action == "report":
        result = {
            "fit_sha256": sha,
            "index_sha256": radar_inputs.digest(
                (args.root / "index.json").read_bytes()
            ),
            "ledger_sha256": radar_inputs.digest(
                (args.root / "recent.gz").read_bytes()
            ),
        }
        if (
            result["index_sha256"]
            != json.loads((REF / "inventory.json").read_bytes())["source"]["index"]
            or result["ledger_sha256"]
            != json.loads((PREV / "receipts.json").read_bytes())["ledger_sha256"]
        ):
            raise ValueError("Input archive changed")
        for block in ("selection", "confirmation", "receipts"):
            part = json.loads((WORK / (block + ".json")).read_bytes())
            if part.pop("fit_sha256") != sha:
                raise ValueError("Mixed model reports")
            verify(part, block)
            result[block] = part
        measure.save(HERE / "results.json", result)
        return
    if args.action == "receipts":
        result = recent(args.root, fit)
    else:
        result = historical(args.root, args.archive, args.action, args.workers, fit)
    result["fit_sha256"] = sha
    measure.save(WORK / (args.action + ".json"), result)


if __name__ == "__main__":
    main()
