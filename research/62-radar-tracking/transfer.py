"""Offline paired rain replay. The extraction command never consults rain outcomes."""

import argparse
import base64
import csv
import gzip
import hashlib
import io
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
R = HERE.parent
ROOT = R.parent
sys.path[:0] = [
    str(R / name) for name in ("coast-benchmark", "coast-transfer", "58-future")
]
import coast_spatial
from decisions import best_threshold, counts
from rain_target import labels, require_target
from score import (
    CONTENT_SHA256,
    LEADS,
    TARGET,
    Benchmark,
    Scorer,
    checksum,
    read_values,
)

# This directory has a different replay.py with its own command-line entry point.
spec = spec_from_file_location("regional_replay", R / "58-future/replay.py")
replay = module_from_spec(spec)
spec.loader.exec_module(replay)
import extra_reference as live

sys.path.insert(0, str(ROOT))
from research.unified import experiment

# One common neighborhood operator keeps the comparison independent of the
# velocity under test. Widths follow the existing location-error kernel.
AXIS = np.arange(-12, 13)
SIGMA = (np.asarray(LEADS) + 10) / 10
WEIGHTS = np.exp(-0.5 * (AXIS[:, None] ** 2 + AXIS**2) / SIGMA[:, None, None] ** 2)
WEIGHTS /= WEIGHTS.sum(axis=(1, 2), keepdims=True)


def schedule(data, evidence, inputs):
    with np.load(evidence / "panel.npz") as file:
        past, recent = file["past"][:, 0].astype(int), file["recent"][:, 0].astype(int)
    source = json.loads((inputs / "manifest.json").read_bytes())
    for t in past:
        yield int(t), [source[live.scan_stamp(t - lag)] for lag in live.OFFSETS]
    with gzip.open(inputs / "recent.gz") as f:
        ledger = json.load(f)
    for t in recent:
        paths = []
        for age in live.OFFSETS:
            revisions = ledger["radar"][str((t - age) * 60)]
            digest = [d for receipt, d in revisions if receipt <= 60 * t][-1]
            raw = base64.b64decode(ledger["images"][digest], validate=True)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Corrupt receipt archive")
            paths.append(raw)
        yield int(t), paths
    bench = Benchmark(data / "v2-centered")
    for name in sorted(
        k for k in bench.manifest["sha256"] if k.startswith("snapshots/")
    ):
        with gzip.open(bench.verified(name)) as f:
            record = json.load(f)
        t = int(datetime.fromisoformat(record["issue_utc"]).timestamp())
        if name != f"snapshots/{t}.json.gz" or t % 300:
            raise ValueError("Snapshot issue mismatch")
        yield t // 60, [str(bench.verified(k)) for k in record["radar"]]


def decode(path):
    return live.image_fields(io.BytesIO(path) if isinstance(path, bytes) else path)


frame = lru_cache(maxsize=32)(decode)


def extract(job):
    import transport

    paths, name, variant = job
    live.cv2.setNumThreads(1)
    frames = [frame(path) for path in paths]
    if len(frames) != 4:
        raise ValueError("Expected four scans")
    flow = transport.flows(frames, [name])[name]
    return [
        summaries(transport.forecast(frames, flow, (5, 8, 14), v))
        for v in variant.split(",")
    ]


def summaries(pair):
    fields = np.stack(pair, axis=-1)
    if fields.shape != (3, 82, 82, 2) or not np.isfinite(fields).all():
        raise ValueError("Invalid transfer projection")
    x, y = np.asarray(live.pixel(*live.COAST)) - live.CENTER + 41
    patch = fields[:, y - 12 : y + 13, x - 12 : x + 13]
    local = np.einsum("hyx,hyxf->hf", WEIGHTS, patch)
    return np.column_stack([fields[:, y, x], local])


def fingerprint(jobs):
    h = hashlib.sha256()
    for t, paths in jobs:
        h.update(str(t).encode())
        for path in paths:
            h.update(
                hashlib.sha256(
                    path if isinstance(path, bytes) else Path(path).read_bytes()
                ).digest()
            )
    return h.hexdigest()


def cache(args):
    jobs = list(schedule(args.data, args.evidence, args.input))
    key = fingerprint(jobs)
    with ProcessPoolExecutor(max_workers=2) as pool:
        batch = ((paths, args.flow, args.variant) for _, paths in jobs)
        rows = []
        for i, row in enumerate(pool.map(extract, batch, chunksize=32)):
            rows.append(row)
            if i % 512 == 0:
                print(i, len(jobs), flush=True)
    for i, variant in enumerate(args.variant.split(",")):
        save_projection(
            args.output,
            f"{args.flow}_{variant}",
            [t for t, _ in jobs],
            np.stack(rows)[:, i],
            key,
        )


def save_projection(output, name, stamps, projected, inputs):
    path = output / f"{name}.npz"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            issue=np.asarray(stamps),
            projected=projected,
            inputs=inputs,
            source=checksum(HERE / "transport.py"),
        )
    tmp.replace(path)


def inputs(args):
    data = args.data / "v2-centered"
    scorer = Scorer(data)
    bench = scorer.benchmark
    rows, _ = experiment.benchmark_rows(data)
    with np.load(args.panel) as p:
        times, split = p["issue"], p["split"]
        patch = p["patches"]
        velocity = p["velocity"][:, 1:]
        local = p["local"][:, :, 12, 12]
    train, test = split == "train", split == "eval"
    if (
        times.shape != split.shape
        or not (train | test).all()
        or (train.sum(), test.sum()) != (1333, 561)
        or not np.all(np.diff(times) > 0)
        or times[train].max() + 62 + 360 >= times[test].min() - 25
    ):
        raise ValueError("Unexpected v2 schedule")
    kernel = coast_spatial.motion_kernel(velocity)
    area = np.einsum("nhyx,nhfyx->nhf", kernel, patch[:, 1:])
    coast = np.column_stack(
        [patch[:, :, :, 12, 12].reshape(-1, 12), local, area.reshape(-1, 9)]
    )
    with np.load(args.evidence / "panel.npz") as f:
        past, recent, minutes = f["past"], f["recent"], f["minutes"]
    with np.load(args.evidence / "tracks.npz") as f:
        prior_tracks = f["tracks"]
        np.testing.assert_array_equal(f["issues"], np.r_[past[:, 0], recent[:, 0]])
    issue, fields, weights, mm, start = replay.data()
    np.testing.assert_array_equal(past[:, 0], issue)
    np.testing.assert_allclose(past[:, 1:13], fields.reshape(len(past), -1), atol=1e-6)
    refs = replay.reference_inputs(issue, fields, mm, start)
    # The first Coast training dates precede the regional training archive.
    begin = min(times[0] - 1440, start)
    prefix = np.full(start - begin, np.nan)
    with gzip.open(R / "32-maximum/gauge.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            minute = live.epoch_minute(datetime.fromisoformat(row["target"]))
            if begin <= minute < start:
                prefix[minute - begin] = float(row["mm"])
    mm = np.r_[prefix, mm, np.full(int(recent[-1, 0]) + 63 - start - len(mm), np.nan)]
    start = begin
    if (
        not np.all(np.isfinite(minutes))
        or (minutes[:, 0] % 1 != 0).any()
        or (minutes[:, 0] < start).any()
        or (minutes[:, 0] >= start + len(mm)).any()
        or (np.diff(minutes[:, 0]) <= 0).any()
        or (minutes[:, 1] < 0).any()
    ):
        raise ValueError("Invalid receipt gauge series")
    mm[minutes[:, 0].astype(int) - start] = minutes[:, 1]
    regional = np.vstack([past, recent])
    stamps = regional[:, 0].astype(int)
    stamps_all = np.r_[stamps, times]
    if (weights != weights.astype(int)).any() or (weights <= 0).any():
        raise ValueError("Invalid historical sampling weights")
    if not np.all(np.diff(stamps) > 0):
        raise ValueError("Unexpected regional schedule")
    for mask, truth in [
        (train, read_values(bench.verified("train.csv.gz"), "rain")),
        (test, scorer.truth),
    ]:
        targets = times[mask, None] - start + LEADS
        values = labels(mm, targets.ravel()).reshape(targets.shape)
        keys = [utc(t) for t in times[mask]]
        if len(truth) != values.size or (values < 0).any():
            raise ValueError("Incomplete centered labels")
        np.testing.assert_array_equal(
            values > 0, [[truth[t, h] for h in LEADS] for t in keys]
        )
    archive = experiment.archive(experiment.COAST, "coast", LEADS)
    motion = {t // 60: p for t, p in archive["issues"]}
    return {
        "regional": regional[:, 1:],
        "coast": coast,
        "n": len(past),
        "mm": mm,
        "start": start,
        "stamps": stamps_all,
        "weights": np.r_[weights, np.ones(len(recent))].astype(int),
        "prior_tracks": prior_tracks,
        "refs": refs,
        "rows": rows,
        "train": train,
        "test": test,
        "scorer": scorer,
        "motion": motion,
        "archive": archive,
    }


def utc(t):
    return datetime.fromtimestamp(int(t) * 60, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def projected(args, choice, stamps):
    versions = {
        "pure": "lk_pure",
        "combined": "lk_combined",
        "rank": "rank_pure",
        "spread": "lk_spread",
        "adaptive": "lk_adaptive",
        "tracker": f"{choice['flow']}_{choice['variant']}",
    }
    if args.consensus:
        versions["consensus"] = "consensus_pure"
    arrays = {}
    digests = set()
    for name, key in versions.items():
        with np.load(args.output / (key + ".npz")) as data:
            np.testing.assert_array_equal(data["issue"], stamps)
            digests.add(str(data["inputs"]))
            if str(data["source"]) != checksum(HERE / "transport.py"):
                raise ValueError("Tracker changed since extraction")
            x = data["projected"]
            if (
                x.shape != (len(stamps), 3, 4)
                or not np.isfinite(x).all()
                or (x < 0).any()
            ):
                raise ValueError("Invalid tracker features")
            arrays[name] = np.sqrt(x)
    if len(digests) != 1:
        raise ValueError("Unpaired tracker inputs")
    return arrays, digests.pop()


def design(x, j):
    def echo(i):
        return replay.features(*x[:, 3 * i : 3 * (i + 1)].T)

    target = echo(j + 1)
    base = np.column_stack([target, echo(0)[:, 1:]])
    if j > 0:
        base = np.column_stack([base, np.sqrt(x[:, 12:14])])
    if j == 2:
        area = replay.features(*x[:, 20:23].T)
        base = np.column_stack([base, area[:, 1:]])
    return target[:, :2], base


def models(x, tracks, j, y, w, fit):
    if (y[fit] < 0).any() or not fit.any():
        raise ValueError("Expected complete training targets")
    coverage, base = design(x, j)
    matrices = {"coverage": coverage, "refit": base}
    matrices.update({k: np.column_stack([base, v[:, j]]) for k, v in tracks.items()})
    output, coefficients = {}, {}
    for key, matrix in matrices.items():
        beta = replay.fit(matrix[fit], np.eye(5)[y[fit]], w[fit])
        output[key] = softmax(matrix @ beta, axis=1)
        coefficients[key] = beta.tolist()
    return output, coefficients


def wet_distribution(p, lead):
    shares = replay.horizon_models()[lead][1]
    return np.column_stack([1 - p, p[:, None] * shares])


def alerts(y, w, p):
    return list(
        zip(np.repeat(p, w).tolist(), np.repeat(y > 0, w).tolist(), strict=True)
    )


def thresholds(forecasts, y, w, mask):
    if (y[mask] < 0).any():
        raise ValueError("Cannot fit cutoffs on incomplete outcomes")
    return {
        k: best_threshold(alerts(y[mask], w[mask], 1 - q[mask, 0]))
        for k, q in forecasts.items()
    }


def clusters(mm, index, start):
    tips = np.flatnonzero(mm > 0)
    dates = (index + start) // 1440
    if not len(tips):
        return -dates, dates
    gaps = np.cumsum(~np.isfinite(mm))
    storm = np.cumsum(np.r_[True, (np.diff(tips) > 360) | (np.diff(gaps[tips]) > 0)])
    right = np.searchsorted(tips, index)
    prev = np.maximum(0, right - 1)
    after = np.minimum(len(tips) - 1, right)
    near = np.where(abs(tips[prev] - index) <= abs(tips[after] - index), prev, after)
    close = (abs(tips[near] - index) <= 360) & (gaps[tips[near]] == gaps[index])
    return np.where(close, storm[near], -dates), dates


def interval(groups, w, delta):
    unique, keys = np.unique(groups, return_inverse=True)
    sums = np.bincount(keys, weights=w * delta)
    mass = np.bincount(keys, weights=w)
    draws = np.random.default_rng(62).integers(len(unique), size=(5000, len(unique)))
    values = sums[draws].sum(axis=1) / mass[draws].sum(axis=1)
    return np.quantile(values, [0.025, 0.975]).tolist()


def precision_recall(p, wet, weights):
    order = np.argsort(-p)
    keep = np.r_[np.diff(p[order]) != 0, True]
    tp = np.cumsum((weights * wet)[order])[keep]
    size = np.cumsum(weights[order])[keep]
    recall = (tp / tp[-1]).tolist() if tp[-1] else [None] * len(tp)
    return [p[order][keep].tolist(), (tp / size).tolist(), recall]


def summarize(t, x, mm, start, h, forecasts, weights, locked, product):
    index = t + h - start
    y, now = labels(mm, index), labels(mm, t - start)
    if (y < 0).any() or not len(y) or np.any(weights < 1):
        raise ValueError("Ineligible rows in paired evaluation")
    wet = y > 0
    groups, dates = clusters(mm, index, start)
    dry_days = []
    for day in np.unique(dates):
        i = day * 1440 - start
        if 0 <= i <= len(mm) - 1440 and np.all(mm[i : i + 1440] == 0):
            dry_days.append(day)
    quiet = np.isin(dates, dry_days)
    active = np.any(x[:, :14] > 0, axis=1)
    masks = {
        "wet": wet,
        "dry": ~wet,
        "onset": (now == 0) & wet,
        "continuing": (now > 0) & wet,
        "cessation": (now > 0) & ~wet,
        "dry_break": (now == 0) & ~wet & active,
        "dry_days": quiet,
    }
    served = json.loads((ROOT / "serving/thresholds.json").read_bytes())[product][
        "thresholds"
    ][str(h)]
    scores, losses = {}, {}
    for name, q in forecasts.items():
        if q.shape != (len(t), 5) or not np.all((0 <= q) & (q <= 1)):
            raise ValueError("Invalid distributions")
        np.testing.assert_allclose(q.sum(axis=1), 1, atol=1e-7)
        err = q - np.eye(5)[y]
        cumulative = np.cumsum(err, axis=1)[:, :4] ** 2
        losses[name] = cumulative[:, 0]
        p = 1 - q[:, 0]
        pairs = alerts(y, weights, p)
        decisions = {}
        cuts = {"half": 0.5, "served": served}
        if name in locked:
            cuts["earlier"] = locked[name]
        for rule, cutoff in cuts.items():
            fp = int(np.sum(quiet & ~wet & (p >= cutoff)))
            decisions[rule] = dict(
                threshold=cutoff,
                **counts(pairs, cutoff),
                false_per_dry_day=fp / len(dry_days) if dry_days else None,
            )

        def stats(mask, p=p, loss=losses[name]):
            if not mask.any():
                return None
            means = np.average(
                np.column_stack([p, wet, loss])[mask], weights=weights[mask], axis=0
            )
            return [int(mask.sum()), int(wet[mask].sum()), *means.tolist()]

        edges = [0, 0.01, 0.1, 0.25, 0.5, 0.75, 1.01]
        scores[name] = {
            "brier": np.average(losses[name], weights=weights),
            "rps": np.average(cumulative.mean(axis=1), weights=weights),
            "by_class": np.average(err**2, axis=0, weights=weights).tolist(),
            "cumulative": np.average(cumulative, axis=0, weights=weights).tolist(),
            "alerts": decisions,
            "groups": {k: stats(m) for k, m in masks.items()},
            "calibration": [
                stats((p >= a) & (p < b)) for a, b in itertools.pairwise(edges)
            ],
            "low_during_rain": stats((p < 0.01) & (now > 0)),
            "curve": precision_recall(p, wet, weights),
            "precision_recall": [
                [cut, c["precision"], c["recall"]]
                for cut in [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
                for c in [counts(pairs, cut)]
            ],
        }

    def difference(delta):
        storms = [wet & (groups == g) for g in np.unique(groups[wet])]
        return {
            "mean": np.average(delta, weights=weights),
            "interval": interval(groups, weights, delta),
            "wet_storm": [
                [int(m.sum()), np.average(delta[m], weights=weights[m])] for m in storms
            ],
        }

    deltas = {k: difference(losses["tracker"] - base) for k, base in losses.items()}
    comparisons = [
        ("rank", "pure"),
        ("combined", "pure"),
        ("consensus", "combined"),
        ("adaptive", "combined"),
        ("spread", "combined"),
        ("refit", "grid" if product == "grid" else "motion"),
    ]
    contrasts = {
        f"{a}_minus_{b}": difference(losses[a] - losses[b])
        for a, b in comparisons
        if a in losses and b in losses
    }
    return {
        "contrasts": contrasts,
        "classes": np.bincount(y, minlength=5).tolist(),
        "dates": len(np.unique(dates)),
        "dry_dates": len(dry_days),
        "storms": len(np.unique(groups[wet])),
        "clusters": len(np.unique(groups)),
        "n": len(y),
        "weighted": int(weights.sum()),
        "scores": scores,
        "tracker_minus": deltas,
    }


def subset(q, sel):
    if len({len(v) for v in q.values()}) != 1:
        raise ValueError("Expected aligned forecast rows")
    return {k: v[sel] for k, v in q.items()}


def regional_report(data, tracks, args, j):
    h = LEADS[j]
    x, n, w = data["regional"], data["n"], data["weights"]
    mm, start = data["mm"], data["start"]
    t = data["stamps"][: len(x)]
    y = labels(mm, t + h - start)
    train, validation, test = [m & (y >= 0) for m in replay.splits(t, h)]
    forecasts, fit = models(x, subset(tracks, slice(len(t))), j, y, w, train)
    grid = replay.horizon_models()[h]
    forecasts["grid"] = np.array(
        [replay.predict(grid, float(g))["probabilities"] for g in x[:, (j + 1) * 3]]
    )
    prior = json.loads((args.evidence / "tracking.json").read_bytes())
    require_target(prior)
    prior = prior["leads"][str(h)]
    _, baseline = design(x, j)
    if prior["choice"] == "nearby":
        baseline = np.column_stack([baseline, np.sqrt(data["prior_tracks"][:, j, 2:])])
    elif prior["choice"] != "phase61":
        raise ValueError("Unexpected Phase 61 fit")
    forecasts["proposal"] = softmax(baseline @ prior["coefficients"], axis=1)
    locked = thresholds(forecasts, y, w, validation)
    historic = np.arange(len(x)) < n
    results = {}
    for name, use in [
        ("historical", test & historic),
        ("receipt", test & ~historic),
        ("pooled", test),
    ]:
        q = subset(forecasts, use)
        if name == "historical":
            q["phase43"] = replay.base_probs(data["refs"][h][use[:n]], h)
        results[name] = summarize(
            t[use], x[use], mm, start, h, q, w[use], locked, "grid"
        )
    for name, prior_name in [
        ("grid", "served"),
        ("proposal", prior["choice"]),
        ("refit", "phase61"),
    ]:
        score = results["pooled"]["scores"][name]["brier"]
        np.testing.assert_allclose(
            score, prior["pooled"][prior_name]["brier"], atol=1e-7
        )
    refit = thresholds(forecasts, y, w, validation | test)
    for name, threshold in refit.items():
        mask = validation | test
        pairs = alerts(y[mask], w[mask], 1 - forecasts[name][mask, 0])
        results["pooled"]["scores"][name]["in_sample_cutoff"] = dict(
            threshold=threshold, **counts(pairs, threshold)
        )
    return results, fit


def receipt(data, h, radar, locked):
    t = np.array(sorted(data["motion"]))
    age = dict(json.loads((experiment.COAST / "availability.json").read_bytes()))
    fresh = np.array([age[int(k) * 60] == 10 for k in t])
    available = data["stamps"][data["n"] : len(data["regional"])]
    idx = np.searchsorted(available, t[fresh])
    np.testing.assert_array_equal(t[fresh], available[idx])
    j = LEADS.index(h)
    motion = np.array([data["motion"][k][j] for k in t])
    p = {"motion": motion}
    for key, dist in radar.items():
        q = motion.copy()
        q[fresh] = 0.75 * motion[fresh] + 0.25 * (1 - dist[idx, 0])
        p[key] = q
    x = np.full((len(t), 23), np.nan)
    x[fresh] = data["regional"][idx + data["n"]]
    start = t[0] - 1440
    mm = np.full(t[-1] - start + 1504, np.nan)
    for stamp, value in data["archive"]["minutes"]:
        i = stamp // 60 - start
        if 0 <= i < len(mm):
            mm[i] = value
    eligible = labels(mm, t + h - start) >= 0
    results = {}
    for name, mask in [("receipt", eligible), ("strict", eligible & fresh)]:
        scores = {k: wet_distribution(v[mask], h) for k, v in p.items()}
        results[name] = summarize(
            t[mask],
            x[mask],
            mm,
            start,
            h,
            scores,
            np.ones(mask.sum(), dtype=int),
            locked,
            "coast",
        )
    return results, p


def coast_report(data, tracks, j):
    h, n = LEADS[j], len(data["regional"])
    train, test = data["train"], data["test"]
    mm, start = data["mm"], data["start"]
    x = np.vstack([data["coast"], data["regional"][data["n"] :]])
    recent = np.arange(data["n"], n)
    rows = np.r_[np.arange(n, len(data["stamps"])), recent]
    t = data["stamps"][rows]
    y, w = labels(mm, t + h - start), np.ones(len(t), dtype=int)
    q, fit = models(
        x, subset(tracks, rows), j, y, w, np.r_[train, np.zeros(len(recent), bool)]
    )
    use = np.r_[test, np.zeros(len(recent), bool)]
    reference = sorted([r for r in data["rows"] if r.lead == h], key=lambda r: r.issue)
    np.testing.assert_array_equal(t[use] * 60, [r.issue for r in reference])
    np.testing.assert_array_equal(y[use], [r.label for r in reference])
    motion = np.array([r.probabilities["coast"] for r in reference])
    p = {k: 0.75 * motion + 0.25 * (1 - v[use, 0]) for k, v in q.items()}
    p["motion"] = motion
    path = data["scorer"].benchmark.verified("incumbent.csv.gz")
    baseline = read_values(path, "p_rain")
    p["phase51"] = np.array([baseline[utc(k), h] for k in t[use]])
    p["grid"] = np.array([r.probabilities["grid"] for r in reference])
    scores = {k: wet_distribution(v, h) for k, v in p.items()}
    scores["phase43"] = np.array([r.phase43 for r in reference])
    test_y, test_t, test_w = y[use], t[use], w[use]
    report = {
        "benchmark": summarize(test_t, x[use], mm, start, h, scores, test_w, {}, "coast")
    }
    locked = {k: best_threshold(alerts(test_y, test_w, v)) for k, v in p.items()}
    receipt_scores, predicted = receipt(data, h, subset(q, slice(-len(recent), None)), locked)
    report.update(receipt_scores)
    return report, fit, (test_t, p["tracker"]), predicted


def paired_keys(rows):
    if (
        len(rows) != len(LEADS)
        or not rows[0]
        or any(row.keys() != rows[0].keys() for row in rows)
    ):
        raise ValueError("Unpaired forecast methods")
    return rows[0].keys()


def decisions_report(data, submissions, receipt_forecasts, output):
    from decisions import evaluate as evaluate_archive
    from binary_replay import prepare

    path = output / "coast.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["issue_utc", "lead_min", "p_rain"])
        for h, (times, values) in zip(LEADS, submissions, strict=True):
            writer.writerows((utc(t), h, p) for t, p in zip(times, values, strict=True))
    score, verdict = data["scorer"].result(path)
    archive_path = output / "coast.json.gz"
    reports = {}
    for name in paired_keys(receipt_forecasts):
        matrix = np.column_stack([p[name] for p in receipt_forecasts])
        archive = {
            **data["archive"],
            "issues": [
                [t * 60, values]
                for t, values in zip(
                    sorted(data["motion"]), matrix.tolist(), strict=True
                )
            ],
        }
        if name != "motion":
            archive["model"] = "offline_62_" + name
            archive.pop("benchmark_sha256")
        reports[name] = evaluate_archive(archive, LEADS, 0)
        if name == "tracker":
            archive["benchmark_sha256"] = checksum(path)
            archive_path.write_bytes(
                gzip.compress(json.dumps(archive, allow_nan=False).encode(), mtime=0)
            )
    if "tracker" not in reports:
        raise ValueError("Missing tracker forecast")
    decision = prepare(data["scorer"].benchmark.directory, archive_path, path)
    return {
        "brier": score,
        "verdict_against_phase51": verdict,
        "diagnostic_pipeline": decision["status"],
        "decisions": reports,
    }


def evaluate(args):
    freeze = HERE / "freeze.json"
    choices = json.loads(freeze.read_bytes())["leads"]
    digest_now = fingerprint(schedule(args.data, args.evidence, args.input))
    data = inputs(args)
    out = {
        "target_id": TARGET,
        "benchmark": CONTENT_SHA256,
        "selection": checksum(freeze),
        "code": checksum(Path(__file__)),
        "transport": checksum(HERE / "transport.py"),
        "panel": checksum(args.panel),
        "phase61": {
            k: checksum(args.evidence / k)
            for k in ("panel.npz", "tracks.npz", "tracking.json")
        },
        "regional": {},
        "coast": {},
    }
    variants = {"lk_pure", "rank_pure", "lk_combined", "lk_spread", "lk_adaptive"} | {
        f"{v['flow']}_{v['variant']}" for v in choices.values()
    }
    if args.consensus:
        variants.add("consensus_pure")
    out["features"] = {v: checksum(args.output / f"{v}.npz") for v in sorted(variants)}
    submissions, receipt_predictions, coefficients = [], [], {}
    for j, h in enumerate(LEADS):
        key = str(h)
        arrays, digest = projected(args, choices[key], data["stamps"])
        if digest != digest_now:
            raise ValueError("Source images changed since extraction")
        out["images"] = digest
        regional, rfit = regional_report(data, arrays, args, j)
        coast, cfit, submission, post = coast_report(data, arrays, j)
        out["regional"][key] = regional
        out["coast"][key] = coast
        coefficients[key] = {"regional": rfit, "coast": cfit}
        submissions.append(submission)
        receipt_predictions.append(post)
    curves = {}
    out["means"] = {}
    for product in ("regional", "coast"):
        horizons = [out[product][str(h)] for h in LEADS]
        for panel in paired_keys(horizons):
            scores = [row[panel]["scores"] for row in horizons]
            methods = paired_keys(scores)
            for h, score in zip(LEADS, scores, strict=True):
                curves[f"{product}_{panel}_{h}"] = {
                    name: values.pop("curve") for name, values in score.items()
                }
            out["means"][f"{product}_{panel}"] = {
                name: {
                    metric: np.mean([s[name][metric] for s in scores])
                    for metric in ("brier", "rps")
                }
                for name in methods
            }
    out["benchmark_review"] = decisions_report(data, submissions, receipt_predictions, args.output)
    for model, value in [
        ("phase51", data["scorer"].incumbent),
        ("tracker", out["benchmark_review"]["brier"]),
    ]:
        np.testing.assert_allclose(
            out["means"]["coast_benchmark"][model]["brier"], value, atol=1e-12
        )
    curves_path = args.output / "curves.json.gz"
    curves_path.write_bytes(
        gzip.compress(json.dumps(curves, allow_nan=False).encode(), mtime=0)
    )
    out["curves"] = checksum(curves_path)
    path = args.output / "coefficients.json"
    path.write_text(json.dumps(coefficients, allow_nan=False))
    out["fits"] = checksum(path)
    (args.output / "transfer.json").write_text(json.dumps(out, allow_nan=False) + "\n")
    print(json.dumps(out["means"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "evidence", "panel", "input", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--flow")
    parser.add_argument("--consensus", action="store_true")
    parser.add_argument("--variant", default="pure")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.flow:
        cache(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
