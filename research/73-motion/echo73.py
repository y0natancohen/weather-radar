"""Verify motion fields against matched radar scans on the Phase 63 receipt ledger."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

# Previous experiments mutate the module search path. Spawn workers on a clean path.
SEARCH = sys.path.copy()
import fields73 as motion
import receipts
from inventory import TZ
from splits import events

sys.path[:] = SEARCH
HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / ".radar-week/73"
REFERENCE = json.loads((receipts.HERE / "receipts.json").read_bytes())
NAMES = ("combined", "rank", "mask", "still", "stationary", "warped", "rank_warped")
LEADS = np.arange(0, 61, 5)
NEW = np.flatnonzero(~np.isin(LEADS, (0, 15, 30, 60)))
SIZE = receipts.fields.SIZE
# Phase 72 regional panel receipt issues encoded as little-endian UTC seconds.
ISSUES = "1831126600f5b1e82b7ca3757e02690ef8f25ca59ae5529effdcf6bed07d7aa8"


def ledger(path):
    data = path.read_bytes()
    if receipts.digest(data) != REFERENCE["ledger_sha256"]:
        raise ValueError("Expected Phase 63 radar receipts")
    archive = json.loads(gzip.decompress(data))
    return {int(t): v for t, v in archive["radar"].items()}, archive["images"]


def setup(path):
    global radar, images
    cv2.setNumThreads(1)
    radar, images = ledger(path)


@lru_cache(maxsize=40)
def read(t):
    sha = radar[t][0][1]
    raw = base64.b64decode(images[sha], validate=True)
    if receipts.digest(raw) != sha:
        raise ValueError("Corrupt radar scan")
    return receipts.image_fields(io.BytesIO(raw))


def active(t):
    inner = read(t)[0][99:229, 99:229]
    return bool(
        inner.sum() >= 9
        and np.any(cv2.connectedComponentsWithStats(inner)[2][1:, 4] >= 9)
    )


def classify(index, times):
    ranges = events(index)
    members = {}
    for start, end in ranges.items():
        for minute in range(start - 70, end + 20, 5):
            members[minute] = start
    return np.array(
        [
            members.get(
                t // 60, -int(datetime.fromtimestamp(int(t), TZ).strftime("%Y%m%d"))
            )
            for t in times
        ]
    )


def fields(frames):
    v = motion.tr.flows(frames, ["rank", "lk", "still"])
    combined = motion.tr.forecast(frames, v["lk"], motion.STEPS, "combined")
    result = [combined]
    for name in ("rank", "lk", "still"):
        result.append(motion.tr.forecast(frames, v[name], motion.STEPS))
    clip = []
    for flow in (None, v["lk"], v["rank"]):
        blend, clipped = motion.interpolate(combined, flow)
        result.append(blend)
        clip.append(clipped[:, *receipts.fields.DOMAIN].mean(axis=(1, 2)))
    return result, motion.features(frames, v), np.array(clip)


def score(p, rank, truth):
    stats = np.full((len(LEADS), SIZE), np.nan)
    for j in np.flatnonzero(truth[:, 0, 0] != 255):
        stats[j] = receipts.fields.score(p[j], rank[j], truth[j])
    return stats


def project(job):
    origin, past = job
    bank, features, clip = fields([read(t) for t in past])
    truth = np.full((len(LEADS), 82, 82), 255, np.uint8)
    for j, step in enumerate(motion.STEPS):
        target = origin + step * 300
        if target in radar:
            truth[j] = read(target)[1][123:205, 123:205]
    return features, truth, np.stack([score(p, r, truth) for p, r in bank]), clip


def write(stream, name, array):
    with stream.open(name + ".npy", mode="w") as file:
        np.save(file, array, allow_pickle=False)


def extract(path):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, _ = ledger(path)
    jobs = list(receipts.available(rows))
    if len(jobs) != REFERENCE["eligible"]:
        raise ValueError("Changed eligibility")
    origins = np.array([t for t, _ in jobs])
    out = OUT / "echo.npz"
    totals, masks, coverage = [], [], []
    with (
        ProcessPoolExecutor(2, initializer=setup, initargs=(path,)) as pool,
        ZipFile(out, "w", compression=ZIP_DEFLATED, compresslevel=1) as file,
    ):
        for i, (features, truth, values, clip) in enumerate(
            pool.map(project, jobs, chunksize=4)
        ):
            write(file, f"x{i}", features)
            write(file, f"y{i}", truth)
            totals.append(values)
            masks.append(truth[:, 0, 0] != 255)
            coverage.append(clip)
            if i % 50 == 0:
                print(i, "/", len(jobs), flush=True)
        index = {
            t // 60: {"active": on}
            for t, on in zip(rows, pool.map(active, rows, chunksize=20), strict=True)
        }
        write(file, "group", classify(index, origins))
        write(file, "issue", origins + 600)
        write(file, "stats", np.array(totals))
        write(file, "mask", np.array(masks))
        write(file, "clip", np.array(coverage))
        write(file, "ledger", np.array(REFERENCE["ledger_sha256"]))
    print("Matched", np.sum(masks, axis=0), flush=True)


def dual_scores(x, truth, models, *, common_cut=False):
    import dual73

    rank = x[..., 1].astype(np.float32) / 15
    coverage = {
        key: dual73.predict(x[None], config)[0] for key, config in models.items()
    }
    result = []
    for crossfade in (False, True):
        intensity = dual73.interpolate(rank[None])[0] if crossfade else rank
        for prob in coverage.values():
            p = dual73.interpolate(prob[None])[0] if crossfade else prob
            raw = score(p, intensity, truth)
            if common_cut:
                result.append(raw)
                continue
            threshold = (p >= models["frozen"]["cut"]).astype(np.float32)
            # Use continuous probabilities for pixel errors, keeping thresholded masks for FSS and CSI.
            binary = score(threshold, intensity, truth)
            for key in (receipts.fields.OVERLAP, receipts.fields.GRID):
                raw[:, key] = binary[:, key]
            result.append(raw)
    return np.stack(result)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def infer():
    import dual73

    cv2.setNumThreads(1)
    path = OUT / "dual-fit.npz"
    models = dual73.models(path)
    saved = OUT / "echo.npz"
    with np.load(saved) as d:
        issue = d["issue"]
        stats = []
        for i in range(len(issue)):
            stats.append(dual_scores(d[f"x{i}"], d[f"y{i}"], models))
            if i % 100 == 0:
                print("Dual", i, "/", len(issue), flush=True)
    np.savez_compressed(
        OUT / "echo-dual.npz",
        issue=issue,
        stats=np.stack(stats),
        names=[*models, *(f"{k}_linear" for k in models)],
        cut=models["frozen"]["cut"],
        inputs=digest(saved),
        fit=digest(path),
    )


def grouped_stats(rows, mask, group):
    if rows.shape[0] != len(group) or rows.shape[2:] != (len(LEADS), SIZE):
        raise ValueError("Unexpected score bank shape")
    if mask.shape != (len(group), len(LEADS)) or not mask.any(axis=0).all():
        raise ValueError("Missing target support")
    if not (
        np.isfinite(rows).all(axis=(1, 3))[mask].all()
        and np.isnan(rows).all(axis=(1, 3))[~mask].all()
    ):
        raise ValueError("Forecasts must have the same support")
    overlap = rows[..., receipts.fields.OVERLAP].reshape(*rows.shape[:3], 3, 2, 9)
    observed = overlap[..., 0] + overlap[..., 2]
    np.testing.assert_array_equal(
        observed, np.broadcast_to(observed[:, :1], observed.shape)
    )
    return np.stack([np.nansum(rows[group == key], axis=0) for key in np.unique(group)])


def measures(total, count):
    metrics = receipts.benchmark.summarize_totals(total, count)
    inner = metrics["by_cut"]["1"]["central"]
    return {
        k: metrics[k] for k in ("fss", "central_csi", "core_csi", "brier", "area_bias")
    } | {
        "central_area_bias": inner["area_bias"],
        "central_recall": inner["recall"],
        "central_precision": inner["precision"],
        "central_fss": inner["fss9"],
        "ring_fss": metrics["by_cut"]["1"]["ring"]["fss9"],
    }


def equal_mean(values):
    # Precision can be undefined for a tracker with no predicted echoes.
    return None if None in values else float(np.mean(values))


def summarize(names, rows, mask, group):
    keys = np.unique(group)
    grouped = grouped_stats(rows, mask, group)
    counts = mask.sum(axis=0)
    common = mask[:, NEW].all(axis=1)
    if not common.any():
        raise ValueError("No fully matched origins")
    cells = grouped[:, 0, NEW, receipts.fields.OVERLAP].reshape(
        len(keys), len(NEW), 3, 2, 9
    )
    wet = ((cells[:, :, 0, :, 0] + cells[:, :, 0, :, 2]) > 0).all(axis=(1, 2))
    result = {
        "ledger_sha256": REFERENCE["ledger_sha256"],
        "eligible": len(group),
        "origins": dict(zip(map(str, LEADS), counts.tolist(), strict=True)),
        "fully_matched": int(common.sum()),
        "storm_groups": int((keys > 0).sum()),
        "supported_storms": int(((keys > 0) & wet).sum()),
        "quiet_days": int((keys < 0).sum()),
        "scores": {},
    }
    for i, name in enumerate(names):
        leads = {
            str(h): measures(total, n)
            for h, total, n in zip(
                LEADS, grouped[:, i].sum(axis=0), counts, strict=True
            )
        }
        means = {
            k: equal_mean([leads[str(LEADS[j])][k] for j in NEW]) for k in leads["5"]
        }
        comparison = receipts.benchmark.paired_mean(grouped[:, [i, 0]][:, :, NEW])
        np.testing.assert_allclose(
            comparison["gain"],
            means["fss"] - result["scores"]["combined"]["means"]["fss"] if i else 0,
            atol=1e-12,
        )
        complete = rows[common, i][:, NEW].sum(axis=0)
        result["scores"][name] = {
            "means": means,
            "leads": leads,
            "vs_combined": comparison,
            "fully_matched_fss": equal_mean(
                [measures(total, common.sum())["fss"] for total in complete]
            ),
        }
    pairs = [
        ("warped", "stationary"),
        ("rank_warped", "stationary"),
        ("frozen", "frozen_linear"),
        ("dense", "dense_linear"),
        ("dense", "frozen"),
    ]
    result["exploratory_comparisons"] = {
        f"{a}_minus_{b}": receipts.benchmark.paired_mean(
            grouped[:, [names.index(a), names.index(b)]][:, :, NEW]
        )
        for a, b in pairs
        if a in names and b in names
    }
    return result


def parity(result):
    for lead, n in zip(("15", "30", "60"), REFERENCE["origins"], strict=True):
        if n != result["origins"][lead]:
            raise ValueError("Changed verification count")
    for name, control in REFERENCE["scores"].items():
        observed = result["scores"]["frozen" if name == "dual" else name]["leads"]
        for h, lead in control["leads"].items():
            for key, expected in lead.items():
                np.testing.assert_allclose(
                    observed[h][key], expected, atol=1e-12, rtol=0
                )


def sensitivity(f, d):
    import dual73

    models = dual73.models(OUT / "dual-fit.npz")
    scores = []
    for i in range(len(f["issue"])):
        scores.append(dual_scores(f[f"x{i}"], f[f"y{i}"], models, common_cut=True))
        if i % 200 == 0:
            print("Common cutoff", i, flush=True)
    names = ("combined", *d["names"].tolist())
    baseline = f["stats"][:, :1]
    # A threshold intervention must leave every continuous pixel error unchanged.
    loss = receipts.fields.LOSS
    np.testing.assert_array_equal(np.array(scores)[..., loss], d["stats"][..., loss])
    paired = np.concatenate([baseline, np.stack(scores)], axis=1)
    return summarize(names, paired, f["mask"], f["group"])["scores"]


def report():
    path = OUT / "echo.npz"
    with np.load(path) as f, np.load(OUT / "echo-dual.npz") as d:
        if (
            f["ledger"].item() != REFERENCE["ledger_sha256"]
            or d["inputs"].item() != digest(path)
            or d["fit"].item() != digest(OUT / "dual-fit.npz")
        ):
            raise ValueError("Changed forecast archive or radar model")
        if receipts.digest(f["issue"].astype("<i8").tobytes()) != ISSUES:
            raise ValueError("Different Phase 72 receipt schedule")
        np.testing.assert_array_equal(f["issue"], d["issue"])
        names = (*NAMES, *d["names"].tolist())
        stats = np.concatenate([f["stats"], d["stats"]], axis=1)
        result = summarize(names, stats, f["mask"], f["group"])
        result["fit_sha256"] = d["fit"].item()
        result["receipt_schedule_sha256"] = ISSUES
        result["dual_cut"] = d["cut"].item()
        result["transport_cut"] = 0.5
        result["exploratory_at_050"] = sensitivity(f, d)
        result["frozen_minimum_lead_code"] = 15
        result["exploratory"] = ["frozen_linear", "dense_linear"]
        result["mean_warp_clipping"] = dict(
            zip(NAMES[4:], f["clip"][:, :, NEW].mean(axis=(0, 2)).tolist(), strict=True)
        )
    parity(result)
    (HERE / "echo.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for name, entry in result["scores"].items():
        print(
            name,
            entry["means"]["fss"],
            entry["fully_matched_fss"],
            entry["vs_combined"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("extract").add_argument("recent", type=Path)
    sub.add_parser("infer")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.action == "extract":
        extract(args.recent)
    elif args.action == "infer":
        infer()
    else:
        report()
