"""Matched Coast issue-time echo forecasts and separate verification-only checks."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research"
sys.path[:0] = [str(R / d) for d in ("82-quarter", "62-radar-tracking")]
import replay82 as release
import transport
from rain_target import rate_labels

from rain import EAST, WEST

LIVE = release.archive.grid.live
PX, PY = np.subtract(LIVE.pixel(*LIVE.COAST), LIVE.CENTER) + 164
LEADS = np.array([15, 30, 60])
STEPS = (LEADS + 10) // 5
KM = np.deg2rad((EAST - WEST) / 940) * 6371 * np.cos(np.deg2rad(LIVE.COAST[0]))
Y, X = np.mgrid[-12:13, -12:13]
D = np.hypot(X, Y)
SIGMA = STEPS[:, None, None] / 2
KERNEL = np.exp(-0.5 * (D / SIGMA) ** 2)
KERNEL /= KERNEL.sum((1, 2), keepdims=True)
PERTURBATIONS = ((1, 0), (0.85, 0), (1.15, 0), (1, -10), (1, 10))
PATCH = np.s_[PY - 12 : PY + 13, PX - 12 : PX + 13]


def checked_jobs(folder, history):
    source = folder / "eval.npz"
    if release.checksum(source) != release.PANEL_SHA256:
        raise ValueError("Wrong Coast issue panel")
    sha = json.loads((R / "coast-history/coverage.json").read_text())["sha256"]
    if release.checksum(history) != sha:
        raise ValueError("Wrong scan archive")
    with np.load(source) as panel, np.load(history) as bank:
        keys = bank["matched_split"] > 0
        issues = panel["issue"]
        for k in ("issue", "x", "ticks"):
            np.testing.assert_array_equal(bank[k][keys], panel[k])
        np.testing.assert_array_equal(bank["matched_split"][keys], panel["split"])
        times, receipts, hashes = (
            bank["scan_time"],
            bank["scan_received"],
            bank["scan_sha256"],
        )
        cuts, raw = bank["scan_start"], bank["scan_png"]

    def scan(t):
        i = times.searchsorted(t)
        if i == len(times) or times[i] != t:
            return None
        data = raw[cuts[i] : cuts[i + 1]].tobytes()
        if hashlib.sha256(data).hexdigest() != hashes[i].decode():
            raise ValueError("Wrong scan bytes")
        return data

    jobs = release.jobs(folder / "v2", folder / "recent.gz", folder / "latest.gz", issues.tolist())
    for issue, (t, paths, _) in zip(issues, jobs, strict=True):
        if issue != t:
            raise ValueError("Issue order changed")
        stamps = t - np.array([25, 20, 15, 10]) * 60
        frames = [scan(s) for s in stamps]
        if frames != [path if isinstance(path, bytes) else path.read_bytes() for path in paths]:
            raise ValueError("Mismatch between release and historical images")
        recv = receipts[times.searchsorted(stamps)]
        if (recv > t).any():
            raise ValueError("Late release input")
        future = [scan(t + h * 60) for h in LEADS]
        yield t, frames, recv, future, scan(t - 300)


def kernel_mean(a):
    return np.sum(a * KERNEL, axis=(-2, -1))


def nearest(a):
    radius = np.where(a >= 0.5, D, np.inf).reshape(-1, D.size)
    j = np.argmin(radius, axis=-1)
    distance = radius.min(axis=-1)
    return tuple(
        np.where(np.isfinite(distance), v, np.nan) for v in (distance, X.ravel()[j], Y.ravel()[j])
    )


def thumbnail(rank):
    window = rank[PY - 101 : PY + 102, PX - 101 : PX + 102]
    return cv2.dilate(window, np.ones((3, 3), np.uint8))[1:-1:2, 1:-1:2].round().astype(np.uint8)


def trace(v, offsets, steps):
    x = (PX + offsets[0]).astype(np.float32)
    y = (PY + offsets[1]).astype(np.float32)
    for i in range(1, max(steps) + 1):
        x, y = x - transport.sample(v[0], x, y), y - transport.sample(v[1], x, y)
        if i in steps:
            yield x, y


def samples(a, positions):
    return np.stack([transport.sample(a, x, y) for x, y in positions])


def advect(mask, v, steps=STEPS):
    positions = list(trace(v, (X, Y), steps))
    return samples(mask, positions), positions


def variants(mask, flow):
    for speed, angle in PERTURBATIONS:
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        vx, vy = flow
        v = np.stack([c * vx - s * vy, s * vx + c * vy]).astype(np.float32) * speed
        fields, pos = advect(mask, v)
        yield kernel_mean(fields), np.array([[x[12, 12], y[12, 12]] for x, y in pos])


def features(frames):
    mask, rank = frames[-1]
    mask = mask.astype(np.float32)
    flows = transport.flows(frames, ("lk", "rank"))
    lk = flows["lk"]
    vx, vy = lk[:, PY, PX]
    speed = np.hypot(vx, vy) * KM * 12
    direction = np.degrees(np.arctan2(vx, -vy)) % 360 if speed > 0 else np.nan
    steps = np.arange(3, 17)
    field, path = advect(mask, lk, steps)
    anchor = field[STEPS - steps[0]]
    paths = [path[s - steps[0]] for s in STEPS]
    origin = np.array([[x[12, 12] - PX, y[12, 12] - PY] for x, y in paths])
    nearest_px, dx, dy = nearest(anchor)
    timing = field[STEPS[:, None] - steps[0] + np.arange(-2, 3), 12, 12]
    members, sources = map(
        np.asarray,
        zip(
            *(item for flow in (lk, flows["rank"]) for item in variants(mask, flow)),
            strict=True,
        ),
    )
    np.testing.assert_allclose(members[0], kernel_mean(anchor), atol=1e-6, rtol=0)
    separation = np.linalg.norm(sources[0] - sources[5], axis=1)
    r = samples(rank, paths)
    prior = [
        (x - transport.sample(lk[0], x, y), y - transport.sample(lk[1], x, y)) for x, y in paths
    ]
    growth = kernel_mean(r - samples(frames[-2][1], prior))
    older = transport.estimate_flow([m for m, _ in frames[:3]])
    aged = advect(frames[-2][0].astype(np.float32), older, STEPS + 1)[0]
    gy, gx = np.mgrid[-101:102, -101:102]
    preview = samples(rank, list(trace(lk, (gx, gy), STEPS)))
    thumbnails = [cv2.dilate(a, np.ones((3, 3), np.uint8))[1:-1:2, 1:-1:2] for a in preview]
    history = np.array([a[PATCH] for _, a in frames])
    dist = np.hypot(*np.subtract(np.nonzero(mask), [[PY], [PX]]))
    return {
        "scans": np.stack([thumbnail(a) for _, a in frames]),
        "projected": np.array(thumbnails).round().astype(np.uint8),
        "age": 10,
        "v_x": vx,
        "v_y": vy,
        "speed_kmh": speed,
        "direction_deg": direction,
        "local_growth": (history[-1] - history[-2])[D <= 5].mean(),
        "local_rank": history[:, D <= 5].mean(1),
        "nearest_now": dist.min() if dist.size else np.nan,
        "pure": members[0],
        "ensemble": members.mean(0),
        "spread": members.std(0),
        "members": members,
        "rank_flow": members[5],
        "mask_ensemble": members[:5].mean(0),
        "rank_mean": kernel_mean(r),
        "growth": growth,
        "wide": anchor[:, D <= 12].mean(1),
        "separation": separation,
        "point": anchor[:, 12, 12],
        "nearby": anchor[:, D <= 5].max(1),
        "timing": timing.max(1),
        "timed": timing,
        "nearest": nearest_px,
        "dx": dx,
        "dy": dy,
        "source_dx": origin[:, 0],
        "source_dy": origin[:, 1],
        "aged": kernel_mean(aged),
        "core": kernel_mean(r >= 5),
        "peak_rank": r[:, D <= 12].max(1),
        "peak_member_rank": np.max(
            [
                transport.sample(rank, a[:, :1], a[:, 1:])[:, 0]
                for a in np.ascontiguousarray(sources, dtype=np.float32)
            ],
            axis=0,
        ),
    }


def verification(frames, future, fresher):
    seen = np.array([f is not None for f in future])
    obs = [None if f is None else release.archive.decode(f)[1] for f in future]
    scans = np.full((3, 101, 101), 255, np.uint8)
    grid = np.full((3, 25, 25), np.nan)
    for j, rank in enumerate(obs):
        if rank is not None:
            grid[j] = rank[PATCH]
            scans[j] = thumbnail(rank)
    fast = np.full(3, np.nan)
    if fresher is not None:
        mask = release.archive.decode(fresher)[0]
        flow = transport.estimate_flow([m for m, _ in frames[-2:]] + [mask])
        fast = kernel_mean(advect(mask.astype(np.float32), flow, STEPS - 1)[0])
    return {
        "obs_scans": scans,
        "obs_rank": grid[:, 12, 12],
        "obs_known": seen,
        "obs_near": grid[:, D <= 5].max(1),
        "obs_mean": kernel_mean(grid),
        "obs_fresher": fast,
    }


def compute(job):
    issue, inputs, receipts, future, fresher = job
    frames = [release.archive.decode(data) for data in inputs]
    causal = features(frames)
    return dict(
        issue=issue,
        receipts=receipts,
        **causal,
        **verification(frames, future, fresher),
    )


def extract(folder, history, out):
    jobs = checked_jobs(folder, history)
    with ProcessPoolExecutor(4, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        rows = []
        for i, result in enumerate(pool.map(compute, jobs, chunksize=8), 1):
            rows.append(result)
            if i % 200 == 0:
                print(i, flush=True)
    data = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    with np.load(folder / "eval.npz") as panel:
        np.testing.assert_array_equal(data["issue"], panel["issue"])
        tracks = np.square(panel["x"][:, 23:]).reshape(-1, 3, 2, 4)
        np.testing.assert_allclose(tracks[:, :, 0, 2], data["rank_flow"], rtol=0, atol=1e-6)
    with out.open("xb") as dest:
        np.savez_compressed(dest, **data, leads=LEADS, km_per_pixel=KM)


def context(folder):
    if release.checksum(folder / "eval.npz") != release.PANEL_SHA256:
        raise ValueError("Unknown panel")
    with np.load(folder / "eval.npz") as panel:
        times = panel["issue"]
        split = panel["split"]
        ticks = panel["ticks"]
    index = np.arange(len(times))[:, None] * 65 + 2 + LEADS
    labels = rate_labels(ticks.ravel() / 10, index.ravel()).reshape(index.shape)
    if (labels < 0).any():
        raise ValueError("Missing official outcome")
    direct = folder / "v83/direct.npz"
    if (
        release.checksum(direct)
        != "f41cd3abcdaf653804399076dd41c9990cf06241e1d1b1480abf460e44e263ff"
    ):
        raise ValueError("Wrong release replay")
    with np.load(direct) as replay:
        np.testing.assert_array_equal(times, replay["issues"])
        p = replay["direct"][:, LEADS // 5]
    policy = json.loads((ROOT / "serving/thresholds.json").read_text())["coast"]["thresholds"]
    return times, split, ticks, labels, p, np.array([policy[str(h)] for h in LEADS])


def backward(folder, history, out):
    """Verification only. Follow the target back through successive observed masks."""
    cv2.setNumThreads(1)
    times, split, _, labels, p, cutoff = context(folder)
    if (
        release.checksum(history)
        != json.loads((R / "coast-history/coverage.json").read_text())["sha256"]
    ):
        raise ValueError("Wrong history")
    with np.load(history) as bank:
        offsets, png = bank["scan_start"], bank["scan_png"]
        idx = {t: i for i, t in enumerate(bank["scan_time"])}

    @lru_cache(maxsize=24)
    def frame(t):
        i = idx[t]
        return release.archive.decode(png[offsets[i] : offsets[i + 1]].tobytes())

    @lru_cache(maxsize=24)
    def flow(t):
        return transport.estimate_flow([frame(t - age)[0] for age in (600, 300, 0)])

    @lru_cache(maxsize=128)
    def path(t):
        x, y = float(PX), float(PY)
        trace = []
        for stamp in range(t, t - 71 * 60, -300):
            if stamp not in idx:
                break
            dx, dy = round(x), round(y)
            rank = frame(stamp)[1]
            block = rank[dy - 12 : dy + 13, dx - 12 : dx + 13]
            if block.shape != D.shape:
                break
            trace.append(
                [
                    stamp,
                    x - PX,
                    y - PY,
                    rank[dy, dx],
                    *[block[D <= radius].max() for radius in (2, 5, 12)],
                ]
            )
            if stamp - 300 not in idx or stamp - 600 not in idx:
                break
            vx, vy = flow(stamp)
            u, v = np.float32([[x]]), np.float32([[y]])
            x -= float(transport.sample(vx, u, v)[0, 0])
            y -= float(transport.sample(vy, u, v)[0, 0])
        return trace

    trace = np.full((*labels.shape, 15, 7), np.nan)
    for i, j in np.argwhere(labels >= 3):
        rows = path(times[i] + LEADS[j] * 60)[: STEPS[j] + 1]
        if rows:
            trace[i, j, : len(rows)] = rows
    (out.parent / "radar_work").mkdir(exist_ok=True)
    with (out.parent / "radar_work/backward.npz").open("xb") as f:
        np.savez_compressed(f, trace=trace, issue=times, leads=LEADS)
    complete = np.stack([np.isfinite(trace[:, j, s, 0]) for j, s in enumerate(STEPS)], axis=1)
    for radius, k in zip((2, 5, 12), (4, 5, 6), strict=True):
        clear = (trace[:, :, :, k] == 0) & (trace[:, :, :, 0] >= times[:, None, None])
        emergence = (clear[:, :, 1:] & clear[:, :, :-1]).any(-1) & (trace[:, :, 0, 3] >= 5)
        for part in (1, 2):
            for hit in (False, True):
                m = (split[:, None] == part) & (labels >= 3) & ((p >= cutoff) == hit)
                print(
                    "radius",
                    radius,
                    "split",
                    part,
                    "hit",
                    hit,
                    "total",
                    m.sum(0),
                    "complete",
                    (m & complete).sum(0),
                    "emergence",
                    (m & complete & emergence).sum(0),
                    "distinct",
                    len(np.unique((times[:, None] + LEADS * 60)[m & complete & emergence])),
                )


def summarize(folder, out):
    times, split, _, labels, p, cutoff = context(folder)
    with np.load(out) as bank:
        data = {k: bank[k] for k in bank.files if k not in ("scans", "projected", "obs_scans")}
    np.testing.assert_array_equal(data["issue"], times)
    with np.load(out.parent / "radar_work/backward.npz") as paths:
        np.testing.assert_array_equal(paths["issue"], times)
        origins = np.stack([paths["trace"][:, j, step] for j, step in enumerate(STEPS)], axis=1)
    drift = np.hypot(origins[:, :, 1] - data["source_dx"], origins[:, :, 2] - data["source_dy"])
    field = data["point"] >= 0.5
    near = data["nearby"] >= 0.5
    wide = data["nearest"] <= 12
    timed = data["timing"] >= 0.5
    call = p >= cutoff
    for part in (1, 2):
        selected = split[:, None] == part
        print("Panel", part)
        targets = times[:, None] + 60 * LEADS
        masks = selected & (labels >= 3)
        common = set.intersection(*(set(targets[masks[:, j], j]) for j in range(3)))
        print("Heavy+ target times represented at all leads", len(common))
        if common:
            rows = np.isin(targets, list(common))
            for name, values in [
                ("call", call),
                ("point", field),
                ("coverage", data["pure"]),
                ("rank", data["rank_mean"]),
            ]:
                print(
                    name,
                    np.where(rows, values, 0).sum(0) / (len(common) if values.dtype != bool else 1),
                )

        for lead in [*LEADS, "all"]:
            mask = selected & ((lead == LEADS) if lead != "all" else True)
            missed = mask & (labels >= 3) & ~call
            hit = mask & (labels >= 3) & call
            dry = mask & (labels == 0) & ~call
            print(
                "lead",
                lead,
                "counts, point, +5 px, +12 px, time only vs point, "
                "union(5 px,time), neither (12 px,time), strong forecast 12px, "
                "known radar, observed echo, observed strong, off-point support with observed echo, obs nearby, path drift >5 px, drift with two endpoints",
            )
            for name, use in [("miss", missed), ("hit", hit), ("correct dry", dry)]:
                print(
                    name,
                    use.sum(),
                    *[
                        np.sum(use & q)
                        for q in (
                            field,
                            near & ~field,
                            wide & ~near,
                            timed & ~field,
                            (near | timed) & ~field,
                            ~wide & ~timed,
                            data["peak_rank"] >= 5,
                            data["obs_known"],
                            data["obs_rank"] > 0,
                            data["obs_rank"] >= 5,
                            (near | timed) & ~field & (data["obs_rank"] > 0),
                            data["obs_near"] > 0,
                            drift > 5,
                            (drift > 5) & (origins[:, :, 5] > 0) & (data["obs_rank"] > 0),
                        )
                    ],
                )
        keys = ["pure", "rank_mean", "growth", "spread", "separation", "local_growth", "speed_kmh"]
        print("Means", *keys)
        for name, select in [
            ("heavy", labels >= 3),
            ("light/moderate", (labels > 0) & (labels < 3)),
            ("dry", labels == 0),
        ]:
            for decision in (False, True):
                subset = selected & select & (call == decision)
                for j in range(3):
                    mask = subset[:, j]
                    rows = [
                        data[key][mask, j] if data[key].ndim == 2 else data[key][mask]
                        for key in keys
                    ]
                    print(name, decision, LEADS[j], mask.sum(), np.round(np.mean(rows, axis=1), 3))
        valid = selected & data["obs_known"] & np.isfinite(data["obs_fresher"])
        obs = data["obs_rank"] > 0
        with np.load(folder / "eval.npz") as panel:
            group = panel["group"]
        print(
            "Mean squared error vs target echo, +15,30,60 and +60 paired differences omitting each group"
        )
        for key in ("aged", "pure", "obs_fresher", "rank_flow", "mask_ensemble", "ensemble"):
            error = np.where(valid, (data[key] - obs) ** 2, np.nan)
            delta = error[:, 2] - (data["pure"][:, 2] - obs[:, 2]) ** 2
            sensitivity = [np.nanmean(delta[group != g]) for g in np.unique(group[split == part])]
            print(
                key, valid.sum(0), np.round(np.nanmean(error, axis=0), 5), np.round(sensitivity, 5)
            )


def check(folder, out):
    times, _, _, labels, _, _ = context(folder)
    v = np.zeros((2, 328, 328), np.float32)
    v[0] = 2
    for step, (x, y) in zip(STEPS, trace(v, (X, Y), STEPS), strict=True):
        np.testing.assert_array_equal(x, PX + X - 2 * step)
        np.testing.assert_array_equal(y, PY + Y)
    blank = np.zeros((3, 25, 25))
    assert np.isnan(nearest(blank)[0]).all()
    blank[:, 16, 9] = 0.5
    np.testing.assert_array_equal(nearest(blank), np.array([[5, -3, 4]] * 3).T)
    with np.load(out) as d, np.load(out.parent / "radar_work/backward.npz") as paths:
        np.testing.assert_array_equal(d["issue"], times)
        np.testing.assert_array_equal(paths["issue"], times)
        np.testing.assert_array_equal(d["timed"][:, :, 2], d["point"])
        np.testing.assert_array_equal(d["nearby"] >= 0.5, d["nearest"] <= 5)
        np.testing.assert_array_equal(np.isfinite(d["obs_rank"]), d["obs_known"])
        np.testing.assert_allclose(d["members"].mean(1), d["ensemble"])
        np.testing.assert_array_equal(d["obs_scans"][:, :, 0, 0] == 255, ~d["obs_known"])
        np.testing.assert_array_equal(
            paths["trace"][:, :, 0, 3][labels >= 3], d["obs_rank"][labels >= 3]
        )
        for j, k in enumerate(STEPS):
            end = paths["trace"][:, j, k, 0]
            np.testing.assert_array_equal(end[np.isfinite(end)], times[np.isfinite(end)] - 600)
    print("Passed geometry, tolerance, archive alignment, member and timing checks")


def examples(folder, out):
    from datetime import UTC, datetime

    from PIL import Image, ImageDraw, ImageFont

    times, split, ticks, labels, p, cutoff = context(folder)
    with np.load(out.parent / "experts.npz") as e:
        np.testing.assert_array_equal(times, e["issue"])
        station, regional = e["station"][:, 2], e["regional"][:, 2]
    with np.load(out) as bank:
        np.testing.assert_array_equal(times, bank["issue"])
        scans, proj, obs = bank["scans"], bank["projected"], bank["obs_scans"]
        near = bank["nearest"][:, 2]
    palette = np.array(
        [
            [17, 32, 53],
            [37, 91, 133],
            [40, 131, 171],
            [36, 169, 174],
            [38, 194, 160],
            [139, 220, 135],
            [220, 230, 129],
            [252, 209, 92],
            [252, 170, 61],
            [249, 127, 57],
            [239, 95, 75],
            [226, 69, 107],
            [215, 70, 152],
            [209, 88, 202],
            [228, 152, 245],
            [241, 202, 250],
            [252, 244, 255],
        ],
        dtype=np.uint8,
    )
    canvas = Image.new("RGB", (1830, 1260), "#f9fbfc")
    draw = ImageDraw.Draw(canvas)
    ink = "#142338"
    soft = "#455d72"
    teal = "#007668"

    def text(x, y, s, size=20, color=ink):
        draw.text((x, y), s, fill=color, font=ImageFont.load_default(size=size))

    text(44, 24, "What radar showed an hour before Heavy+ rain", 38)
    text(
        44,
        80,
        "Coast  /  Four selected +60 forecasts  /  Issue times in UTC, 2026  /  Quarter-weight rain signal at 39.05%",
        23,
        soft,
    )
    for j, title in enumerate(
        [
            "Issue and decision",
            "-25 min",
            "-20 min",
            "-15 min",
            "-10 min",
            "Projected +60",
            "Observed +60",
            "Gauge  /  mm per min",
        ]
    ):
        text(
            44 if j == 0 else 96 + 212 * j,
            137,
            title,
            20,
            teal if j in (6, 7) else soft,
        )
    heavy = labels[:, 2] >= 3
    call = p[:, 2] >= cutoff[2]
    miss = heavy & ~call
    choices = [
        np.argmax(np.where(heavy & call, p[:, 2], -1)),
        np.argmin(np.where(miss & (split == 1), cutoff[2] - p[:, 2], np.inf)),
        np.argmin(np.where(miss & (split == 1), p[:, 2], np.inf)),
        np.argmin(np.where(miss & (split == 2), p[:, 2], np.inf)),
    ]
    for row, i in enumerate(choices):
        y = 183 + 237 * row
        stamp = datetime.fromtimestamp(int(times[i]), UTC)
        text(44, y, f"{('Benchmark', 'Cutoff fit')[split[i] - 1]}   {stamp:%d %b %H:%M}", 20)
        text(
            44,
            y + 36,
            f"{'Hit' if call[i] else 'Miss'}   {p[i, 2]:.1%}",
            30,
            teal if call[i] else "#ac421c",
        )
        text(44, y + 84, f"Station     {station[i]:.1%}", 19, soft)
        text(44, y + 111, f"Regional   {regional[i]:.1%}", 19, soft)
        distance = f"{near[i] * KM:.1f} km" if np.isfinite(near[i]) else "outside patch"
        text(44, y + 155, "Nearest projected echo", 17, soft)
        text(44, y + 177, distance, 19, ink)
        for j, frame in enumerate([*scans[i], proj[i, 2], obs[i, 2]]):
            x = 308 + 212 * j
            tile = Image.fromarray(palette[frame]).resize((202, 202), Image.Resampling.NEAREST)
            canvas.paste(tile, (x, y))
            draw.ellipse((x + 93, y + 93, x + 109, y + 109), outline="#101920", width=4)
            draw.ellipse((x + 94, y + 94, x + 108, y + 108), outline="white", width=2)
        mm = ticks[i] / 10
        peak = max(mm[60 + j : 63 + j].sum() for j in range(3)) * 20
        text(1580, y + 5, f"Peak   {peak:.0f} mm/h", 22)
        draw.rectangle((1580 + 180, y + 42, 1580 + 195, y + 165), fill="#f7dfc1")
        draw.line((1580, y + 165, 1775, y + 165), fill=ink, width=1)
        for m, a in enumerate(mm):
            if a > 0:
                x = 1580 + 3 * m
                draw.rectangle((x, y + 165 - 120 * a / mm.max(), x + 2, y + 164), fill=teal)
        text(1580, y + 40, f"{mm.max():.1f}", 15, soft)
        for m, x in (("-2", 1580), ("+30", 1662), ("+62", 1749)):
            text(x, y + 174, m, 16, soft)
    text(
        44,
        1138,
        "White ring marks the gauge. Each map spans ~124 km, north up. The projection uses the last three of the four scans on the left.",
        21,
        ink,
    )
    text(44, 1175, "Rank", 18, soft)
    for i, c in enumerate(palette):
        draw.rectangle((103 + 26 * i, 1174, 127 + 26 * i, 1197), fill=tuple(c))
    for rank in (0, 4, 8, 12, 16):
        text(109 + rank * 26, 1205, str(rank), 16, soft)
    text(
        570,
        1173,
        "Colors show local maximum radar rank. A mask-flow projection holds motion fixed.",
        20,
        soft,
    )
    text(
        570,
        1206,
        "Observed radar and gauge are verification only. Gauge scale varies by row. Shading marks +58 to +62.",
        20,
        soft,
    )
    canvas.save(out.parent / "radar_work/examples.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("out", type=Path)
    actions = parser.add_mutually_exclusive_group()
    for mode in ("backward", "summary", "examples", "check"):
        actions.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.folder, args.out)
    elif args.examples:
        examples(args.folder, args.out)
    elif args.summary:
        summarize(args.folder, args.out)
    elif args.backward:
        backward(args.folder, args.history, args.out)
    else:
        extract(args.folder, args.history, args.out)
