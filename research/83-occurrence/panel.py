"""Verify release evidence, recreate labels and reproduce signals independently."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path[:0] = [str(R / "coast-benchmark"), str(R / "82-quarter"), str(R)]
from decisions import best_threshold, counts
from freeze_rate import observations
from rain_target import RATE_CLASSES, RATE_THRESHOLDS, rate_labels, rps
from release82 import refit
from rps_score import LEADS, VERSION, compare

A = np.array(LEADS) // 5
F = A[1:]
M = np.setdiff1d(np.arange(13), A)
ROLES = ["Benchmark", "Cutoff fit"]


def read(file):
    return json.loads(file.read_bytes())


def checked(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected archive {path.name}")


def policy(path):
    rules = read(path)
    return np.array([rules["grid" if h == 0 else "coast"]["thresholds"][str(h)] for h in range(0, 61, 5)])


def load(q, history):
    benchmark = q / "coast-benchmark" / VERSION
    reference = compare(benchmark)
    current = read(benchmark / "benchmark.json")
    checked(history, read(R / "coast-history/coverage.json")["sha256"])
    for name, digest in [
        ("replayed.npz", "a7f7570ed4688d628abecb8556455ed795733918bec5ca2977751e9bf3d09461"),
        ("v83/decisions83.json", "460a9e6d29b267d607d77696cbcaf008aa3ffb584e7935797378e5fc77d1b641"),
        ("v83/direct.npz", "f41cd3abcdaf653804399076dd41c9990cf06241e1d1b1480abf460e44e263ff"),
        ("v83/release/replay.npz", "f41cd3abcdaf653804399076dd41c9990cf06241e1d1b1480abf460e44e263ff"),
    ]:
        checked(q / name, digest)
    fit, native = refit(q / "eval.npz", q / "v83/direct.npz")
    assert fit == read(R / "82-quarter/cutoffs.json")
    assert json.loads(json.dumps(native)) == current["incumbent"]
    d = SimpleNamespace(**dict(np.load(q / "eval.npz")), benchmark=benchmark)
    replay = dict(np.load(q / "v83/direct.npz"))
    for k, v in np.load(q / "replayed.npz").items():
        np.testing.assert_array_equal(v, replay[k])
    d.p, d.bars = replay["direct"], replay["candidate"]
    np.testing.assert_array_equal(1 - d.p, d.bars[:, :, 0])
    np.testing.assert_array_equal(replay["v7"][:, :, 0], d.bars[:, :, 0])
    (previous,) = (q / "v83").glob("v7-*/benchmark.json")
    checked(previous, read(R / "82-quarter/results.json")["benchmark_sha256"])
    old = read(previous)
    assert old["labels"] == current["labels"] and old["previous"] == current["previous"]
    mapping = read(R / "coast-benchmark/v7-rate-map.json")
    d.v7 = np.stack([d.mass[:, h // 5] @ mapping[str(h)] for h in LEADS], axis=1)
    np.testing.assert_allclose(d.v7, np.load(q / "fits/forecasts.npz")["v7"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        d.v7[d.split == 1], [bars for _, bars in old["incumbent"]["issues"]], rtol=0, atol=1e-12
    )
    d.cut = policy(R.parent / "serving/thresholds.json")
    assert current["incumbent"]["classes"] == list(RATE_CLASSES)
    receipts = d.split == 2
    for j in F:
        y = d.ticks[receipts, 5 * j : 5 * j + 5].sum(1) > 0
        assert best_threshold(list(zip(d.p[receipts, j].tolist(), y.tolist(), strict=True))) == d.cut[j]
    d.old = policy(R / "unified/thresholds-v7.json")
    d.call = d.p >= d.cut
    d.target = d.issue[:, None] + 300 * np.arange(13)
    d.win = d.ticks.reshape(len(d.issue), 13, 5)
    d.burst = np.isin((d.win / 10 >= RATE_THRESHOLDS[1]).sum(2), [1, 2]) & (d.win == 0).any(2)
    d.y = rate_labels(d.ticks.ravel() / 10, np.arange(2, d.ticks.size, 5)).reshape(d.p.shape)
    assert (d.ticks >= 0).all() and np.array_equal(d.y > 0, d.win.sum(2) > 0)
    d.prev = np.roll(d.y, 1, axis=1)
    for i in (1, 2):
        use = d.split == i
        y, prev = observations(d.issue[use].tolist(), d.ticks[use])
        np.testing.assert_array_equal(d.y[use][:, A], y)
        d.prev[use, 0] = np.array(prev)[:, 0]
        np.testing.assert_array_equal(d.prev[use][:, A], prev)
        if i == 1:
            assert current["labels"] == y and current["previous"] == prev
            np.testing.assert_allclose(
                reference["incumbent"]["rps"], rps(d.y[use][:, A], d.bars[use][:, A]), rtol=0, atol=1e-14
            )
    with np.load(history) as bank:
        sel = bank["matched_split"] > 0
        for key in ("issue", "ticks", "x"):
            np.testing.assert_array_equal(bank[key][sel], getattr(d, key))
        np.testing.assert_array_equal(bank["matched_split"][sel], d.split)
        np.testing.assert_array_equal(bank["y"][sel], d.y[:, A])
        np.testing.assert_array_equal(bank["burst"][sel], d.burst[:, F])
        d.timing = bank["timing"][sel]
        d.storm = bank["storm"][sel]
        d.gauge = bank["gauge_tick"]
        d.start = int(bank["gauge_start"])
        d.gauge_received = bank["gauge_received"]
        scan = d.issue[:, None] - np.array([25, 20, 15, 10]) * 60
        indices = np.searchsorted(bank["scan_time"], scan)
        np.testing.assert_array_equal(bank["scan_time"][indices], scan)
        d.received = bank["scan_received"][indices]
        d.scan = scan
    return d


def reproduce(d, q):
    recorded = read(q / "v83/decisions83.json")
    result = read(R / "82-quarter/results.json")
    device = [x for suffix in ("", "2") for x in read(q / "remote" / f"diff{suffix}.json")]
    print("Device", len(device), max(e["1"]["rain"] for e in device))
    for i, e in enumerate(device):
        if e["1"]["flips"]:
            issue = read(q / "remote" / f"{i}.json")["t"]
            print(
                "selected flips",
                i,
                [(h, d.y[d.issue == issue, h // 5].tolist()) for h, *_ in e["1"]["flips"]],
            )
    for s, name in enumerate(ROLES, 1):
        sel = d.split == s
        y, p, burst, prev = [a[sel][:, F] for a in (d.y, d.p, d.burst, d.prev)]
        print(name)
        for key, bars, cut in [("v7", d.v7, d.old), ("release", d.bars[:, A], d.cut)]:
            call = p >= cut[F]
            rec = recorded[str(s)][key]
            for label, mask in [
                ("burst", burst),
                ("heavy", y >= 3),
                ("burst_heavy", burst & (y >= 3)),
                *((f"burst{h}", burst & (F * 5 == h)) for h in LEADS[1:]),
            ]:
                assert rec[label] == {"total": mask.sum(), "miss": (mask & ~call).sum()}
            for label, mask in [("all", y >= 0), ("onset", prev == 0), ("clearing", prev > 0)]:
                dry = label == "clearing"
                assert rec[label] == counts(zip(call[mask] ^ dry, (y[mask] > 0) ^ dry, strict=True), 0.5)
            score = rps(d.y[sel][:, A], bars[sel])
            burst15 = rps(y[burst[:, 0], 0], bars[sel][burst[:, 0], 1])
            historic = result[name.lower().replace(" ", "_")]["metrics"]["v7" if key == "v7" else "quarter82_spatial"]
            np.testing.assert_allclose(
                [score, burst15], [historic["rps"], historic["slices"]["burst15"]], atol=1e-12, rtol=0
            )
            print(key, score, burst15, rec["burst"], rec["heavy"], rec["all"])
        for subset in [y >= 3, (y >= 3) & ~call]:
            print(
                "pairs, times, groups",
                subset.sum(),
                len(np.unique(d.target[sel][:, F][subset])),
                np.unique(d.group[sel][subset.any(1)]),
            )
        for j, h in enumerate(LEADS[1:]):
            heavy = y[:, j] >= 3
            v = p[heavy & ~call[:, j], j]
            print(
                h,
                len(v),
                heavy.sum(),
                np.round(np.sort(v), 4),
                "margin",
                min(cut[F[j]] - v),
                "dry prior",
                (prev[heavy & ~call[:, j], j] == 0).sum(),
            )
        print("complement flips", np.sum(call != ((1 - d.bars[sel][:, F, 0]) >= cut[F])))


if __name__ == "__main__":
    root, history = map(Path, sys.argv[1:])
    reproduce(load(root, history), root)
