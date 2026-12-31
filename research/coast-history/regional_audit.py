"""Check regional sampling, chronology and overlap without assigning new roles."""

import argparse
import csv
import gzip
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from project47 import ZONE, R, t

LEADS = np.asarray(t.LEADS)
ROLES = ("train", "validation", "test")


def design(issue):
    source = R / "07-point"
    weights = {}
    for path in source.glob("*-design.json"):
        weights.update(json.loads(path.read_bytes())["weights"])
    supported = set()
    regular = set()
    for path in source.glob("*features.csv.gz"):
        with gzip.open(path, "rt") as stream:
            for row in csv.DictReader(stream):
                if row["scan_lead"] != "10":
                    continue
                if row["sampling"] in ("cadence", "uniform"):
                    regular.add(row["scan"])
                elif row["sampling"] == "manifest":
                    supported.add(row["scan"])
    keys = [
        datetime.fromtimestamp(int(i) - 600, ZONE).strftime("%Y%m%d%H%M") for i in issue
    ]
    if len(regular | supported) != 10865:
        raise ValueError("Phase 07 candidate schedule changed")
    return (
        np.array(
            [1 if k in regular else weights[k] if k in supported else 0 for k in keys]
        ),
        np.array([k in weights for k in keys]),
    )


def releases(issue, ticks):
    evaluated = []
    for j, h in enumerate(LEADS):
        folder = "69-regional-release" if h != 60 else "70-dual-hour"
        with np.load(R / folder / f"lead{h}.npz") as evidence:
            if h == 60:
                windows = evidence["new_readings"][:, j]
                ok = np.isfinite(windows).all(axis=1)
                extra = evidence["new_issue"][ok]
                keys = np.r_[evidence["issue"], extra]
                windows = windows[ok]
            else:
                keys = extra = evidence["issue"]
                windows = evidence["readings"]
            np.testing.assert_array_equal(
                ticks[np.searchsorted(issue, extra), h : h + 5], np.rint(windows * 10)
            )
            mask = np.isin(issue, keys)
            if mask.sum() != len(keys):
                raise ValueError("Duplicate or missing release keys")
            evaluated.append(mask)
    return np.column_stack(evaluated)


def recent_use(minutes, prior, width):
    history = np.unique(prior)
    before = np.searchsorted(history, minutes, side="right")
    return (before > 0) & (minutes - history[before - 1] <= width)


def check_features(d, candidates):
    sys.path.insert(0, str(R / "63-learned-radar"))
    import rain_study

    t.live.cv2.setNumThreads(1)
    controls = d["regional_index"][-24:]
    sample = np.flatnonzero(candidates.all(axis=1))
    rows = np.r_[controls, sample[[0, len(sample) // 2, -1]]]
    times = d["issue"][rows]
    inputs = times[:, None] - d["ages_seconds"]
    scans = d["scan_time"]
    index = np.searchsorted(scans, inputs)
    np.testing.assert_array_equal(scans[index], inputs)
    pixels, offsets = d["scan_png"], d["scan_start"]
    patches = np.stack(
        [
            rain_study.patch(
                [pixels[offsets[j] : offsets[j + 1]].tobytes() for j in quartet]
            )
            for quartet in index
        ]
    )
    rank = d["x"][rows, 23:].reshape(-1, 3, 2, 4)[:, :, 0]
    config = json.loads((R / "63-learned-radar/arms.json").read_bytes())["dual"]
    dual = rain_study.project(times // 60, patches, rank, config)
    np.testing.assert_allclose(
        dual[: len(controls)], d["regional_tracks"][-24:, :, 2], rtol=0, atol=1e-7
    )
    print(
        "Recovered dual-flow controls and samples",
        len(controls),
        len(rows) - len(controls),
    )


def audit(d):
    issue, y, ix = d["issue"], d["y"], d["regional_index"]
    added = d["matched_split"] == 0
    added[np.r_[ix, d["coast_index"]]] = False
    weight, manifest = design(issue)
    receipt = d["regional_receipt"]
    np.testing.assert_array_equal(np.flatnonzero(weight), ix[~receipt])
    on_time = d["timing"] == "on_time"
    observed = issue[ix[receipt]]
    capture = (issue >= observed.min()) & (issue <= observed.max())
    np.testing.assert_array_equal(issue[on_time & capture], observed)
    weight[ix[receipt]] = 1
    np.testing.assert_array_equal(weight[ix], d["regional_weights"])
    np.testing.assert_array_equal(
        (d["regional_labels"][:, 1:] > 0),
        (y[ix, 1:] > 0) & (d["regional_labels"][:, 1:] >= 0),
    )
    print("New issues, raw manifest hits", added.sum(), (added & manifest).sum())
    print("Source weights", np.unique(weight[ix], return_counts=True))
    clock = np.stack([t.replay.splits(issue // 60, h) for h in LEADS], axis=2)
    eligible = clock & (y[:, 1:] >= 0)
    old = np.stack([d["regional_" + k] for k in ROLES])
    np.testing.assert_array_equal(
        old, clock[:, ix] & (d["regional_labels"][:, 1:] >= 0)
    )
    for name, original, mask in zip(ROLES, old, eligible, strict=True):
        print(
            name,
            "original",
            original.sum(0),
            "clock plus label on additions",
            mask[added].sum(0),
            "all leads",
            mask[added].all(1).sum(),
            "wet",
            (mask[added] & (y[added, 1:] > 0)).sum(0),
        )
    evaluated = releases(issue, d["ticks"])
    if not np.all(evaluated[ix][old[1] | old[2]]):
        raise ValueError("Missing original release measurements")
    extension = evaluated.copy()
    extension[ix] &= ~(old[1] | old[2])
    print(
        "Release extension / new keys / existing regional keys",
        extension.sum(0),
        extension[added].sum(0),
        extension[ix].sum(0),
    )
    candidate = on_time[:, None] & eligible[2] & ~evaluated
    print(
        "Unused in regional releases, all / new / wet / heavy",
        candidate.sum(0),
        candidate[added].sum(0),
        (candidate & (y[:, 1:] > 0)).sum(0),
        (candidate & (y[:, 1:] >= 3)).sum(0),
    )
    print(
        "All leads, plus Now, new",
        candidate.all(1).sum(),
        (candidate.all(1) & (y[:, 0] >= 0)).sum(),
        (added & candidate.all(1) & (y[:, 0] >= 0)).sum(),
    )
    for j, h in enumerate(LEADS):
        print(
            h,
            "last used",
            datetime.fromtimestamp(int(max(issue[evaluated[:, j]])), UTC),
            "first unused",
            datetime.fromtimestamp(int(min(issue[candidate[:, j]])), UTC),
        )

    tick = d["gauge_tick"]
    mm = np.where(tick >= 0, tick / 10, np.nan)
    start = int(d["gauge_start"]) // 60
    targets = issue[:, None] // 60 + LEADS
    centers = targets - start
    groups = np.zeros_like(centers)
    valid = y[:, 1:] >= 0
    groups[valid] = t.clusters(mm, centers[valid], start)[0]
    used = np.zeros_like(valid)
    used[ix] = old[0] | old[1]
    close = np.isin(groups, np.unique(groups[used])) & (groups > 0)
    scans = issue[:, None] // 60 - [25, 20, 15, 10]
    shared_scan = np.isin(scans, scans[used.any(1)]).any(1)
    shared_target = np.isin(targets, targets[used])
    shared_history = recent_use(
        issue // 60, np.r_[scans[used.any(1)].ravel(), targets[used]], 1800
    )
    first = datetime(2026, 4, 2, 6, tzinfo=UTC).timestamp()
    end = datetime(2026, 12, 9, tzinfo=UTC).timestamp()
    station = added & (y >= 0).all(1) & (issue >= first) & (issue + 65 * 60 < end)
    for name, mask in (
        ("station", station),
        ("validation dates", station & eligible[1].any(1)),
    ):
        print(
            name,
            mask.sum(),
            "share regional fit or validation scan / target / 30h / storm",
            shared_scan[mask].sum(),
            shared_target[mask].any(1).sum(),
            shared_history[mask].sum(),
            close[mask].any(1).sum(),
        )
    previous = evaluated | used
    overlap = np.isin(groups, groups[previous]) & (groups > 0)
    boundary = issue[evaluated.any(1)].max()
    clean = issue - 25 * 60 > boundary + 62 * 60
    print(
        "Cross-role target storms",
        len(set(groups[used & (groups > 0)]) & set(groups[eligible[2] & (groups > 0)])),
    )
    print(
        "Candidate storms",
        np.unique(groups[candidate & (groups > 0)]),
        "shared with prior releases",
        (candidate & overlap).sum(0),
        "after 87 min",
        candidate[clean].sum(0),
        "complete",
        (clean & candidate.all(1) & (y[:, 0] >= 0)).sum(),
    )
    print(
        "Candidates, any lead",
        candidate.any(1).sum(),
        "timely on new issues",
        on_time[added].sum(),
    )
    print(
        "After guard with four labels, heavy pairs",
        (
            clean[:, None]
            & candidate.all(1)[:, None]
            & (y[:, :1] >= 0)
            & (y[:, 1:] >= 3)
        ).sum(0),
    )
    print(
        "Overlap of train and validation storm groups",
        len(
            set(groups[ix][old[0] & (groups[ix] > 0)])
            & set(groups[ix][old[1] & (groups[ix] > 0)])
        ),
    )
    print(
        "Directly verified issues with prior 69/70 evidence but no original masks",
        [
            datetime.fromtimestamp(int(s), UTC).isoformat()
            for s in issue[extension.any(1) & added]
        ],
    )
    out = {
        "issue": issue,
        "added": added,
        "design_weight": weight,
        "timing": d["timing"],
        "shared_scan": shared_scan,
        "shared_history": shared_history,
        "after_guard": clean,
    }
    for j, h in enumerate(LEADS):
        out[f"calendar_{h}"] = np.select(
            eligible[:, :, j], ROLES, default="incomplete_or_gap"
        )
        out[f"release_{h}"] = evaluated[:, j]
        out[f"candidate_{h}"] = candidate[:, j]
        out[f"shared_target_{h}"] = shared_target[:, j]
        out[f"shared_storm_{h}"] = close[:, j]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-features", action="store_true")
    args = parser.parse_args()
    expected = json.loads(Path(__file__).with_name("coverage.json").read_bytes())[
        "sha256"
    ]
    if t.checksum(args.archive) != expected:
        raise ValueError("Unexpected Coast archive")
    with np.load(args.archive, allow_pickle=False) as data:
        columns = audit(data)
        if args.check_features:
            check_features(
                data, np.column_stack([columns[f"candidate_{h}"] for h in LEADS])
            )
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
