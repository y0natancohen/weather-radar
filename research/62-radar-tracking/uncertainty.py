"""Endpoint regions on dense observed links, entirely separate from echo coverage."""

import json
import math

import numpy as np
from radar_run import OUT, RESULTS, digest, locked_selection

LEADS = (5, 10, 15, 25, 40, 70)


def tracks(block):
    folder = OUT / "vectors" / f"{block}-dense"
    lock = json.loads((folder / "frozen.json").read_text())
    file = folder / "forecasts.npz"
    if lock[file.name] != digest(file.read_bytes()):
        raise ValueError("Forecast file changed")
    raw = json.loads((folder / "tracks.json").read_text())
    with np.load(file) as z:
        paths = z["lk"]
    if len(raw) != len(paths):
        raise ValueError("Track count differs")
    return raw, paths


def errors(raw, paths, step):
    rows = []
    for item, track in zip(raw, paths, strict=True):
        if len(item["path"]) <= step:
            continue
        first, last = np.array(item["path"])[[0, step]]
        end = track[step - 1]
        if np.linalg.norm(last - first) < 2:
            continue
        rows.append(
            (np.linalg.norm(end - last), np.linalg.norm(end - first), item["event"])
        )
    error = np.asarray([r[0] for r in rows])
    travel = np.asarray([r[1] for r in rows])
    return error, travel, len({r[2] for r in rows})


def region(training, tests, adaptive, level):
    def scale(d):
        return np.hypot(2, 0.15 * d) if adaptive else np.ones(len(d))

    err, motion, _ = training
    standardized = (err / scale(motion))[np.isfinite(err)]
    k = math.ceil((len(standardized) + 1) * level)
    if k > len(standardized):
        return None
    radius = np.sort(standardized)[k - 1]
    results = {}
    for block, (err, motion, n) in tests.items():
        radii = radius * scale(motion)
        valid = np.isfinite(err)
        results[block] = {
            "moving": len(err),
            "events": n,
            "valid": int(valid.sum()),
            "coverage": float(np.mean(err <= radii)) if len(err) else None,
            "mean_area_px2": float(np.mean(np.pi * radii[valid] ** 2))
            if valid.any()
            else None,
        }
    return {
        "multiplier": float(radius),
        "calibration": len(standardized),
        "results": results,
    }


def main():
    locked_selection()
    blocks = {b: tracks(b) for b in ("development", "selection", "confirmation")}
    report = {}
    for lead in LEADS:
        rows = {b: errors(*values, lead // 5) for b, values in blocks.items()}
        train = rows.pop("development")
        report[lead] = {
            k: {
                str(level): region(train, rows, adaptive, level) for level in (0.5, 0.9)
            }
            for k, adaptive in [("fixed", False), ("travel", True)]
        }
    (RESULTS / "uncertainty.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
