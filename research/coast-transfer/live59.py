"""Replay fixed motion corrections on received radar tiles from the production archive."""

import argparse
import base64
import gzip
import hashlib
import io
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import gridblur
import motion
import numpy as np
import transfer
from panel59 import LEADS, live, probabilities, project_frames

HERE = Path(__file__).resolve().parent
from challenger import FIT_SHA256, MODEL, forecast, load_fit
from rain_target import TARGET, observed


def summarize(truth, predictions, eligible):
    use = np.isfinite(truth) & eligible[:, None]
    result = {
        "issues": int(eligible.sum()),
        "pairs": int(use.sum()),
        "wet": int(truth[use].sum()),
        "by_model": {},
    }
    for model, p in predictions.items():
        if not np.all((p[use] >= 0) & (p[use] <= 1)):
            raise ValueError("Missing or invalid probability")
        losses = (truth - p) ** 2
        by_lead = [
            float(losses[ok, j].mean()) if ok.any() else None
            for j, ok in enumerate(use.T)
        ]
        result["by_model"][model] = {
            "brier": float(np.mean(by_lead)) if None not in by_lead else None,
            "leads": by_lead,
            "detected": int(np.sum(use & (truth == 1) & (p > 0.5))),
            "false_alarms": int(np.sum(use & (truth == 0) & (p > 0.5))),
        }
    return result


def latest_sequence(radar, t):
    for extra in range(4):
        scans = []
        for age in (25, 20, 15, 10):
            revisions = radar.get(str(t - (age + 5 * extra) * 60), [])
            timely = [r for r in revisions if r[0] <= t]
            if not timely:
                break
            # The export follows revision ID order, including equal-second receipts.
            scans.append(timely[-1][1])
        if len(scans) == 4:
            return extra, scans
    return -1, []


def evaluate(data):
    # The December 12–14 grid predates model IDs. A tagged grid has a different fit.
    if any(record.get("model") is not None for record in data["grid"].values()):
        raise ValueError("Unexpected grid revision in historical replay")
    live.cv2.setNumThreads(1)
    fit = load_fit()
    rain = {
        int(day): {int(k): v for k, v in d.items()} for day, d in data["rain"].items()
    }

    @lru_cache(maxsize=8)
    def frame(digest):
        b = base64.b64decode(data["images"][digest])
        if hashlib.sha256(b).hexdigest() != digest:
            raise ValueError("Radar tile checksum mismatch")
        return live.image_fields(io.BytesIO(b))

    rows = []
    missing = Counter()
    delays = []
    for key, record in sorted(data["issued"].items()):
        t = int(key)
        meta = record["phase51"]
        if (
            meta["input_as_of"] != t
            or meta["fit_sha256"] != FIT_SHA256
            or any(r["received"] > t for r in meta["input_revisions"])
        ):
            raise ValueError("Invalid issue metadata")
        expected = forecast(meta["packet"], meta["active"], fit, full_strength=True)
        forecasts = {r["lead_minutes"]: r for r in record["leads"]}
        values = []
        truth = []
        for h in LEADS:
            r = forecasts[h]
            if (
                r["model"] != MODEL
                or abs(expected[str(h)] - r["wet_probability"]) > 1e-12
            ):
                raise ValueError("Forecast fails production replay")
            values.append(r["wet_probability"])
            target = t + h * 60
            day = (target + 120) // 86400
            label = observed(rain[day], target, unit=60) if day in rain else None
            truth.append(
                int(label > 0)
                if label is not None and record["archived_at"] < target - 300
                else np.nan
            )
        if np.isnan(truth).all():
            continue
        for age in (25, 20, 15, 10):
            revisions = data["radar"].get(str(t - age * 60), [])
            timely = [r for r in revisions if r[0] <= t]
            if not timely:
                missing[f"{age}_min_" + ("late" if revisions else "absent")] += 1
                if revisions and age == 10:
                    delays.append(min(v[0] for v in revisions) - t)
        extra, scans = latest_sequence(data["radar"], t)
        if scans:
            patch, velocity = project_frames([frame(k) for k in scans], extra)
        else:
            patch = np.zeros((4, 3, 25, 25), dtype=np.float32)
            velocity = np.zeros((4, 2), dtype=np.float32)
        rows.append((t, values, truth, patch, velocity, extra))
    stamps, p, y, patches, velocity, lag = map(np.asarray, zip(*rows))
    ready = lag == 0
    now = []
    issued_grid = np.full_like(p, np.nan)
    grid_now = np.full(len(y), np.nan)
    for i, t in enumerate(stamps):
        day = (t + 120) // 86400
        label = observed(rain[day], t, unit=60) if day in rain else None
        now.append(float(label > 0) if label is not None else np.nan)
        if str(t) in data["grid"]:
            record = data["grid"][str(t)]
            grid_now[i] = record["wet"]["0"]
            for j, h in enumerate(LEADS):
                if record["archived_at"] < t + h * 60 - 300:
                    issued_grid[i, j] = record["wet"][str(h)]
    x = motion.signals(patches, velocity)[0]
    weights = json.loads((HERE / "motion.json").read_text())["arms"]
    arms = {"phase51": p}
    for arm in ("displacement", "coverage"):
        arms[arm] = transfer.predict(x[arm], p, np.array(weights[arm]["coefficients"]))
    arms["fixed_unit"] = transfer.predict(x["displacement"], p, np.ones(1))
    grid = probabilities(patches[:, :, :, 12, 12].astype(float))
    for name in ("grid", "p58"):
        arms[name] = np.where(ready[:, None], grid[name], p)
    avg = gridblur.smooth(patches, np.column_stack([grid["p57"], grid["p58"]]))
    arms["average"] = avg[:, 1:]
    arms["quarter_all"] = 0.75 * p + 0.25 * avg[:, 1:]
    for w in (0.25, 0.5):
        hybrid = arms["fixed_unit"].copy()
        hybrid[:, 0] = p[:, 0] * (1 - w) + w * avg[:, 1]
        arms[f"blend_{int(w * 100)}_at_15_fixed_later"] = hybrid
    delayed = arms["blend_25_at_15_fixed_later"].copy()
    delayed[lag < 0] = p[lag < 0]
    for a in arms.values():
        a[~ready] = p[~ready]
    match = ready[:, None] & np.isfinite(issued_grid)
    common = np.where(match, y, np.nan)
    now_models = {
        "archived_grid": grid_now,
        "old_now": grid["old_now"],
        "p57": grid["p57"],
        "average": avg[:, 0],
    }
    now_result = summarize(
        np.asarray(now)[:, None],
        {k: v[:, None] for k, v in now_models.items()},
        ready & np.isfinite(grid_now),
    )
    return {
        "now_on_common_frames": now_result,
        "newest_age_minutes": {
            str(age): int(np.sum(lag == k)) for k, age in enumerate((10, 15, 20, 25))
        },
        "with_older_sequences": summarize(
            y, {"phase51": p, "hybrid": delayed}, np.ones_like(ready)
        ),
        "scan_unavailable_by_age": dict(missing),
        "late_newest_median_seconds": float(np.median(delays)) if delays else None,
        "late_newest_within_minute": int(np.sum(np.array(delays) <= 60)),
        "grid_error_over_1e_6": int(
            np.sum(np.abs(grid["grid"][match] - issued_grid[match]) > 1e-6)
        ),
        "max_grid_replay_error": float(
            np.max(np.abs(grid["grid"][match] - issued_grid[match]))
        ),
        "matched_issued": summarize(
            common, dict(arms, archived_grid=issued_grid), match.any(axis=1)
        ),
        "target_id": TARGET,
        "first_issue": int(stamps.min()),
        "last_issue": int(stamps.max()),
        "received_by_issue": summarize(y, arms, ready),
        "with_phase51_fallback": summarize(y, arms, np.ones_like(ready)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with gzip.open(args.archive, "rt") as f:
        print(json.dumps(evaluate(json.load(f)), indent=2, allow_nan=False))
