# Reproduce the evaluation

From the repository root, restore the research script with the command below, then follow the command in the findings. The script is included verbatim for audit.

~~~sh
sed -n '/^```python$/,/^```$/p' research/56-radar-ensembles/REPLAY.md | sed '1d;$d' > research/56-radar-ensembles/run.py
~~~

```python
"""Replay four-member radar ensembles against the frozen Coast model."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "51-coast-aux-replay"))
import replay
from extra_reference import COAST, OFFSETS, radar_frame, scan_inventory, scan_stamp
from research.models import CENTER, HALF_INPUT, cv2, dense_lucaskanade, pixel
from pysteps.nowcasts.steps import forecast as steps_forecast

# Marks from the IMS radar product legend, in the decoder's color order.
RATES = np.array(
    [0, 0.1, 0.2, 0.7, 1.2, 2, 4, 6, 9, 13, 18, 24, 30, 40, 50, 100, 200],
    dtype=np.float32,
)
LEADS = (15, 30, 60)


def fields(paths):
    x, y = [p - c + HALF_INPUT for p, c in zip(pixel(*COAST), CENTER, strict=True)]
    frames = []
    for path in paths:
        decoded = radar_frame(path)
        if decoded is None:
            return None
        rank = decoded[1][y - 78 : y + 78, x - 78 : x + 78]
        frames.append(
            cv2.resize(RATES[rank.astype(int)], (96, 96), interpolation=cv2.INTER_AREA)
        )
    return np.stack(frames)


def steps_signal(rates, seed):
    if not np.isfinite(rates).all():
        raise FloatingPointError("nonfinite input rates")
    if rates.max() == 0:
        return np.zeros(len(LEADS)), True
    wet = rates >= 0.1
    db = np.full(rates.shape, -15.0, dtype=float)
    db[wet] = 10 * np.log10(rates[wet])
    if not np.isfinite(db).all():
        raise FloatingPointError("nonfinite input dB")
    velocity = dense_lucaskanade(db)
    if not np.isfinite(velocity).all():
        raise FloatingPointError("nonfinite velocity")
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        forecasts = steps_forecast(
            db[-3:],
            velocity,
            15,
            n_ens_members=4,
            seed=seed,
            precip_thr=-10,
            kmperpixel=1,
            timestep=5,
            num_workers=1,
        )
    if not np.isfinite(forecasts[:, :, 48, 48]).all():
        raise FloatingPointError("nonfinite Coast member")
    return fractions(forecasts[:, :, 48, 48], -10.0), bool(np.isfinite(forecasts).all())


def fractions(series, threshold):
    signals = []
    for lead in LEADS:
        k = (lead + 10) // 5 - 1
        signals.append((series[:, k : k + 2].max(axis=1) >= threshold).mean())
    return np.array(signals)


def calibrate(signal, wet):
    if len(np.unique(wet)) != 2:
        raise ValueError("Missing wet or dry calibration cases")

    def objective(v):
        z = v[0] + v[1] * signal
        return (np.logaddexp(0, z) - wet * z).sum() + v[1] ** 2 / 2

    result = minimize(objective, [0.0, 0.0], method="BFGS")
    if not result.success:
        raise ValueError(result.message)
    return result.x


def evaluate(rows):
    # issue, lead, observation, incumbent, blended, calibrated expert (nan if unavailable)
    issue, lead, y, p, q, expert = np.array(rows).T
    days = np.unique(issue // 86400)
    rng = np.random.default_rng(56)
    bundle = {}
    day_totals = []
    for h in LEADS:
        ix = lead == h
        supported = ix & np.isfinite(expert)
        stats = {
            "cases": int(ix.sum()),
            "wet": int(y[ix].sum()),
            "usable": int(supported.sum()),
            "usable_wet": int(y[supported].sum()),
            "usable_dry": int(supported.sum() - y[supported].sum()),
        }
        for name, pred, mask in [
            ("phase51", p, ix),
            ("blend", q, ix),
            ("phase51_supported", p, supported),
            ("expert", expert, supported),
        ]:
            truth = y[mask] == 1
            call = pred[mask] >= 0.3
            stats[name] = {
                "brier": float(np.mean((pred[mask] - y[mask]) ** 2)),
                "hits": int((call & truth).sum()),
                "misses": int((~call & truth).sum()),
                "false_alarms": int((call & ~truth).sum()),
                "dry_brier": float(np.mean(pred[mask][~truth] ** 2))
                if (~truth).any()
                else None,
                "wet_brier": float(np.mean((1 - pred[mask][truth]) ** 2))
                if truth.any()
                else None,
            }
        bundle[h] = stats
        d = (q - y) ** 2 - (p - y) ** 2
        day_totals.append(
            [
                [
                    d[ix & (issue // 86400 == day)].sum(),
                    np.count_nonzero(ix & (issue // 86400 == day)),
                ]
                for day in days
            ]
        )
    draws = rng.integers(len(days), size=(2000, len(days)))
    totals = np.asarray(day_totals)[:, draws, :].sum(axis=2)
    valid = (totals[:, :, 1] > 0).all(axis=0)
    diff = (totals[:, valid, 0] / totals[:, valid, 1]).mean(axis=0)
    return {
        "leads": bundle,
        "dates": len(days),
        "mean_brier": {
            name: float(np.mean([s[name]["brier"] for s in bundle.values()]))
            for name in ("phase51", "blend")
        },
        "paired_day_interval": np.quantile(diff, [0.025, 0.975]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("radar", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    official_fit = json.loads((replay.HERE / "fit.json").read_text())
    cases = {}
    for split, raw in replay.load_cases(args.cache).items():
        subset = [r for r in raw if r[0] % 7200 == 0]
        base = replay.forecasts(subset, official_fit)["unshrunk"]
        cases[split] = [
            (r[0], r[1], r[2], float(p)) for r, p in zip(subset, base, strict=True)
        ]
    issues = sorted({r[0] for group in cases.values() for r in group})
    wanted = {scan_stamp(t // 60 - lag) for t in issues for lag in OFFSETS}
    images = scan_inventory(args.radar, wanted)
    shared_failures = Counter()
    counts = {"all_cells": Counter(), "coast_only_sensitivity": Counter()}
    signals = {name: {} for name in counts}
    digest = sha256()
    for stamp, path in sorted(images.items()):
        digest.update(stamp.encode() + sha256(path.read_bytes()).digest())
    for t in issues:
        keys = [scan_stamp(t // 60 - lag) for lag in OFFSETS]
        if any(k not in images for k in keys):
            shared_failures["missing_scans"] += 1
            continue
        rates = fields([images[k] for k in keys])
        if rates is None:
            shared_failures["unsupported_scan"] += 1
            continue
        try:
            signal, finite = steps_signal(rates, t // 300 + 56)
        except ValueError as exc:
            if str(exc) != "x contains non-finite values":
                raise
            shared_failures[str(exc)] += 1
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            shared_failures[str(exc)] += 1
        else:
            kind = "usable_blank" if rates.max() == 0 else "usable_computed"
            signals["coast_only_sensitivity"][t] = signal
            counts["coast_only_sensitivity"][kind] += 1
            if finite:
                signals["all_cells"][t] = signal
                counts["all_cells"][kind] += 1
            else:
                counts["all_cells"]["nonfinite outside Coast"] += 1
    report = {
        "issues": len(issues),
        "input_scans": len(images),
        "scan_sha256": digest.hexdigest(),
        "cases_sha256": sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
    }
    for name in counts:
        report[name] = assess(cases, signals[name])
        report[name]["issue_status"] = dict(counts[name] + shared_failures)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def baseline_panel(rows, signals):
    by_lead = {}
    for lead in LEADS:
        panel = [r for r in rows if r[1] == lead]
        y = np.array([r[2] for r in panel], dtype=int)
        p = np.array([r[3] for r in panel])
        support = np.array([r[0] in signals for r in panel])
        call = p >= 0.3
        by_lead[lead] = {
            "cases": len(panel),
            "wet": int(y.sum()),
            "ensemble_available": int(support.sum()),
            "ensemble_available_wet": int(y[support].sum()),
            "phase51_brier": float(np.mean((p - y) ** 2)),
            "phase51_supported_brier": float(np.mean((p[support] - y[support]) ** 2))
            if support.any()
            else None,
            "phase51_misses": int(np.count_nonzero((y == 1) & ~call)),
            "phase51_false_alarms": int(np.count_nonzero((y == 0) & call)),
        }
    return {
        "leads": by_lead,
        "phase51_mean_brier": float(
            np.mean([r["phase51_brier"] for r in by_lead.values()])
        ),
    }


def assess(cases, signals):
    fits = {}
    for i, lead in enumerate(LEADS):
        chosen = [
            (signals[t][i], y)
            for t, h, y, _ in cases["spring"]
            if h == lead and t in signals
        ]
        x, y = np.asarray(chosen).reshape(-1, 2).T
        fits[lead] = {
            "n": len(x),
            "wet": int(y.sum()),
            "coef": calibrate(x, y).tolist() if len(np.unique(y)) == 2 else None,
        }
    if any(fit["coef"] is None for fit in fits.values()):
        return {
            "status": "incomplete calibration support",
            "march_fit": fits,
            "baseline": {
                name: baseline_panel(rows, signals)
                for name, rows in [
                    ("test", cases["test"]),
                    ("city", cases["city"]),
                    ("combined", cases["test"] + cases["city"]),
                ]
            },
        }
    results = {}
    predictions = []
    for split in ("test", "city"):
        rows = []
        for t, lead, y, base in cases[split]:
            alpha, beta = fits[lead]["coef"]
            if t in signals:
                expert = expit(alpha + beta * signals[t][LEADS.index(lead)])
                blend = 0.75 * base + 0.25 * expert
            else:
                expert, blend = np.nan, base
            rows.append((t, lead, y, base, blend, expert))
        results[split] = evaluate(rows)
        predictions.extend(rows)
    results["combined"] = evaluate(predictions)
    return {"status": "scored", "march_fit": fits, "steps": results}


if __name__ == "__main__":
    main()
```
