"""Train on March and evaluate frozen Coast residuals on later issue times."""

import argparse
import csv
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [
    str(ROOT / "serving"),
    str(HERE.parent / "50-live-inputs"),
    str(HERE.parent / "49-coast-combinations"),
]
import auxiliary
import coast_binary
import coast_blend
from coast_packet import Network, packets
from extra_reference import base_probs, gauge_features, gauge_series
from features47 import CORE
from panel import CLOCK, index, minute

LEADS = (15, 30, 60)
GROUPS = tuple(auxiliary.GROUPS)
ARMS = {
    "full": GROUPS,
    "calibration": (),
    **{"without_" + s: tuple(k for k in GROUPS if k != s) for s in GROUPS},
}
PREFIX = ("ir_", "sonde_", "airport_", "nwp_")


def references(cache, readings):
    parts = {}
    for split in ("spring", "city"):
        with np.load(cache / "49" / f"reference-{split}.npz") as d:
            parts[split] = {
                (int(t) // 60, int(h)): (float(1 - p[0]), bool(a), int(y > 0))
                for t, h, p, a, y in zip(
                    d["issue"],
                    d["lead"],
                    d["reference"],
                    d["active"],
                    d["y"],
                    strict=True,
                )
            }
    lo, hi = map(minute, ("2026-11-23", "2026-12-07"))
    rows = {h: [] for h in LEADS}
    with gzip.open(HERE.parent / "32-maximum/pairs.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if not row["issue_utc"].startswith(("2026-11-", "2026-12-")):
                continue
            t = int(datetime.fromisoformat(row["issue_utc"]).timestamp()) // 60
            h = int(row["lead_minutes"])
            if (
                h in LEADS
                and row["scan_age_minutes"] == "10"
                and t - 79 >= lo
                and t + h + 5 < hi
            ):
                outcome = [readings.get(m) for m in range(t + h - 4, t + h + 6)]
                if None not in outcome:
                    x = [float(row[k]) for k in ("growth", "live", "max5")] + list(
                        gauge_features(readings, t)
                    )
                    rows[h].append((t, int(sum(outcome) > 0), x))
    parts["test"] = {}
    for h, batch in rows.items():
        x = np.array([r[2] for r in batch])
        probs = 1 - base_probs(x, h)[:, 0]
        active = (x[:, :3].max(axis=1) > 0) | (x[:, 4] > 0) | (x[:, 6] > 0)
        for (t, y, _), p, a in zip(batch, probs, active, strict=True):
            if (t, h) in parts["test"]:
                raise ValueError("Duplicate forecast origin and lead")
            parts["test"][t, h] = (float(p), bool(a), y)
    return parts


def physical_features(features):
    def read(k, scale):
        return auxiliary.bounded(features.get(k), scale)

    wind = None
    if "sonde_u" in features and "sonde_v" in features:
        wind = auxiliary.bounded(
            float(np.hypot(features["sonde_u"], features["sonde_v"])), 20
        )
    return {
        "metar": [
            read(k, scale)
            for k, scale in zip(
                ("airport_rh", "airport_visibility", "airport_wind", "airport_rain"),
                (100, 10, 20, 1),
            )
        ],
        "infrared": [features.get("ir_brightness"), features.get("ir_trend")],
        "gfs": [
            read("nwp_" + str(i), s) for i, s in enumerate((5, 100, 40, 1000, 100) * 2)
        ],
        "sounding": [read("sonde_rh", 100), wind],
    }


def load_cases(cache):
    _, _, readings = gauge_series(cache / "48/e10/coast-20261206-09.json")
    refs = references(cache, readings)
    with np.load(cache / "47/panel.npz") as src:
        data = dict(src)
    sites = list(data["names"])
    idx = [sites.index(s) for s in CORE]
    for k in ("rain", "radar", "surface", "ir"):
        data[k] = data[k][:, idx].copy()
    for k in ("names", "steps", "xy"):
        data[k] = data[k][idx]
    data["surface"][:, [0, 2, 3, 4], 4] = np.nan
    data["surface"][:, 1, 3] = np.nan
    # Supplement the Coast minute archive before building both labels and histories.
    for t in range(minute("2026-12-06"), minute("2026-12-09"), 5):
        vals = [readings.get(k) for k in range(t - 4, t + 1)]
        if None not in vals:
            data["rain"][index(t), 0] = sum(vals)
    net = Network(data)
    model, anchor = coast_blend.load_model(), coast_binary.load_model()
    periods = {}
    for split in ("spring", "test", "city"):
        cases = []
        with np.load(cache / "49" / f"experts-{split}.npz") as stored:
            keys = stored["rows"]
        for lead in LEADS:
            valid = [
                (int(i), int(y), refs[split][int(CLOCK[i]), lead])
                for i, _, h, y, *_ in keys
                if h == lead and (int(CLOCK[i]), lead) in refs[split]
            ]
            for (i, y, (ref, active, expected)), packet in zip(
                valid, packets(net, np.array([r[0] for r in valid]), lead), strict=True
            ):
                if y != expected:
                    raise ValueError("Gauge verification differs from reference")
                full = packet["features"]
                base = ref
                direct = ref
                if active:
                    official = {
                        k: v for k, v in full.items() if not k.startswith(PREFIX)
                    }

                    base, direct = (
                        coast_blend.predict(
                            model, anchor, lead, ref, True, fields, packet["subsets"]
                        )["wet_probability"]
                        for fields in (official, full)
                    )
                h = str(lead)
                cases.append(
                    (
                        int(CLOCK[i]) * 60,
                        lead,
                        y,
                        active,
                        base,
                        direct,
                        {
                            "champion": {"probability": {h: base}},
                            "features": {h: physical_features(full)},
                        },
                    )
                )
        print(split, len(cases), sum(r[3] for r in cases), flush=True)
        periods[split] = cases
    return periods


def fit(cases):
    return {
        arm: {
            str(h): auxiliary.estimate(
                [(r[-1], r[2]) for r in cases if r[1] == h and r[3]], str(h), groups
            )
            for h in LEADS
        }
        for arm, groups in ARMS.items()
    }


def forecasts(cases, fits):
    base = np.array([r[4] for r in cases])
    out = {"champion": base, "direct": np.array([r[5] for r in cases])}
    for arm, groups in ARMS.items():
        adjusted = base.copy()
        for i, (_, lead, _, active, p, _, packet) in enumerate(cases):
            if active:
                h = str(lead)
                offset, x = auxiliary.design(packet, h, groups)
                adjusted[i] = expit(offset + np.dot(x, fits[arm][h]))
        out[arm] = 0.5 * (base + adjusted)
        if arm == "full":
            out["unshrunk"] = adjusted
    return out


def summarize(cases, fits):
    p = forecasts(cases, fits)
    issue, h, y, active = np.array([r[:4] for r in cases]).T
    result = {}
    for name, mask in (
        ("all", np.ones(len(cases), bool)),
        ("active", active.astype(bool)),
    ):
        loss = {k: (v - y) ** 2 for k, v in p.items()}
        by = {
            k: [float(v[mask & (h == lead)].mean()) for lead in LEADS]
            for k, v in loss.items()
        }
        days = np.unique(issue[mask] // 86400)
        by_day = np.array(
            [
                [
                    (loss["champion"] - loss["full"])[
                        mask & (issue // 86400 == d) & (h == lead)
                    ].sum()
                    for lead in LEADS
                ]
                for d in days
            ]
        )
        counts = np.array(
            [
                [(mask & (issue // 86400 == d) & (h == lead)).sum() for lead in LEADS]
                for d in days
            ]
        )
        rng = np.random.default_rng(5101)
        samples = rng.integers(len(days), size=(3000, len(days)))
        day_counts = counts[samples].sum(axis=1)
        ok = np.all(day_counts > 0, axis=1)
        draws = (by_day[samples].sum(axis=1)[ok] / day_counts[ok]).mean(axis=1)
        source_coverage = {
            group: sum(
                any(v is not None for v in r[-1]["features"][str(r[1])][group])
                for r, keep in zip(cases, mask, strict=True)
                if keep
            )
            for group in GROUPS
        }
        by_outcome = {
            state: {
                arm: float(loss[arm][mask & (y == label)].mean())
                for arm in ("champion", "full")
            }
            for state, label in (("wet", 1), ("dry", 0))
            if (mask & (y == label)).any()
        }
        result[name] = {
            "source_coverage": source_coverage,
            "by_outcome": by_outcome,
            "cases": int(mask.sum()),
            "wet": int(y[mask].sum()),
            "wet_days": len(set(issue[mask & (y > 0)] // 86400)),
            "by_lead": by,
            "brier": {k: float(np.mean(v)) for k, v in by.items()},
            "gain_day_interval": np.quantile(draws, [0.025, 0.975]).tolist()
            if len(days) >= 7
            else None,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    periods = load_cases(args.cache)
    fits = fit(periods["spring"])
    out = {split: summarize(cases, fits) for split, cases in periods.items()}
    out["confirmation"] = summarize(periods["test"] + periods["city"], fits)
    (HERE / "fit.json").write_text(json.dumps(fits, indent=2, allow_nan=False) + "\n")
    (HERE / "scores.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for k, v in out.items():
        print(k, v["active"]["brier"], flush=True)


if __name__ == "__main__":
    main()
