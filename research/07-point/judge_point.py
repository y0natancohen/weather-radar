"""Evaluate frozen exact-time predictions against independent one-minute rain records."""

import csv
import gzip
import json
import math
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from observations import load_minutes

HERE = Path(__file__).resolve().parent
ZONE = ZoneInfo("Asia/Jerusalem")
MODELS = ("reference", "climatology", "finalist")
DATES = {
    "selection": ("2025-12-22", "2026-01-19"),
    "february": ("2026-02-01", "2026-03-01"),
    "november": ("2026-11-23", "2026-12-07"),
}
AGES = (5, 10)
HORIZONS = (5, 10, 15, 30, 60)
EDGES = np.array([0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0])
MIN = timedelta(minutes=1)


def read_pairs(path, observations):
    paired = {}
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream):
            split, scan = row["split"], row["scan"]
            age, horizon = int(row["age"]), int(row["horizon"])
            stamp = (
                datetime.strptime(scan, "%Y%m%d%H%M")
                .replace(tzinfo=ZONE)
                .astimezone(timezone.utc)
            )
            target = stamp + (age + horizon) * MIN
            y, w, p = float(row["y"]), float(row["w"]), float(row["p"])
            if (
                split not in DATES
                or horizon not in HORIZONS
                or age not in AGES
                or row["model"] not in MODELS
            ):
                raise ValueError(f"Unexpected panel, lead, age, or model in {row}")
            if not (0 <= p <= 1 and w in (1, 30) and y in (0, 1)):
                raise ValueError(
                    f"Invalid probability, weight, or observation in {row}"
                )
            if target not in observations or y != int(observations[target] > 0):
                raise ValueError(
                    f"Gauge mismatch for {scan} age {age} horizon {horizon}"
                )
            key = split, scan, age, horizon
            tday = target.astimezone(ZONE).date()
            start, end = map(date.fromisoformat, DATES[split])
            if (
                not start <= tday < end
                or not start <= stamp.astimezone(ZONE).date() < end
            ):
                raise ValueError(f"Forecast or verifying minute outside split at {key}")
            entry = paired.setdefault(key, (tday, target, y, w, {}))
            if entry[2:4] != (y, w) or row["model"] in entry[4]:
                raise ValueError(f"Mismatched or duplicate forecast for {key}")
            entry[4][row["model"]] = p
    groups = defaultdict(list)
    designs = {
        split: json.loads((HERE / (split + "-design.json")).read_text())["weights"]
        for split in DATES
    }
    hit_origins = defaultdict(set)
    for (split, scan, age, horizon), (day, target, y, w, model) in paired.items():
        if set(model) != set(MODELS) or designs[split][scan] != w:
            raise ValueError(
                f"Incomplete matched predictions or weight mismatch for {scan}"
            )
        hit_origins[split, age, horizon].add(scan)
        onset = bool(y) and all(
            observations.get(target - j * MIN) == 0 for j in range(1, 31)
        )
        groups[split, age, horizon].append(
            (day, y, w, onset, *(model[n] for n in MODELS))
        )
    for split in DATES:
        supported = set(json.loads((HERE / (split + "-supported.json")).read_text()))
        for age in AGES:
            for horizon in HORIZONS:
                if (
                    not hit_origins[split, age, horizon]
                    or hit_origins[split, age, horizon] != supported
                ):
                    raise ValueError(
                        f"Missing matched forecasts {split}, age={age}, horizon={horizon}"
                    )
    return groups


def summarize(items):
    days = np.array([i[0].isoformat() for i in items])
    a = np.asarray([i[1:] for i in items], dtype=float)
    y, w, onset = a[:, 0], a[:, 1], a[:, 2].astype(bool)
    exact = {}
    calibration = []
    for j, model in enumerate(MODELS):
        p = a[:, 3 + j]
        gain = (p - y) ** 2
        winprob = np.where(y == 1, p, 1 - p)
        finite = winprob > 0
        alarm = p >= 0.10
        pos = y == 1
        hit = pos & alarm
        fp = (~pos) & alarm
        nll = float(np.average(-np.log(winprob), weights=w)) if finite.all() else None
        exact[model] = dict(
            brier=float(np.average(gain, weights=w)),
            nll=nll,
            mean_probability=float(np.average(p, weights=w)),
            mean_probability_when_wet=float(np.mean(p[pos])) if pos.any() else None,
            mean_probability_when_dry=float(np.average(p[~pos], weights=w[~pos]))
            if (~pos).any()
            else None,
            nll_infinite_cases=int((~finite).sum()),
            wet_hits=int(hit.sum()),
            wet_misses=int((pos & ~alarm).sum()),
            false_alarms=int(fp.sum()),
            weighted_false_alarms=float(w[fp].sum()),
            onset_hits=int((onset & alarm).sum()),
            onsets=int(onset.sum()),
            false_share=float(w[fp].sum() / w[alarm].sum()) if alarm.any() else None,
        )
        bins = np.searchsorted(EDGES[1:-1], p, side="right")
        for k in np.unique(bins):
            sel = bins == k
            calibration.append(
                dict(
                    model=model,
                    low=EDGES[k],
                    high=EDGES[k + 1],
                    n=int(sel.sum()),
                    wet=int(y[sel].sum()),
                    dates=len(set(days[sel])),
                    wet_dates=len(set(days[sel & pos])),
                    weight=float(w[sel].sum()),
                    mean_p=float(np.average(p[sel], weights=w[sel])),
                    observed=float(np.average(y[sel], weights=w[sel])),
                )
            )
    point_gain = (a[:, 3] - y) ** 2 - (a[:, 5] - y) ** 2
    daily = {
        d: float(np.average(point_gain[days == d], weights=w[days == d]))
        for d in np.unique(days)
    }
    wet_days = set(days[y == 1])
    return (
        dict(
            gain_on_wet_minutes=float(np.mean(point_gain[y == 1]))
            if wet_days
            else None,
            gain_on_dry_minutes=float(np.average(point_gain[y == 0], weights=w[y == 0]))
            if (y == 0).any()
            else None,
            daily_gain=daily,
            wet_dates_better=sum(daily[d] > 0 for d in wet_days),
            wet_dates_worse=sum(daily[d] < 0 for d in wet_days),
            n=len(items),
            wet=int(y.sum()),
            wet_days=len(set(days[y == 1])),
            weight=float(w.sum()),
            observed=float(np.average(y, weights=w)),
            models=exact,
        ),
        calibration,
    )


def block_stats(items, split):
    start, end = map(date.fromisoformat, DATES[split])
    blocks = np.zeros((math.ceil((end - start).days / 2), 4))
    for d, y, w, _, pr, pc, pf in items:
        blocks[(d - start).days // 2] += [
            w,
            w * (pr - y) ** 2,
            w * (pc - y) ** 2,
            w * (pf - y) ** 2,
        ]
    return blocks


def gain_intervals(panels):
    # Resample whole calendar blocks independently inside each fixed weather season.
    rng = np.random.default_rng(2051)
    observed = sum(panel.sum(axis=0) for panel in panels)
    draws = sum(
        panel[rng.integers(len(panel), size=(5000, len(panel)))].sum(axis=1)
        for panel in panels
    )
    draws = draws[draws[:, 0] > 0]
    out = {}
    for j, name in ((1, "reference"), (2, "climatology")):
        delta = (observed[j] - observed[3]) / observed[0]
        interval = (draws[:, j] - draws[:, 3]) / draws[:, 0]
        skill = 1 - observed[3] / observed[j] if observed[j] > 0 else None
        valid = draws[:, j] > 0
        skill_ci = (
            np.quantile(1 - draws[valid, 3] / draws[valid, j], [0.025, 0.975]).tolist()
            if valid.any()
            else None
        )
        out[name] = dict(
            brier_gain=float(delta),
            ci=np.quantile(interval, [0.025, 0.975]).tolist(),
            brier_skill=skill,
            skill_ci=skill_ci,
            resamples=len(draws),
        )
    return out


def gate(scores):
    primary = [scores[s]["10"]["15"]["gains"] for s in ("february", "november")]
    gains_positive = all(
        d[ref]["brier_gain"] > 0
        for d in primary
        for ref in ("reference", "climatology")
    )
    lower = scores["pooled"]["10"]["15"]["gains"]["reference"]["ci"][0]
    return {
        "verdict": "CONFIRMED" if gains_positive and lower > 0 else "HOLD",
        "both_panels_beat_both_references": gains_positive,
        "pooled_lower_bound_positive": bool(lower > 0),
    }


def report(scores, decision, bins):
    lines = [
        "# Exact-minute probability confirmation",
        "",
        f"Registered decision **{decision['verdict']}** for the frozen **{decision['finalist']}** model at +15 minutes with a 10-minute-old scan. "
        "Rain means a positive one-minute gauge increment at the requested time. "
        "Skill represents the reduction in Brier error compared with the calibrated live radar reference. "
        "Each panel and its confidence intervals cover origins with usable radar and gauge data. "
        "Positive Brier gain favours the finalist. Pooled results use independent resampling of two-day blocks within each season.",
        "",
        "| Panel (10-minute scan age) | Horizon | Wet / sampled | Wet dates | Reference Brier | Finalist Brier | Skill | 95% interval for Brier gain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("selection", "february", "november", "pooled"):
        for horizon in HORIZONS:
            v = scores[split]["10"][str(horizon)]
            r, f = v["models"]["reference"], v["models"]["finalist"]
            g = v["gains"]["reference"]
            lines.append(
                f"| {split} | +{horizon} | {v['wet']} / {v['n']} | {v['wet_days']} | "
                f"{r['brier']:.6f} | {f['brier']:.6f} | {g['brier_skill']:.1%} | "
                f"{g['ci'][0]:+.6f} to {g['ci'][1]:+.6f} |"
            )
    key = scores["pooled"]["10"]["15"]
    lines += [
        "",
        "## Reliability and warning diagnostics",
        "",
        "For the pooled confirmation at +15 minutes, read each probability range against the weighted fraction of gauge minutes with measurable rainfall. The nearby gauge and inverse-sampled dry minutes limit how precisely these rates transfer to another location.",
        "",
        "| Forecast range | Mean forecast | Measured wet rate | Sampled forecasts | Distinct wet dates |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in bins:
        if (row["split"], row["age"], row["horizon"], row["model"]) == (
            "pooled",
            10,
            15,
            "finalist",
        ):
            lines.append(
                f"| {row['low']:.0%}–{row['high']:.0%} | {row['mean_p']:.1%} | {row['observed']:.1%} | {row['n']} | {row['wet_dates']} |"
            )
    ref, final = key["models"]["reference"], key["models"]["finalist"]
    lines += [
        "",
        f"At a diagnostic alert threshold of 10%, the reference detected {ref['wet_hits']}/{key['wet']} wet target minutes and the finalist detected {final['wet_hits']}/{key['wet']}. For the first wet minute after 30 consecutive dry minutes, detection was {ref['onset_hits']}/{ref['onsets']} and {final['onset_hits']}/{final['onsets']} respectively. Paired log loss fell from {ref['nll']:.5f} to {final['nll']:.5f}.",
    ]
    lines += [
        "",
        "Coverage, climatology comparisons, NLL and 5-minute scan-age sensitivity appear in [results.json](results.json). "
        "Calibration bins include sample counts, rainy dates, inverse-sampling weights and observed rates. "
        "At the fixed 10% alert diagnostic, onset counts include only exact target minutes that were wet after 30 consecutive observed dry minutes. "
        "A shower beginning between scheduled target minutes cannot be included in these onset counts. A nonzero infinite-log-loss case count denotes a forecast of zero probability for a realized outcome. [Reliability table](reliability.csv)",
    ]
    return "\n".join(lines) + "\n"


def main():
    obs = load_minutes(extra_dir=HERE / "cache/gauge")
    groups = read_pairs(HERE / "predictions.csv.gz", obs)
    scores = {}
    bins = []
    availability = {}
    for split in (*DATES, "pooled"):
        names = ("february", "november") if split == "pooled" else (split,)
        scores[split] = {}
        if split != "pooled":
            design = json.loads((HERE / (split + "-design.json")).read_text())
            w = design["weights"].values()
            rows = groups[split, 5, 5]
            availability[split] = dict(
                design=design["counts"],
                wet_stratum_selected=sum(v == 1 for v in w),
                wet_stratum_supported=sum(r[2] == 1 for r in rows),
                dry_stratum_selected=sum(v == 30 for v in w),
                dry_stratum_supported=sum(r[2] == 30 for r in rows),
            )
        for age in AGES:
            scores[split][str(age)] = {}
            for h in HORIZONS:
                source = [groups[n, age, h] for n in names]
                info, cal = summarize([item for part in source for item in part])
                info["gains"] = gain_intervals(
                    [block_stats(items, n) for items, n in zip(source, names)]
                )
                scores[split][str(age)][str(h)] = info
                bins.extend(dict(split=split, age=age, horizon=h, **row) for row in cal)
    lock = json.loads((HERE / "lock.json").read_text())
    winner = lock["winner"]
    for h in HORIZONS:
        independently_scored = scores["selection"]["10"][str(h)]["models"]["finalist"][
            "brier"
        ]
        if not math.isclose(
            independently_scored, lock["scores"][winner][str(h)]["brier"], rel_tol=1e-9
        ):
            raise ValueError(f"Frozen selection Brier failed to reproduce at +{h}")
    decision = dict(finalist=winner, **gate(scores))
    (HERE / "results.json").write_text(
        json.dumps(
            {"decision": decision, "coverage": availability, "scores": scores},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    with (HERE / "reliability.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(bins[0]))
        writer.writeheader()
        writer.writerows(bins)
    (HERE / "report_scores.md").write_text(report(scores, decision, bins))
    print(decision)


if __name__ == "__main__":
    main()
