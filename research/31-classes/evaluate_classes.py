"""Score ordered rain probabilities on paired, outcome-sampled Tel Aviv timestamps."""
import csv
from datetime import date, datetime
import gzip
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from data import load
from model import baseline, fit, predict

HERE = Path(__file__).resolve().parent
CATEGORIES = ["Dry", "Few drops", "Light rain", "Moderate rain", "Heavy rain"]
START = {"february": date(2026, 2, 1), "november": date(2026, 11, 23)}
DAYS = {"february": 28, "november": 14}
LOCAL = ZoneInfo("Asia/Jerusalem")


def validate(p):
    if p.ndim != 2 or p.shape[1] != 5 or not np.all(np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError("Invalid five-class probabilities")
    if not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-9):
        raise ValueError("Class probabilities must sum to one")


def ranked_errors(p, y):
    validate(p)
    return (np.cumsum(p, axis=1)[:, :4] - (y[:, None] <= np.arange(4))) ** 2


def interval(rows, w, candidate, reference):
    rng = np.random.default_rng(3105)
    total = np.zeros((2000, 2))
    for panel in sorted({r["panel"] for r in rows}):
        blocks = np.zeros((DAYS[panel] // 2, 2))
        for i, r in enumerate(rows):
            if r["panel"] == panel:
                day = datetime.fromisoformat(r["target"]).astimezone(LOCAL).date()
                blocks[(day - START[panel]).days // 2] += w[i] * np.array([candidate[i], reference[i]])
        sampled = rng.integers(len(blocks), size=(len(total), len(blocks)))
        total += blocks[sampled].sum(axis=1)
    if np.any(total[:, 1] == 0):
        raise ValueError("Empty bootstrap reference")
    return np.quantile(1 - total[:, 0] / total[:, 1], [.025, .975]).tolist()


def score(rows):
    w = np.array([r["weight"] for r in rows])
    y = np.array([r["label"] for r in rows])
    p, b, g = (np.array([r[key] for r in rows]) for key in ("forecast", "constant", "growth_mix"))
    e, c, h = (ranked_errors(v, y) for v in (p, b, g))
    counts = np.bincount(y, minlength=5)
    losses = [float(np.average(x.mean(axis=1), weights=w)) for x in (e, c, h)]
    def mean(x):
        return np.average(x, axis=0, weights=w)
    # Compute paired gain for each possible label before taking extrema, so both forecasts see the same truth.
    gains = np.column_stack([(ranked_errors(b, np.full(len(y), k)) - ranked_errors(p, np.full(len(y), k))).mean(axis=1) for k in range(5)])
    lower = [min(gains[i,k] for k in r["allowed"]) for i,r in enumerate(rows)]
    upper = [max(gains[i,k] for k in r["allowed"]) for i,r in enumerate(rows)]
    return dict(n=len(y), count=counts.tolist(), wet_dates=len({r["target"][:10] for r in rows if r["label"]}),
                observed=mean(np.eye(5)[y]).tolist(), predicted=mean(p).tolist(),
                rps=losses[0], climatology_rps=losses[1], growth_mix_rps=losses[2],
                skill=1-losses[0]/losses[1], vs_growth=1-losses[0]/losses[2],
                ci=interval(rows,w,e.mean(axis=1),c.mean(axis=1)),
                growth_ci=interval(rows,w,e.mean(axis=1),h.mean(axis=1)),
                moderate_heavy_skill=1-mean(e[:,2:]).mean()/mean(c[:,2:]).mean(),
                class_brier=mean((p-np.eye(5)[y])**2).tolist(), reference_class_brier=mean((b-np.eye(5)[y])**2).tolist(),
                ambiguity_gain_bounds=[mean(lower),mean(upper)], ambiguous=sum(len(r["allowed"])>1 for r in rows))


def main():
    training = []
    coverage = {}
    for split in ("train_old","train"):
        records, coverage[split] = load(split)
        training.extend(records)
    model = fit(training)
    (HERE/"model.json").write_text(json.dumps(model, indent=2, allow_nan=False)+"\n")
    # Existing binary champion provides an independently frozen wet probability at each timestamp.
    point = HERE.parent/"07-point"
    with gzip.open(point/"predictions.csv.gz","rt") as f:
        growth = {(r["split"],r["scan"],int(r["horizon"])): float(r["p"]) for r in csv.DictReader(f)
                  if r["model"]=="finalist" and r["age"]=="10"}
    rows = []
    for split in START:
        records, coverage[split] = load(split)
        for row in records:
            q = growth[split,row["scan"],row["horizon"]]
            b = np.array(baseline(model,row))
            mix = [1-q, *(q*b[1:]/b[1:].sum())]
            rows.append(dict(row,panel=split,forecast=predict(model,row),constant=b.tolist(),growth_mix=mix))
    results = {"coverage":coverage}
    for panel in [*START, "pooled"]:
        results[panel] = {str(lead):score([r for r in rows if r["horizon"]==lead and panel in ("pooled",r["panel"])])
                          for lead in (5,10,15,30,60)}
    with gzip.open(HERE/"predictions.csv.gz","wt") as f:
        out = csv.writer(f)
        out.writerow(["panel","scan","lead_minutes","target","weight","proxy_label","plausible_labels",*CATEGORIES])
        for r in rows:
            out.writerow([r["panel"],r["scan"],r["horizon"],r["target"],r["weight"],CATEGORIES[r["label"]],
                          "|".join(CATEGORIES[i] for i in r["allowed"]),*r["forecast"]])
    (HERE/"scores.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
