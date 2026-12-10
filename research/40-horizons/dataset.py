"""Point forecasts on the original five-minute issue clock, with lead-specific targets."""
import csv
from datetime import datetime
import gzip
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "33-storms"))
import experiment as study

LEADS = (15, 30, 60)


def gauge_features(mm, start, issue):
    end = issue - 20 - start
    window = mm[end-59:end+1] if end >= 59 else []
    if len(window) != 60 or not np.isfinite(window).all():
        return (0., 0., 0., 1.)
    tips = np.flatnonzero(window > 0)
    return (window[-15:].sum(), window.sum(), 59-int(tips[-1]) if len(tips) else 61, 0.)


def load():
    mm, start, storm = study.gauge_inputs()
    bounds = {name: tuple(map(study.prior.midnight, dates)) for name, dates in study.SPLITS.items()}
    groups = {name: {h: [] for h in LEADS} for name in bounds}
    by_issue = {}
    lead_names = {str(h): h for h in LEADS}
    with gzip.open(study.prior.HERE / "pairs.csv.gz", "rt") as source:
        for row in csv.DictReader(source):
            if row["scan_age_minutes"] != "10" or row["lead_minutes"] not in lead_names:
                continue
            h = lead_names[row["lead_minutes"]]
            issue = study.prior.minute(datetime.fromisoformat(row["issue_utc"]))
            target = study.prior.minute(datetime.fromisoformat(row["target_utc"]))
            scan = study.prior.minute(datetime.fromisoformat(row["scan_utc"]))
            if issue % 5 or issue != scan + 10 or target != issue + h:
                raise ValueError("Archived row violates the issue, scan, or target clock")
            split = next((k for k, (lo, hi) in bounds.items() if issue-79 >= lo and target+2 < hi), None)
            if split is None:
                continue
            if issue not in by_issue:
                by_issue[issue] = gauge_features(mm, start, issue)
            x = [float(row[k]) for k in ("growth", "live", "max5")] + list(by_issue[issue])
            y = study.prior.NAMES.index(row["class"])
            w = 1. if y else (64. if study.dry_control(target) else 0.)
            groups[split][h].append((target, y, storm[target] if y else 0, w, x))

    dataset = {}
    seen_storms = set()
    for split, by_lead in groups.items():
        dataset[split] = {}
        split_storms = set()
        for lead, rows in by_lead.items():
            t, y, g, w, x = map(np.asarray, zip(*rows, strict=True))
            if len(np.unique(t)) != len(t):
                raise ValueError(f"Duplicate +{lead} target in {split}")
            split_storms.update(g[y > 0])
            dataset[split][lead] = t, y, g, w, x
        if split_storms & seen_storms:
            raise ValueError(f"Storms overlap across splits at {split}")
        seen_storms.update(split_storms)
    return dataset
