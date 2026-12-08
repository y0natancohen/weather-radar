"""Independent paired replication of the previously fitted regional lightning correction."""
import csv
import json
from datetime import date
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from models import CENTRAL

PANELS = {
    "fresh": ("confirm", "features.csv", [(date(2025, 10, 27), 28), (date(2026, 3, 16), 28)]),
    "season": ("prospective-season", "season.csv", [(date(2026, 10, 12), 42)]),
}


def stats(pred, truth):
    return [[int((pred & truth & region).sum()), int(((pred | truth) & region).sum())]
            for region in (CENTRAL, ~CENTRAL)]


def scores(totals):
    with np.errstate(invalid="ignore", divide="ignore"):
        regional = totals[..., 0] / totals[..., 1]
    return regional @ [.6, .4]


def evaluate(panel, subset, lead, weight):
    archive, filename, spans = PANELS[panel]
    directory = HERE.parent / archive / "cache" / subset
    origins = json.loads((directory / "index.json").read_text())
    with (HERE / filename).open() as stream:
        features = {r["stamp"]: r["lightning_region_fraction"] for r in csv.DictReader(stream)}
    days = {start.fromordinal(start.toordinal() + k): i * 28 + k
            for i, (start, duration) in enumerate(spans) for k in range(duration)}
    daily = np.zeros((len(days), 2, 2, 2), int)
    changed = []
    available = positive = 0
    for stamp in origins:
        value = features[stamp]
        available += bool(value)
        active = bool(value) and float(value) > 0
        positive += active
        with np.load(directory / (stamp + ".npz")) as z:
            idx = list(z["minutes"]).index(lead)
            score = z["combined"][idx]
            cutoff = z["cutoff"][idx]
            truth = z["truth"][idx].astype(bool)
        old = score >= cutoff
        new = np.clip(score + np.float32(weight * active), 0, 1) >= cutoff
        day = days[date.fromisoformat(stamp[:8])]
        daily[day] += np.array([stats(p, truth) for p in (old, new)])
        removed_fp = int((old & ~new & ~truth & CENTRAL).sum())
        new_fn = int((old & ~new & truth & CENTRAL).sum())
        new_fp = int((~old & new & ~truth & CENTRAL).sum())
        rescued_fn = int((~old & new & truth & CENTRAL).sum())
        if any([removed_fp, new_fn, new_fp, rescued_fn]):
            changed.append([stamp, removed_fp, new_fn, new_fp, rescued_fn])
    totals = daily.sum(0)
    blocks = daily.reshape(len(days) // 2, 2, 2, 2, 2).sum(1)
    rng = np.random.default_rng(42)
    # Draw within each separated calendar period to retain the season mix.
    sampled = np.zeros((2000, 2, 2, 2), int)
    start = 0
    for _, duration in spans:
        n = duration // 2
        sampled += blocks[rng.integers(start, start + n, (2000, n))].sum(1)
        start += n
    base, candidate = scores(totals)
    dist = np.diff(scores(sampled), axis=1).ravel()
    error_totals = np.sum([row[1:] for row in changed], axis=0) if changed else np.zeros(4, int)
    return dict(origins=len(origins), valid_lightning=available, flashing=positive,
                radar_csi=base, adjusted_csi=candidate, delta=candidate-base,
                paired_interval=np.nanquantile(dist, [.025,.975]).tolist(),
                valid_draws=int(np.isfinite(dist).sum()), central_counts=totals[:,0].tolist(),
                errors=dict(zip(("removed_fp","new_fn","new_fp","rescued_fn"),error_totals.tolist())),
                origins_with_central_changes=changed)


if __name__ == "__main__":
    freeze = json.loads((HERE / "lightning-results.json").read_text())["li_regional"]
    results = {panel: {subset: {lead: evaluate(panel, subset, lead,
                        freeze[str(lead)]["development"]["weights"][0]) for lead in leads}
                        for subset, leads in [("core", (15, 30, 60)), ("only15", (15,))]}
               for panel in PANELS}
    (HERE / "lightning-confirmation.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    for panel, groups in results.items():
        for name, rows in groups.items():
            for lead, row in rows.items():
                print(panel, name, lead, {k:v for k,v in row.items() if k!="origins_with_central_changes"})
