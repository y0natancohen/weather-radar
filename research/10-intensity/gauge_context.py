"""Describe gauge context around large point-probability errors on the selection panel."""
import csv
import gzip
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
POINT = HERE.parent / "07-point"
sys.path.insert(0, str(POINT))
from observations import load_minutes


def context():
    obs = load_minutes(extra_dir=POINT / "cache/gauge")
    zone = ZoneInfo("Asia/Jerusalem")
    cases = []
    with gzip.open(POINT / "predictions.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            if (r["split"], r["age"], r["horizon"], r["model"]) != (
                "selection", "10", "15", "finalist"
            ):
                continue
            scan = datetime.strptime(r["scan"], "%Y%m%d%H%M").replace(tzinfo=zone)
            target = scan + timedelta(minutes=25)
            amount = obs[target]
            wet = amount > 0
            if wet != bool(int(r["y"])):
                raise ValueError(f"Gauge mismatch at {target}")
            offsets = list(range(-5, 6))
            neighborhood = [obs.get(target + timedelta(minutes=i)) for i in offsets]
            other_wet = [i for i, value in zip(offsets, neighborhood) if i and value is not None and value > 0]
            cases.append(dict(target=target.isoformat(), p=float(r["p"]), wet=wet,
                              weight=float(r["w"]), amount=amount, other_wet=other_wet,
                              complete=None not in neighborhood))
    if len(cases) != 788 or len({r["target"] for r in cases}) != len(cases):
        raise ValueError("Selection cases differ from the fixed panel")
    panels = {}
    for wet, label, weighted in [
        (True, "lowest_probability_wet", False),
        (False, "highest_probability_dry", False),
        (False, "highest_weighted_loss_dry", True),
    ]:
        def loss(row):
            scale = row["weight"] if weighted else 1.0
            return scale * (row["p"] - row["wet"]) ** 2

        rows = sorted((r for r in cases if r["wet"] == wet), key=loss, reverse=True)
        cutoff = loss(rows[19])
        for group, sample in [("tail", [r for r in rows if loss(r) >= cutoff]),
                              ("all", rows)]:
            usable = [r for r in sample if r["complete"]]
            panels[label + "_" + group] = dict(
                n=len(sample), complete=len(usable), extra_wet=sum(bool(r["other_wet"]) for r in usable),
                days=len({r["target"][:10] for r in usable}),
                weighted_extra_wet_fraction=sum(r["weight"] for r in usable if r["other_wet"]) /
                    sum(r["weight"] for r in usable),
                min_p=min(r["p"] for r in sample), max_p=max(r["p"] for r in sample),
                examples=[r for r in sample[:3]] if group == "tail" else [],
            )
    return panels


if __name__ == "__main__":
    (HERE / "gauge-context.json").write_text(json.dumps(context(), indent=2) + "\n")
