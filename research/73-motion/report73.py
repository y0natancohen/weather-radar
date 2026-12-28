"""Embed the aggregate results and Plotly in a self-contained HTML report."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

from plotly.offline import get_plotlyjs

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def render(root, output):
    selection = read(root / "selection.json")
    data = {
        "chosen": selection["selected"],
        "dev": selection["validation"],
        "coverage": read(root / "coverage.json"),
        "scores": {},
        "echo": read(HERE / "echo.json")["scores"],
        "extra": read(HERE / "echo.json")["exploratory_at_050"],
        "effects": [],
        "history": read(root / "history.json"),
        "full": {},
    }
    with gzip.open(root / "scores.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            sample = data["scores"].setdefault(row.pop("cohort"), {})
            lead = sample.setdefault(row.pop("lead"), {})
            key = row.pop("method")
            lead[key] = {k: float(v) if v else None for k, v in row.items()}
    with (root / "effects.csv").open() as f:
        data["effects"] = [row for row in csv.DictReader(f) if row["rule"] == "all"]
    with (root / "history.csv").open() as f:
        for row in csv.DictReader(f):
            if row["lead"] == "mean":
                data["full"].setdefault(row["cohort"], {})[row["method"]] = {
                    k: float(row[k]) for k in ("brier", "gain_pct", "low", "high")
                }
    template = (HERE / "report.html").read_text()
    output.write_text(
        template.replace(
            "@@DATA@@", json.dumps(data, allow_nan=False, separators=(",", ":"))
        ).replace("@@PLOTLY@@", get_plotlyjs())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.root, args.output)
