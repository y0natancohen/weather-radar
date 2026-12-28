"""Build the local self-contained report from the aggregate comparison results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from plotly.offline import get_plotlyjs

TEMPLATE = Path(__file__).with_name("report.html")


def render(folder, output):
    regional, coast = [
        json.loads((folder / f"{name}.json").read_text())
        for name in ("regional", "coast")
    ]
    cohorts = regional["cohorts"] | coast["cohorts"]
    values = {
        "cohorts": cohorts,
        "rows": regional["scores"] + coast["scores"],
        "selected": regional["fit"]["selected"],
        "single": regional["fit"]["single"],
    }
    page = TEMPLATE.read_text().replace("/*DATA*/", json.dumps(values, allow_nan=False))
    output.write_text(page.replace("/*PLOT*/", get_plotlyjs()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.folder, args.output)
