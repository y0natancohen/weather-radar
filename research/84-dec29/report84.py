"""Render the aggregate champion review locally without embedding forecast records."""

import argparse
import json
from pathlib import Path

from plotly.offline import get_plotlyjs


def read(path):
    return json.loads(path.read_bytes())


def render(root, output):
    panels = read(root / "matched.json")
    if (root / "later.json").is_file():
        supplement = read(root / "later.json")
        for key in ("separate", "shared_storm", "union"):
            panels[key] = supplement[key]
        for name, panel in panels.items():
            for key in ("timeline", "intermediate"):
                panel[key] = supplement[key][name]
    decision = read(root / "decision.json")
    if decision["verdict"] != "REVIEW" or decision["status"] != "pending_approval":
        raise ValueError("Review status changed")
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(panels, allow_nan=False, separators=(",", ":"))
    output.write_text(template.replace("__PANELS__", payload).replace("__PLOTLY__", get_plotlyjs()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.review, args.output)
