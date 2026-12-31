"""Check offline forecast projections against both reader implementations."""

import argparse
import json
import shutil
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
from candidate84 import MODEL, predictor

HERE = Path(__file__).resolve().parent
SERVING = HERE.parents[1] / "serving"
import mobile
from geometry import OVERLAY

COAST = (32.058, 34.7588)


def snapshot(issue, wet, shares):
    x, y = predictor.CONFIG["station"]
    return {
        "issue_time": issue,
        "scan_time": issue - 600,
        "model": MODEL,
        "grid": dict(OVERLAY, x0=x, y0=y, width=1, height=1),
        "coast_cell": [0, 0],
        "leads": [
            {
                "minutes": h,
                "target_time": issue + 60 * h,
                "experimental": h != 15,
                "wet_probability": [[wet[h // 5]]],
                "wet_shares": share,
            }
            for h, share in zip(predictor.LEADS, shares, strict=True)
        ],
        "intermediate": {str(h): [[wet[h // 5]]] for h in predictor.INTERMEDIATE},
    }


def checks(review, policy, dest):
    cut = [policy["grid"]["thresholds"]["0"]] + [
        policy["coast"]["thresholds"][str(h)] for h in range(5, 61, 5)
    ]
    with np.load(review / "projections.npz") as data:
        times, values, mass, shares = (data[k] for k in ("issue", "wet", "bars", "shares"))
    # The current reader binds the peak class names to a single configured model ID.
    with (
        patch.object(mobile, "QUARTER_MODEL", MODEL),
        patch.object(mobile, "POLICY", policy),
        dest.open("w") as stream,
    ):
        for i, issue in enumerate(times.tolist()):
            row = snapshot(issue, values[i].tolist(), shares[i].tolist())
            phone = mobile.forecast(row, COAST, "coast", issue + 120, timeline=True)
            if phone["classes"] != ["dry", "light", "moderate", "heavy", "violent"]:
                raise ValueError("Candidate would show incorrect class labels")
            predictions = sorted(phone["forecasts"] + phone["intermediate"], key=lambda r: r["lead_minutes"])
            np.testing.assert_array_equal([v["rain_threshold"] for v in predictions], cut)
            np.testing.assert_array_equal([v["rain_signal"] for v in predictions], values[i] >= cut)
            np.testing.assert_allclose([v["probabilities"] for v in predictions], mass[i], rtol=0, atol=1e-12)
            for entry in row["leads"]:
                del entry["target_time"], entry["experimental"]
            print(json.dumps([row, predictions], allow_nan=False), file=stream)


def verify(review):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        shutil.copytree(
            SERVING / "public", root / "public", ignore=shutil.ignore_patterns("node_modules", ".wrangler")
        )
        policy = deepcopy(predictor.POLICY)
        policy["coast"]["thresholds"] = json.loads((review / "coast-cutoffs.json").read_text())
        (root / "champion.json").write_text(json.dumps(dict(predictor.CONFIG, model=MODEL)))
        (root / "thresholds.json").write_text(json.dumps(policy))
        checks(review, policy, root / "cases.jsonl")
        subprocess.run(["bun", str(HERE / "readers84.ts"), folder], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    verify(parser.parse_args().review)
