"""Fix the per-lead choices before replaying later storms."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "65-transitions"))
from panel import HORIZONS, t

RADAR = ("evolution", "area", "rank_detail")
MIX = ("current", "specialist", "evolution")


def inputs(directory, kind):
    d = dict(np.load(directory / f"{kind}.npz"))
    predictions = {"current": d["current"]}
    neural = "predictions" if kind == "panel" else kind
    for file in (f"transition-{kind}", f"tracker-{kind}", f"neural/{neural}"):
        with np.load(directory / f"{file}.npz") as arc:
            np.testing.assert_array_equal(arc["issue"], d["issue"])
            for key in sorted(set(arc.files) - {"issue"}):
                p = arc[key]
                if (
                    key in predictions
                    or p.shape != d["current"].shape
                    or not ((p >= 0) & (p <= 1)).all()
                ):
                    raise ValueError(f"Invalid {file} predictions for {key}")
                predictions[key] = p
    return d, predictions


def brier(y, w, p):
    return float(np.average((p - y) ** 2, weights=w))


def select(y, w, forecasts):
    scores = {k: brier(y, w, p) for k, p in forecasts.items()}
    winner = min(sorted(set(scores) - {"current", *RADAR}), key=scores.__getitem__)
    trio = np.stack([forecasts[k] for k in ("current", winner, "evolution")])
    weights = [
        (i / 4, j / 4, (4 - i - j) / 4)
        for i in range(4, -1, -1)
        for j in range(4 - i, -1, -1)
    ]
    best = min(weights, key=lambda a: brier(y, w, a @ trio))
    forecasts = {**forecasts, "specialist": forecasts[winner], "mixture": best @ trio}
    cuts = {k: float(t.best_threshold(t.alerts(y, w, p))) for k, p in forecasts.items()}
    return {
        "winner": winner,
        "weights": dict(zip(MIX, best, strict=True)),
        "validation": {k: brier(y, w, p) for k, p in forecasts.items()},
        "cutoffs": cuts,
    }


def selection(d, arms):
    result = {}
    for j, h in enumerate(HORIZONS):
        m = d["validation"][:, j]
        if (
            np.any(m & (d["train"][:, j] | d["test"][:, j]))
            or (d["labels"][m, j + 1] < 0).any()
        ):
            raise ValueError("Invalid validation sample")
        result[str(h)] = select(
            d["labels"][m, j + 1] > 0,
            d["weights"][m],
            {k: p[m, j] for k, p in arms.items()},
        )
    return result


def combine(arms, chosen):
    specialist = np.column_stack(
        [arms[chosen[str(h)]["winner"]][:, j] for j, h in enumerate(HORIZONS)]
    )
    src = {**arms, "specialist": specialist}
    combined = np.column_stack(
        [
            [chosen[str(h)]["weights"][key] for key in MIX]
            @ np.stack([src[key][:, j] for key in MIX])
            for j, h in enumerate(HORIZONS)
        ]
    )
    return {**src, "mixture": combined}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def site_inputs(root, name):
    with np.load(root / name) as rows:
        return dict(rows), json.loads((HERE / "selection.json").read_bytes())


def save_report(description, function, name):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("directory", type=Path)
    result = function(parser.parse_args().directory)
    write(HERE / name, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = selection(*inputs(args.directory, "panel"))
    write(HERE / "selection.json", report)
    for h, row in report.items():
        print(h, row["winner"], row["weights"], row["validation"])
