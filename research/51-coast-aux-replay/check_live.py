"""Evaluate the frozen challenger on archived production forecasts using a fixed label snapshot."""

import argparse
import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from challenger import auxiliary, forecast, load_fit

HERE = Path(__file__).resolve().parent


FORWARD_START = int(datetime(2026, 12, 11, 7, tzinfo=UTC).timestamp())


def run(data, forward=False):
    rain = {int(k): v for k, v in data["rain"].items()}
    summary = []
    missing_labels = late = 0
    fit = load_fit()
    for key, prod in data["production"].items():
        t = int(key)
        if forward and t < FORWARD_START:
            continue
        packet = data["features"].get(key)
        eligible = (
            packet is not None
            and t <= packet["read_finished_at"] < t + 300
            and packet["input_as_of"] == t
        )
        baseline = {str(h): p for h, p, _ in prod["leads"]}
        active = {str(h): flag for h, _, flag in prod["leads"]}
        if prod["model"] != auxiliary.CHAMPION:
            raise ValueError("Unexpected production model")
        if eligible:
            if packet["champion"]["probability"] != baseline or (
                packet["champion"]["captured_at"] != prod["at"]
            ):
                raise ValueError(
                    "Saved feature packet and production forecast disagree"
                )
            corrected = forecast(packet, active, fit)
        else:
            corrected = baseline
        for h in (15, 30, 60):
            end = t + (h + 5) * 60
            if prod["at"] >= end - 600:
                late += 1
                continue
            if forward:
                label = data["final_labels"].get(f"{t}/{h}")
            else:
                window = [rain.get(s) for s in range(end - 540, end + 1, 60)]
                label = (
                    int(any(v > 0 for v in window))
                    if None not in window and end <= data["as_of"]
                    else None
                )
            if label is None:
                missing_labels += 1
                continue
            k = str(h)
            summary.append(
                (
                    t,
                    h,
                    label,
                    active[k],
                    baseline[k],
                    corrected[k],
                    eligible,
                    auxiliary.p.label_freeze(end) <= data["as_of"],
                )
            )
    a = np.asarray(summary, dtype=float).reshape(-1, 8)
    out = {
        "as_of_utc": datetime.fromtimestamp(data["as_of"], UTC).isoformat(),
        "issued_slots": sum(
            not forward or int(t) >= FORWARD_START for t in data["production"]
        ),
        "feature_packets": sum(
            not forward or int(t) >= FORWARD_START for t in data["features"]
        ),
        "late_forecasts": late,
        "missing_or_future_labels": missing_labels,
        "finalized_rows": int(a[:, 7].sum()),
        "issue_times_scored": len(set(a[:, 0])),
    }
    for key, mask in (("all", np.ones(len(a), bool)), ("active", a[:, 3].astype(bool))):
        rows = a[mask]
        metrics = {}
        for h in (15, 30, 60):
            z = rows[rows[:, 1] == h]
            if not len(z):
                continue
            metrics[h] = {
                "rows": len(z),
                "wet": int(z[:, 2].sum()),
                "champion": float(np.mean((z[:, 4] - z[:, 2]) ** 2)),
                "candidate": float(np.mean((z[:, 5] - z[:, 2]) ** 2)),
                "unshrunk": float(np.mean((2 * z[:, 5] - z[:, 4] - z[:, 2]) ** 2)),
            }
        out[key] = {
            "rows": len(rows),
            "wet": int(rows[:, 2].sum()),
            "fallback": int((rows[:, 6] == 0).sum()),
            "by_lead": metrics,
            "brier": {
                s: float(np.mean([m[s] for m in metrics.values()]))
                for s in ("champion", "candidate", "unshrunk")
            }
            if len(metrics) == len(auxiliary.p.LEADS)
            else {},
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument(
        "--forward",
        action="store_true",
        help="Only post-freeze issues and finalized gauge labels",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.snapshot, "rt") as f:
        results = run(json.load(f), args.forward)
    if args.output is not None:
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results, indent=2))
