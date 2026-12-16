"""Score Phase 49 replays and issued Phase 51 forecasts on separate matched cohorts."""

import argparse
import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from challenger import FIT_SHA256, MODEL, auxiliary, forecast, load_fit

FORWARD_START = int(datetime(2026, 12, 11, 7, tzinfo=UTC).timestamp())


def issued_pair(t, prod, served, active, fit):
    meta = prod["phase51"]
    if meta["input_as_of"] != t or meta["fit_sha256"] != FIT_SHA256:
        raise ValueError("Unexpected Phase 51 cutoff or fit")
    if prod["model"] == auxiliary.CHAMPION:
        if meta.get("fallback_reason") != "auxiliary_cache_missing":
            raise ValueError("Unrecognized Phase 51 fallback")
        return served, False
    if prod["model"] != MODEL or meta["active"] != active:
        raise ValueError("Unexpected Phase 51 release or active leads")
    if any(ref["received"] > t for ref in meta["input_revisions"]):
        raise ValueError("Phase 51 used a late input")
    packet = meta["packet"]
    rebuilt = forecast(packet, active, fit, full_strength=True)
    if any(abs(rebuilt[h] - served[h]) > 1e-12 for h in rebuilt):
        raise ValueError("Issued probabilities differ from the released fit")
    return packet["champion"]["probability"], True


def run(data, forward=False):
    replay = {}
    issued = {}
    for key, prod in data["production"].items():
        if forward and int(key) < FORWARD_START:
            continue
        if prod["model"] == MODEL and "phase51" not in prod:
            raise ValueError("Re-export the ledger with Phase 51 inputs")
        if "phase51" in prod:
            issued[key] = prod
        elif prod["model"] == auxiliary.CHAMPION:
            replay[key] = prod
        else:
            raise ValueError("Unexpected production model")

    earlier = score(data, replay, forward, issued=False)
    if not issued:
        return earlier
    return {
        "phase49_replay": earlier,
        "phase51_issued": score(data, issued, forward, issued=True),
    }


def score(data, production, forward, *, issued):
    rain = {int(k): v for k, v in data["rain"].items()}
    summary = []
    missing_labels = late = 0
    fit = load_fit()
    for key, prod in production.items():
        t = int(key)
        served = {str(h): p for h, p, _ in prod["leads"]}
        active = {str(h): flag for h, _, flag in prod["leads"]}
        if (
            len(prod["leads"]) != 3
            or set(served) != {"15", "30", "60"}
            or any(not 0 <= value <= 1 for value in served.values())
        ):
            raise ValueError("Invalid production forecast leads")
        if issued:
            baseline, eligible = issued_pair(t, prod, served, active, fit)
            prediction = served
        else:
            baseline = served
            packet = data["features"].get(key)
            eligible = (
                packet is not None
                and t <= packet["read_finished_at"] < t + 300
                and packet["input_as_of"] == t
            )
            if eligible:
                if packet["champion"]["probability"] != baseline or (
                    packet["champion"]["captured_at"] != prod["at"]
                ):
                    raise ValueError(
                        "Saved feature packet and production forecast disagree"
                    )
                prediction = forecast(packet, active, fit)
            else:
                prediction = baseline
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
                    prediction[k],
                    eligible,
                    auxiliary.p.label_freeze(end) <= data["as_of"],
                )
            )
    a = np.asarray(summary, dtype=float).reshape(-1, 8)
    out = {
        "as_of_utc": datetime.fromtimestamp(data["as_of"], UTC).isoformat(),
        "issued_slots": len(production),
        "feature_packets": sum(
            "packet" in prod["phase51"] if issued else key in data["features"]
            for key, prod in production.items()
        ),
        "late_forecasts": late,
        "missing_or_future_labels": missing_labels,
        "finalized_rows": int(a[:, 7].sum()),
        "issue_times_scored": len(set(a[:, 0])),
    }
    for key, mask in (("all", np.ones(len(a), bool)), ("active", a[:, 3].astype(bool))):
        rows = a[mask]
        if issued:
            predictions = {"phase49": rows[:, 4], "phase51": rows[:, 5]}
        else:
            predictions = {
                "champion": rows[:, 4],
                "candidate": rows[:, 5],
                "unshrunk": 2 * rows[:, 5] - rows[:, 4],
            }
        losses = {name: (p - rows[:, 2]) ** 2 for name, p in predictions.items()}
        metrics = {}
        for h in auxiliary.p.LEADS:
            at_lead = rows[:, 1] == h
            if at_lead.any():
                metrics[h] = {
                    "rows": int(at_lead.sum()),
                    "wet": int(rows[at_lead, 2].sum()),
                    **{
                        name: float(loss[at_lead].mean())
                        for name, loss in losses.items()
                    },
                }
        out[key] = {
            "rows": len(rows),
            "wet": int(rows[:, 2].sum()),
            "fallback": int((rows[:, 6] == 0).sum()),
            "by_lead": metrics,
            "brier": {
                s: float(np.mean([m[s] for m in metrics.values()])) for s in predictions
            }
            if len(metrics) == len(auxiliary.p.LEADS)
            else {},
        }
        if issued:
            out[key]["by_outcome"] = {
                label: {
                    name: float(loss[rows[:, 2] == y].mean())
                    for name, loss in losses.items()
                }
                for label, y in (("dry", 0), ("wet", 1))
                if (rows[:, 2] == y).any()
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
