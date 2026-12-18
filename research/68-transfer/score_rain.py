"""Paired storm replay. Keep receipt cases and the overlapping frozen benchmark separate."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_rain import HERE, HORIZONS, brier, combine, inputs, selection, t, write


def statistics(d, j, mask, predictions, cutoffs):
    now = d["labels"][mask, 0]
    y = d["labels"][mask, j + 1]
    if (y < 0).any() or not len(y):
        raise ValueError("Incomplete target")
    wet = y > 0
    w = d["weights"][mask] if "weights" in d else np.ones(len(wet), int)
    groups = d["groups"][mask, j]
    reference = (predictions["current"][mask, j] - wet) ** 2
    stats = {}
    for k, p in predictions.items():
        a = p[mask, j]
        delta = (a - wet) ** 2 - reference
        metrics = t.counts(t.alerts(y, w, a), cutoffs[k])
        stats[k] = {
            "brier": brier(wet, w, a),
            "unweighted": float(np.mean((a - wet) ** 2)),
            "brier_difference": float(np.average(delta, weights=w)),
            "interval": t.interval(groups, w, delta),
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "low_misses": int(((a < 0.01) & wet).sum()),
        }
        if k not in ("current", "specialist", "mixture", "evolution", "nn_dual"):
            continue
        # Post hoc sensitivity to a single storm and extreme dry calls during rain.
        dry_call = (now > 0) & (a < 0.01)
        stats[k]["while_wet"] = {
            "n": int((now > 0).sum()),
            "below_one_percent": int(dry_call.sum()),
            "wet_at_target": int((dry_call & wet).sum()),
        }
        stats[k]["omit_wet_storm_delta"] = [
            float(np.average(delta[groups != group], weights=w[groups != group]))
            for group in np.unique(groups[wet])
            if (groups != group).any()
        ]
        transitions = {}
        total_loss = np.sum(w * (a - wet) ** 2)
        for label, m in {
            "onset": (now == 0) & wet,
            "continuing": (now > 0) & wet,
            "clearing": (now > 0) & ~wet,
            "dry": (now == 0) & ~wet,
        }.items():
            if not m.any():
                continue
            transitions[label] = {
                "n": int(m.sum()),
                "brier": brier(wet[m], w[m], a[m]),
                "mean_p": float(np.average(a[m], weights=w[m])),
                "signals": int((a[m] >= cutoffs[k]).sum()),
                "loss_share": float(np.sum(w[m] * (a[m] - wet[m]) ** 2) / total_loss)
                if total_loss
                else None,
            }
        stats[k]["transitions"] = transitions
    return {
        "n": len(y),
        "wet": int(wet.sum()),
        "storms": len(np.unique(groups[wet])),
        "missing_now": int((now < 0).sum()),
        "scores": stats,
    }


def refit_alerts(d, p, j, h):
    # These cutoffs use all eligible outcomes. Never pass them to the split scorer.
    mask = (d["issue"] - 25 >= t.replay.midnight(1)) & (d["labels"][:, j + 1] >= 0)
    y = d["labels"][mask, j + 1]
    w = d["weights"][mask]
    result = {
        key: float(t.best_threshold(t.alerts(y, w, p[key][mask, j])))
        for key in ("current", "mixture", "nn_dual")
    }
    served = json.loads((HERE.parents[1] / "serving/thresholds.json").read_bytes())
    if result["current"] != served["grid"]["thresholds"][str(h)]:
        raise ValueError("Incumbent cutoff mismatch")
    return {"n": len(y), "thresholds": result}


def report(directory):
    chosen = json.loads((HERE / "selection.json").read_bytes())
    d, p = inputs(directory, "panel")
    if selection(d, p) != chosen:
        raise ValueError("Frozen model choices changed")
    c, q = inputs(directory, "coast")
    p, q = combine(p, chosen), combine(q, chosen)
    previous = HERE.parent / "64-regional"
    ref = json.loads((previous / "results.json").read_bytes())
    frozen = json.loads((previous / "frozen.json").read_bytes())
    for item in (ref, frozen):
        t.require_target(item)
    if frozen["benchmark"] != t.CONTENT_SHA256:
        raise ValueError("Unmatched frozen benchmark")
    results = {}
    for j, h in enumerate(HORIZONS):
        key = str(h)
        cuts = chosen[key]["cutoffs"]
        m = d["test"][:, j]
        results[key] = {
            "pooled": statistics(d, j, m, p, cuts),
            "receipt": statistics(d, j, m & d["receipt"], p, cuts),
            "historical": statistics(d, j, m & ~d["receipt"], p, cuts),
            "fallback": statistics(c, j, c["test"], q, cuts),
        }
        for split, data in results[key].items():
            if split == "fallback":
                expected = frozen["candidate"]["leads"][key]
                expected_n = frozen["issues"]
            else:
                old = ref["leads"][key][split]
                expected = old["scores"]["candidate"]["brier"]
                expected_n = old["n"]
                if data["storms"] != old["storms"]:
                    raise ValueError("Unpaired storm counts")
            if data["n"] != expected_n:
                raise ValueError(f"Unpaired row count for {key} {split}")
            np.testing.assert_allclose(
                data["scores"]["current"]["brier"], expected, atol=1e-9, rtol=0
            )
    cutoffs = {str(h): refit_alerts(d, p, j, h) for j, h in enumerate(HORIZONS)}
    means = {
        split: {
            key: float(
                np.mean([v[split]["scores"][key]["brier"] for v in results.values()])
            )
            for key in p
        }
        for split in results["15"]
    }
    return {
        "refit": cutoffs,
        "mean_brier": means,
        "target_id": t.TARGET,
        "benchmark": t.CONTENT_SHA256,
        "base": ref["model_sha256"],
        "selection": t.checksum(HERE / "selection.json"),
        "leads": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = report(parser.parse_args().directory)
    write(HERE / "results.json", result)
    for split in ("pooled", "receipt", "historical", "fallback"):
        for h, row in result["leads"].items():
            scores = row[split]["scores"]
            print(
                split,
                h,
                *[
                    (k, round(scores[k]["brier"], 6), round(scores[k]["f1"], 4))
                    for k in ("current", "specialist", "evolution", "mixture")
                ],
            )
