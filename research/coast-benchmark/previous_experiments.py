"""Replay six frozen Coast experiments against the v1-preview champion."""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
from build import write_rows
from score import DEFAULT_DATA, LEADS, brier, checksum, compare, read_values
from sensor_archive import (
    bounded,
    challenger,
    csv_rows,
    extract,
    initialize,
    json_rows,
    lc,
    minute,
    reference,
    replay,
)


def forecast(snapshot, radar, models):
    anchor, blend, full_fit = models
    t = minute(snapshot["issue_utc"])
    first = t - t % 10 - 260
    i = (t - first) // 5
    readings = {minute(k): v for k, v in snapshot["coast_network_minutes"].items()}
    data = lc.observation_panel(t, first, snapshot["station_records"], readings)
    readings.update(zip(range(t - 79, t - 19), snapshot["coast_mm"], strict=True))
    for age, img in ((20, 1), (10, 3)):
        data["radar"][i - age // 5, 0] = radar(snapshot["radar"][img])
    net = replay.Network(data, first)
    projection = {t: np.array(snapshot["radar_projection"])}
    west = data["radar"][[i - 4, i - 2], 0, 3]
    peers = net.history[i - 6, 1:, 1]
    # Phase 52 keeps the champion when its regime inputs are unavailable.
    votes = [
        west[1] > west[0],
        max(snapshot["coast_mm"][-15:]) > 0,
        (peers > 0).sum() >= 2,
    ]
    use_fixed = bool(
        np.isfinite(west).all() and np.isfinite(peers).sum() >= 2 and sum(votes) < 2
    )
    results, active, baseline, vectors = {}, {}, {}, {}
    for lead in LEADS:
        h = str(lead)
        ref, gate, _ = reference(lead, [t], projection, readings)
        ref = float(1 - ref[0, 0])
        active[h] = bool(gate[0])
        packet = next(replay.packets(net, np.array([i]), lead))
        features = {
            k: v
            for k, v in packet["features"].items()
            if not k.startswith(replay.PREFIX)
        }
        subsets = packet["subsets"]
        p47 = replay.coast_binary.predict(anchor, lead, ref, active[h], features)[
            "wet_probability"
        ]
        baseline[h] = replay.coast_blend.predict(
            blend, anchor, lead, ref, active[h], features, subsets
        )["wet_probability"]
        fixed = ref
        if active[h]:
            views = replay.coast_blend.prepare_views(
                anchor["fields"], features, lead, subsets
            )
            experts = replay.coast_blend.expert_predictions(blend, views)
            group_mean = float(
                np.mean(
                    [np.mean([experts[k] for k in keys]) for keys in blend["groups"]]
                )
            )
            fixed = 0.75 * p47 + 0.25 * group_mean
        results[h] = {
            "phase43": ref,
            "phase47": p47,
            "phase49_learned": baseline[h],
            "phase49_fixed": fixed,
        }
        vectors[h] = {
            "metar": [
                bounded(v, s)
                for v, s in zip(snapshot["airport"], (100, 10, 20, 1), strict=True)
            ],
            "infrared": snapshot["infrared_brightness_trend"],
            "sounding": [
                bounded(v, s)
                for v, s in zip(snapshot["sounding"], (100, 20), strict=True)
            ],
            "gfs": [
                bounded(v, s)
                for v, s in zip(
                    snapshot["gfs"][h], (5, 100, 40, 1000, 100) * 2, strict=True
                )
            ],
        }
    packet = {
        "champion": {"model": challenger.auxiliary.CHAMPION, "probability": baseline},
        "features": vectors,
    }
    half = challenger.forecast(packet, active, full_fit)
    full = challenger.forecast(packet, active, full_fit, full_strength=True)
    for h, row in results.items():
        row.update(
            phase51_half=half[h],
            phase52_regime=row["phase49_fixed"] if use_fixed and active[h] else full[h],
            champion=full[h],
        )
    return results


def run(directory, output):
    manifest = json.loads((directory / "manifest.json").read_text())

    def verified(name):
        path = directory / name
        if checksum(path) != manifest["sha256"][name]:
            raise ValueError(f"Benchmark checksum mismatch for {name}")
        return path

    initialize({"coast": lc.SITES["coast"]})

    @cache
    def radar(name):
        stats = extract((name, verified(name)))[1]
        if stats is None:
            raise ValueError(f"Unsupported radar image {name}")
        return stats[0]

    models = (
        replay.coast_binary.load_model(),
        replay.coast_blend.load_model(),
        challenger.load_fit(),
    )
    truth_file = verified("eval.csv.gz")
    incumbent = read_values(verified("incumbent.csv.gz"), "p_rain")
    issues = {(r["issue_utc"], r["snapshot"]) for r in csv_rows(truth_file)}
    predictions = {}
    for issue, name in sorted(issues):
        snapshot = json_rows(verified(name))
        if snapshot["issue_utc"] != issue:
            raise ValueError(f"Snapshot issue mismatch for {issue}")
        for h, row in forecast(snapshot, radar, models).items():
            key = issue, int(h)
            if row.pop("champion") != incumbent[key]:
                raise ValueError(f"Champion replay differs at {key}")
            for arm, probability in row.items():
                predictions.setdefault(arm, []).append((*key, probability))

    output.mkdir(parents=True, exist_ok=True)
    truth = read_values(truth_file, "rain")
    base = brier(truth, incumbent)
    summary = {
        "version": manifest["version"],
        "manifest_sha256": checksum(directory / "manifest.json"),
        "forecasts": len(issues),
        "rows": len(truth),
        "champion_brier": base,
        "candidates": {},
    }
    for arm, rows in predictions.items():
        file = output / (arm + ".csv.gz")
        write_rows(file, ("issue_utc", "lead_min", "p_rain"), rows)
        verdict = compare(directory, file)
        value = brier(truth, read_values(file, "p_rain"))
        summary["candidates"][arm] = {
            "brier": value,
            "change_pct": 100 * (value / base - 1),
            "scorer_output": verdict,
            "prediction_sha256": checksum(file),
        }
        print(arm, verdict)
    (output / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA / "v1-preview")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATA / "comparisons/v1-preview/previous-experiments",
    )
    args = parser.parse_args()
    run(args.dataset, args.output)
