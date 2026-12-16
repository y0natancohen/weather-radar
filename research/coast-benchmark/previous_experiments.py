"""Replay six frozen Coast experiments against the v2-centered champion."""

import argparse
import json
from pathlib import Path

import numpy as np
from build import write_rows
from run_output import run_output
from score import (
    DEFAULT_DATA,
    LEADS,
    Benchmark,
    Scorer,
    checksum,
    read_values,
)
from sensor_archive import (
    challenger,
    csv_rows,
    fixed_regime,
    json_rows,
    lc,
    minute,
    radar_images,
    reference,
    replay,
    weather_vector,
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
        data["radar"][i - age // 5, 0] = radar(snapshot["radar"][img])[0]
    net = replay.Network(data, first)
    projection = {t: np.array(snapshot["radar_projection"])}
    west = data["radar"][[i - 4, i - 2], 0, 3]
    peers = net.history[i - 6, 1:, 1]
    use_fixed = fixed_regime(west, snapshot["coast_mm"], peers)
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
        vectors[h] = weather_vector(
            snapshot["airport"],
            snapshot["infrared_brightness_trend"],
            snapshot["sounding"],
            snapshot["gfs"][h],
        )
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
    with run_output(output) as staging:
        evaluate(directory, staging)


def evaluate(directory, output):
    dataset = Benchmark(directory)
    radar = radar_images(dataset, {"coast": lc.SITES["coast"]})

    models = (
        replay.coast_binary.load_model(),
        replay.coast_blend.load_model(),
        challenger.load_fit(),
    )
    truth_file = dataset.verified("eval.csv.gz")
    incumbent = read_values(dataset.verified("incumbent.csv.gz"), "p_rain")
    issues = {(r["issue_utc"], r["snapshot"]) for r in csv_rows(truth_file)}
    predictions = {}
    for issue, name in sorted(issues):
        snapshot = json_rows(dataset.verified(name))
        if snapshot["issue_utc"] != issue:
            raise ValueError(f"Snapshot issue mismatch for {issue}")
        for h, row in forecast(snapshot, radar, models).items():
            key = issue, int(h)
            if row.pop("champion") != incumbent[key]:
                raise ValueError(f"Champion replay differs at {key}")
            for arm, probability in row.items():
                predictions.setdefault(arm, []).append((*key, probability))

    scorer = Scorer(directory)
    summary = {
        "version": dataset.manifest["version"],
        "manifest_sha256": checksum(directory / "manifest.json"),
        "forecasts": len(issues),
        "rows": len(scorer.truth),
        "champion_brier": scorer.incumbent,
        "candidates": {},
    }
    for arm, rows in predictions.items():
        file = output / (arm + ".csv.gz")
        write_rows(file, ("issue_utc", "lead_min", "p_rain"), rows)
        value, verdict = scorer.result(file)
        summary["candidates"][arm] = {
            "brier": value,
            "change_pct": 100 * (value / scorer.incumbent - 1),
            "scorer_output": verdict,
            "prediction_sha256": checksum(file),
        }
        print(arm, verdict)
    (output / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA / "v2-centered")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATA / "comparisons/v2-centered/previous-experiments",
    )
    args = parser.parse_args()
    run(args.dataset, args.output)
