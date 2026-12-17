"""Exercise the probability-only research blend over every cell on sampled issues."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import gps_study
import location_predictor as lp
import numpy as np
import trees
from gps_metrics import mix
from transfer_gps import transfer


def station(issue, values):
    name = lp.CONFIG["coast"]
    return {
        "model": name,
        "station": "coast",
        "issue_time": issue,
        "published_at": issue,
        "leads": [
            {"model": name, "lead_minutes": h, "wet_probability": float(p)}
            for h, p in zip(lp.LEADS[1:], values, strict=True)
        ],
    }


def run(directory, folder):
    radar, weather, truth, ref = gps_study.load(folder)
    model = json.loads(
        (folder / "model.json").read_bytes(), object_pairs_hook=lp.unique_keys
    )
    train = truth["train"]
    x = gps_study.features(radar, weather, "normal")
    forest = trees.fit(
        "forest", trees.design(x[train, 0], model["names"]), truth["labels"][train, 0]
    )
    predictor = lp.LocationPredictor(model, forest=forest)
    with np.load(folder / "trees.npz") as archive:
        if archive["choice"].item() != "forest":
            raise ValueError("Expected the selected forest")
        np.testing.assert_array_equal(archive["issue"], ref["issue"])
        np.testing.assert_array_equal(archive["pixels"], radar["pixels"])
        tree = archive["p"]
    sample = np.arange(0, len(ref["issue"]), 28)
    point = gps_study.all_pixels(model, x[~train][sample])
    expected = transfer(
        mix(0.9 * (1 - point[..., 0]) + 0.1 * tree[sample], point),
        radar["pixels"],
        ref["coast"][sample],
        0.25,
        10,
    )
    times = []
    errors = []
    for i, index in enumerate(sample):
        issue = int(ref["issue"][index])
        packet = lp.prepare(directory, issue)
        coast = station(issue, ref["coast"][index])
        start = perf_counter()
        result = predictor.predict(packet, coast, issue)
        times.append(perf_counter() - start)
        rows = predictor.lookup(result, *lp.weather.SITES["coast"], issue)
        if any("rain_signal" in row or "rain_threshold" in row for row in rows):
            raise ValueError("Joint experiment cannot issue calibrated signals")
        a, b = (radar["pixels"] - lp.radar.ORIGIN).T
        p = []
        for lead in result["leads"]:
            wet = np.asarray(lead["wet_probability"])[b, a, None]
            p.append(
                np.concatenate(
                    [1 - wet, wet * np.asarray(lead["wet_shares"])[b, a]], axis=-1
                )
            )
        actual = np.stack(p, axis=1)
        np.testing.assert_allclose(actual, expected[i], atol=1e-12, rtol=0)
        errors.append(float(np.max(np.abs(actual - expected[i]))))
    print(
        json.dumps(
            {
                "issues": len(times),
                "cells": len(lp.PIXELS),
                "seconds_p50_p95_max": np.percentile(times, [50, 95, 100]).tolist(),
                "max_error": max(errors),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.directory, args.folder)
