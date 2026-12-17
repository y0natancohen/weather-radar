"""Exercise a single research predictor on a verified, preloaded issue."""

import argparse
import csv
import gzip
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import gps_model
import numpy as np
import radar_gps as radar
import weather_gps as weather
from geometry import OVERLAY, radar_cell
from predictor import (
    CONFIG,
    LEADS,
    ChampionPredictor,
    check_clock,
    probability,
    unique_keys,
    validate_snapshot,
)

WIDTH = radar.WIDTH
X0, Y0 = radar.ORIGIN.tolist()
BOUNDS = dict(OVERLAY, x0=X0, y0=Y0, width=WIDTH, height=WIDTH)
PIXELS = np.indices((WIDTH, WIDTH))[::-1].reshape(2, -1).T + radar.ORIGIN


def compile_leads(p, issue):
    p = np.asarray(p)
    if (
        p.shape != (len(PIXELS), 4, 5)
        or p.dtype.kind != "f"
        or not ((p >= 0) & (p <= 1)).all()
        or not np.allclose(p.sum(axis=-1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected normalized five-class probabilities per cell and horizon")
    wet = p[..., 1:].sum(axis=-1)
    if (wet <= 0).any():
        raise ValueError("Missing conditional wet intensity distribution")
    shares = p[..., 1:] / wet[..., None]
    return [
        {
            "minutes": h,
            "target_time": issue + 60 * h,
            "experimental": h != 15,
            "wet_probability": (1 - p[:, j, 0]).reshape(WIDTH, WIDTH).tolist(),
            "wet_shares": shares[:, j].reshape(WIDTH, WIDTH, 4).tolist(),
        }
        for j, h in enumerate(LEADS)
    ]


class LocationPredictor(ChampionPredictor):
    def __init__(self, model):
        if (
            model["model"] != gps_model.MODEL
            or model["names"] != [*radar.NAMES, *weather.NAMES]
            or model["benchmark"] != radar.CONTENT_SHA256
            or model["target_id"] != gps_model.TARGET
            or model["model"] in (CONFIG["model"], CONFIG["grid"], CONFIG["coast"])
            or not isinstance(model["thresholds"], list)
            or len(model["thresholds"]) != len(LEADS)
            or not all(probability(t) for t in model["thresholds"])
        ):
            raise ValueError("Expected distinct candidate ID and four fitted thresholds")
        self.model = deepcopy(model)
        radar.parameters()

    def predict(self, grid, coast, now):
        """grid holds issue_time, published_at, frozen snapshot and decoded frames by image name.

        All cells use the same candidate. The Coast expert argument has no role in this fit.
        """
        issue = check_clock(grid)
        if type(now) is not int or not grid["published_at"] <= now < issue + 300:
            raise ValueError("Prepared inputs outside publication window")
        packet = grid["snapshot"]
        radar.check_times(packet, issue)
        frames = [grid["frames"][name] for name in packet["radar"]]
        radar_x, _, motion = radar.extract(frames, PIXELS)
        aux = weather.extract(packet, PIXELS, motion)
        p = gps_model.predict(self.model, np.concatenate([radar_x, aux], axis=-1))
        result = {
            "version": 1,
            "model": self.model["model"],
            "issue_time": issue,
            "scan_time": issue - 600,
            "generated_at": now,
            "published_at": now,
            "grid": BOUNDS.copy(),
            "coast_cell": None,
            "leads": compile_leads(p, issue),
        }
        validate_snapshot(result, self.model)
        return result

    def lookup(self, result, latitude, longitude, now):
        """Read one location using this candidate's cutoffs. Omit signals for stale issues."""
        validate_snapshot(result, self.model)
        if (
            result["grid"] != BOUNDS
            or result["coast_cell"] is not None
            or type(now) is not int
            or not result["published_at"] <= now < result["issue_time"] + 1800
        ):
            raise ValueError("Wrong grid, unpublished or expired forecast")
        cell = radar_cell(latitude, longitude)
        if cell is None or not (X0 <= cell[0] < X0 + WIDTH and Y0 <= cell[1] < Y0 + WIDTH):
            raise ValueError("Location outside forecast coverage")
        x, y = cell[0] - X0, cell[1] - Y0
        rows = []
        for row, cutoff in zip(result["leads"], self.model["thresholds"], strict=True):
            q = row["wet_probability"][y][x]
            if len(row["wet_shares"]) != WIDTH:
                raise ValueError("Expected local intensity distributions")
            shares = row["wet_shares"][y][x]
            entry = {
                "lead_minutes": row["minutes"],
                "probabilities": [1 - q] + [q * s for s in shares],
            }
            if now - result["issue_time"] <= 360:
                entry.update(rain_threshold=cutoff, rain_signal=q >= cutoff)
            rows.append(entry)
        return rows


def prepare(directory, issue):
    bench = radar.Benchmark(directory)
    with gzip.open(bench.verified("eval.csv.gz"), "rt") as stream:
        names = {
            r["snapshot"] for r in csv.DictReader(stream) if radar.epoch(r["issue_utc"]) == issue
        }
    if len(names) != 1:
        raise ValueError("Expected one evaluation snapshot for this issue")
    with gzip.open(bench.verified(names.pop())) as stream:
        packet = json.load(stream)
    radar.check_times(packet, issue)
    frames = {k: radar.frame(bench.verified(k)) for k in packet["radar"]}
    return {"issue_time": issue, "published_at": issue, "snapshot": packet, "frames": frames}


def smoke(directory, cache, stamp):
    issue = radar.epoch(stamp)
    model = json.loads((cache / "model.json").read_bytes(), object_pairs_hook=unique_keys)
    candidate = LocationPredictor(model)
    inputs = prepare(directory, issue)
    start = perf_counter()
    result = candidate.predict(inputs, None, issue)
    seconds = perf_counter() - start
    with np.load(cache / "radar.npz") as data:
        if (
            data["benchmark"].item() != radar.CONTENT_SHA256
            or tuple(data["names"]) != radar.NAMES
            or not np.array_equal(data["pixels"], radar.PIXELS)
        ):
            raise ValueError("Wrong radar cache")
        (idx,) = np.flatnonzero(data["issue"] == issue)
        aux = weather.extract(inputs["snapshot"], data["pixels"], data["motion"][idx])
        reference = gps_model.predict(model, np.concatenate([data["X"][idx], aux], axis=-1))
    values = []
    for x, y in radar.PIXELS:
        rows = []
        for lead in result["leads"]:
            q = lead["wet_probability"][y - Y0][x - X0]
            shares = lead["wet_shares"][y - Y0][x - X0]
            rows.append([1 - q] + [q * s for s in shares])
        values.append(rows)
    np.testing.assert_allclose(values, reference, rtol=0, atol=1e-12)
    for i, name in enumerate(("coast", "dagan", "kfar")):
        read = candidate.lookup(result, *weather.SITES[name], issue)
        np.testing.assert_allclose(
            [r["probabilities"] for r in read], reference[i], rtol=0, atol=1e-12
        )
    return {
        "model": model["model"],
        "issue": stamp,
        "cells": len(PIXELS),
        "seconds": seconds,
        "site_max_error": float(np.max(np.abs(values - reference))),
        "distinct_now": len(np.unique(result["leads"][0]["wet_probability"])),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--issue", default="2026-12-03T18:35:00Z")
    args = cli.parse_args()
    print(json.dumps(smoke(args.directory, args.cache, args.issue)))
