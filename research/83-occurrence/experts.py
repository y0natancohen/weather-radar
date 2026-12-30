"""Rebuild Coast component probabilities from the checked Phase 82 inputs."""

import argparse
import gzip
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RESEARCH / "82-quarter"), str(RESEARCH / "coast-transfer")]
import coast_spatial
import release82
import replay82
from replay82 import archive, predictor
from coast_data import open_history
from replay_station import release
from score import checksum

GRID = archive.grid
TR = GRID.regional.transitions


def extract(job):
    t, paths, station = job
    frames = [archive.decode(p) for p in paths]
    x, y = np.subtract(GRID.live.pixel(*GRID.live.COAST), GRID.live.CENTER) + 31
    capture = {}
    predict = GRID.regional.predict_grid
    design = GRID.regional._design

    def observe_design(frames, fields):
        result = design(frames, fields)
        (_, early, late), _, _ = result
        capture["features"] = np.stack([v[y, x] for v in [early, late]])
        return result

    def observe_grid(frames, fields):
        result = predict(frames, fields)
        _, base, _, context = result
        capture["base"] = [base[h][0][y, x] for h in replay82.FUTURE]
        capture["shares60"] = base[60][1][y, x]
        projected = context[0][:, :, y - 10 : y + 15, x - 10 : x + 15].astype(
            np.float32
        )
        velocity = np.zeros((4, 2), dtype=np.float32)
        if fields is not None:
            velocity[:] = np.column_stack(
                [fields[k][:, y + 2, x + 2] for k in ("vx", "vy")]
            )
        p = coast_spatial.neighborhood(projected)
        capture["pixel"] = p[:, 12, 12]
        capture["smooth"] = np.einsum(
            "hij,hij->h", p, coast_spatial.motion_kernel(velocity[None, 1:])[0]
        )
        capture["velocity"] = velocity
        return result

    # Capture the pre-fusion experts inside the actual serving call, including
    # its grid-sized inference reductions and the private Phase 64 +30 value.
    with (
        patch.object(GRID.regional, "predict_grid", observe_grid),
        patch.object(GRID.regional, "_design", observe_design),
    ):
        grid = GRID.build_grid(datetime.fromtimestamp(t, UTC), frames)
    np.testing.assert_array_equal(predictor.station_cell(grid["grid"]), [x, y])
    fields = np.asarray([r["wet_probability"] for r in grid["leads"]])[
        :, y - 12 : y + 13, x - 12 : x + 13
    ]
    motion = [grid["motion"][str(h)][y][x] for h in predictor.INTERMEDIATE]
    if capture["base"][1] != grid["station_radar_30"]:
        raise ValueError("Wrong +30 expert")
    return dict(issue=t, station=station, fields=fields, motion=motion, **capture)


def components(rows, issues, direct):
    data = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    np.testing.assert_array_equal(data["issue"], issues)
    np.testing.assert_array_equal(data["fields"].shape, (len(issues), 4, 25, 25))
    grid = data["grid"] = data["fields"][:, :, 12, 12]
    regional = data["regional"] = grid[:, 1:].copy()
    regional[:, 1] = data["base"][:, 1]
    station = data["station"]
    wet = np.column_stack(
        [
            grid[:, 0],
            station[:, 0],
            predictor.wet30(station[:, 1], regional[:, 1]),
            predictor.wet60(station[:, 2], regional[:, 2]),
        ]
    )
    rebuilt = np.empty_like(direct)
    rebuilt[:, [0, 3, 6, 12]] = wet
    for i, h in enumerate(predictor.INTERMEDIATE):
        j = np.searchsorted(predictor.LEADS, h)
        a, b = predictor.LEADS[j - 1 : j + 1]
        linear = predictor.blend(wet[:, j - 1], wet[:, j], (h - a) / (b - a))
        rebuilt[:, h // 5] = (linear + data["motion"][:, i]) / 2
    print("Wet maximum absolute difference by lead", abs(rebuilt - direct).max(axis=0))
    np.testing.assert_allclose(rebuilt, direct, rtol=0, atol=1e-7)
    for i, h in enumerate(range(0, 61, 5)):
        cutoff = predictor.POLICY["coast" if h else "grid"]["thresholds"][str(h)]
        np.testing.assert_array_equal(rebuilt[:, i] >= cutoff, direct[:, i] >= cutoff)
    fit = TR.model()
    z = TR.network.standardize(data["features"], fit["mean"], fit["scale"]).reshape(
        len(issues) * 2, -1
    )
    classes = []
    for member in np.asarray(fit["params"]):
        logits = TR.network.forward(
            member, z, len(TR.CLASSES), multiply=TR.feature_product
        )[0]
        classes.append(softmax(logits, axis=1).reshape(len(z) // 2, 2, 4))
    data["neural_classes"] = np.stack(classes, axis=2)
    neural = data["neural_classes"][:, :, :, [1, 3]].sum(axis=-1).mean(axis=2)
    np.testing.assert_allclose(
        TR.blend15(data["base"][:, 0], neural[:, 0]), grid[:, 1], rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(neural[:, 1], grid[:, 3], rtol=0, atol=1e-14)
    return data


def checked_inputs(source, history):
    replay = source / "v83/direct.npz"
    if not (
        checksum(replay)
        == checksum(source / "v83/release/replay.npz")
        == "f41cd3abcdaf653804399076dd41c9990cf06241e1d1b1480abf460e44e263ff"
    ):
        raise ValueError("Conflicting direct replay")
    report, _ = release82.refit(history, replay)
    if report != release82.read(RESEARCH / "82-quarter/cutoffs.json"):
        raise ValueError("Unexpected direct decision evidence")
    motion = release.study.MOTION
    prior = json.loads((motion / "coast.json").read_bytes())
    if (
        checksum(motion / "coast.json.gz") != prior["archive_sha256"]
        or hashlib.sha256(
            gzip.decompress((motion / "predictions.csv.gz").read_bytes())
        ).hexdigest()
        != prior["candidate_sha256"]
    ):
        raise ValueError("Changed Coast expert evidence")
    with np.load(replay) as data:
        return data["issues"], data["direct"]


def station_history(source, ledger, issues):
    import previous_experiments as previous

    bench = previous.Benchmark(source / "v2")
    radar = previous.radar_images(bench, {"coast": previous.lc.SITES["coast"]})
    blend = previous.replay.coast_blend
    binary = previous.replay.coast_binary
    models = binary.load_model(), blend.load_model(), previous.challenger.load_fit()
    anchor, fit, aux = models
    keys = list(fit["experts"])
    out = {
        k: np.full((len(issues), 3), np.nan)
        for k in ("phase43", "phase47", "phase49", "phase51", "active", "missing_aux")
    }
    out["members"] = np.full((len(issues), 3, len(keys)), np.nan)
    out["member_names"] = np.array(keys)
    groups = previous.challenger.auxiliary.GROUPS
    out["aux_names"] = np.array(
        [f"{group}.{name}" for group in groups for name in groups[group]]
    )
    out["aux_absent"] = np.zeros((len(issues), 3, len(out["aux_names"])), dtype=bool)
    out["station_archived_at"] = np.full(len(issues), np.nan)
    forecasts = previous.read_values(bench.verified("incumbent.csv.gz"), "p_rain")
    names = {
        r["issue_utc"]: r["snapshot"]
        for r in previous.csv_rows(bench.verified("eval.csv.gz"))
    }
    receipts = RESEARCH / "coast-benchmark/decisions-20261217"
    packet = receipts / "coast.json.gz"
    if (
        checksum(packet)
        != release82.read(receipts / "coast.json")["archive_sha256"]
    ):
        raise ValueError("Changed historical Phase 51")
    historical = dict(json.loads(gzip.decompress(packet.read_bytes()))["issues"])
    ages = dict(release82.read(RESEARCH / "coast-transfer/decision/availability.json"))
    records = archive.read_ledger(
        ledger, "59f4892e09775cd27818d21ba7cc48100244a4f13c6e6dcf1538cd665ba69854"
    )
    np.testing.assert_array_equal(sorted(map(int, records)), issues[561:])

    def observe(i, h, ref, active, features, subsets):
        j = replay82.FUTURE.index(h)
        out["active"][i, j] = active
        out["phase43"][i, j] = ref
        out["phase47"][i, j] = binary.predict(anchor, h, ref, active, features)[
            "wet_probability"
        ]
        if active:
            scores = blend.expert_predictions(
                fit, blend.prepare_views(anchor["fields"], features, h, subsets)
            )
            out["members"][i, j] = [scores[k] for k in keys]

    def missing(i, features):
        for j, h in enumerate(replay82.FUTURE):
            out["aux_absent"][i, j] = [
                x is None for group in groups for x in features[str(h)][group]
            ]
            out["missing_aux"][i, j] = out["aux_absent"][i, j].sum()

    for i, (stamp, name) in enumerate(sorted(names.items())):
        packet = previous.json_rows(bench.verified(name))
        if (
            packet["issue_utc"] != stamp
            or datetime.fromisoformat(stamp).timestamp() != issues[i]
        ):
            raise ValueError("Benchmark station keys differ")
        with (
            patch.object(blend, "predict", wraps=blend.predict) as pred,
            patch.object(
                previous.challenger, "forecast", wraps=previous.challenger.forecast
            ) as weather,
        ):
            result = previous.forecast(packet, radar, models)
        missing(i, weather.call_args.args[0]["features"])
        for call in pred.call_args_list:
            observe(i, *call.args[2:])
        for j, h in enumerate(replay82.FUTURE):
            out["phase49"][i, j] = result[str(h)]["phase49_learned"]
            out["phase51"][i, j] = result[str(h)]["champion"]
            if forecasts[stamp, h] != out["phase51"][i, j]:
                raise ValueError("Changed historical Phase 51 output")
    for i, t in enumerate(issues[561:].tolist(), 561):
        record = records[str(t)]
        if t in historical:
            if ages[t] != 10 or record["model"] != previous.challenger.MODEL:
                raise ValueError("Unexpected station radar sequence")
            out["phase51"][i] = historical[t]
        else:
            if record["model"] != coast_spatial.MODEL:
                raise ValueError("Unexpected station model")
            out["phase51"][i] = record["motion"]["phase51_probabilities"]
        meta = record["phase51"]
        if (
            meta["fit_sha256"] != previous.challenger.FIT_SHA256
            or meta["input_as_of"] != t
            or any(item["received"] > t for item in meta["input_revisions"])
            or record["issue_time"] != t
        ):
            raise ValueError("Unexpected station metadata")
        out["station_archived_at"][i] = record["archived_at"]
        missing(i, meta["packet"]["features"])
        corrected = previous.challenger.forecast(
            meta["packet"], meta["active"], aux, full_strength=True
        )
        for j, h in enumerate(replay82.FUTURE):
            lead = record["leads"][j]
            request = lead["request"]
            if (
                request["lead_minutes"] != h
                or request["active"] != meta["active"][str(h)]
            ):
                raise ValueError("Unexpected station request")
            observe(
                i,
                h,
                request["reference_wet_probability"],
                request["active"],
                request["features"],
                request["subsets"],
            )
            p = blend.predict(fit, anchor, **request)["wet_probability"]
            out["phase49"][i, j] = p
            np.testing.assert_allclose(
                p, meta["packet"]["champion"]["probability"][str(h)], rtol=0, atol=1e-12
            )
            if t in historical and lead["wet_probability"] != historical[t][j]:
                raise ValueError("Inconsistent Phase 51 archives")
            np.testing.assert_allclose(
                corrected[str(h)], out["phase51"][i, j], rtol=0, atol=1e-12
            )
    for key in ("phase43", "phase47", "phase49", "phase51", "active", "missing_aux"):
        if not np.isfinite(out[key]).all():
            raise ValueError(f"Incomplete {key}")
    return out


def verify_motion(data):
    phase51 = data["phase51"]
    delta = data["smooth"] - data["pixel"]
    adjusted = phase51 * np.exp(delta)
    wet = adjusted / (1 - phase51 + adjusted)
    wet[:, 0] = 0.75 * phase51[:, 0] + 0.25 * data["smooth"][:, 0]
    print("Maximum station motion error", abs(wet - data["station"]).max(axis=0))
    data["station_reprojected"] = wet
    np.testing.assert_allclose(wet, data["station"], rtol=0, atol=5e-6)
    regional = data["regional"]
    cutoff = [predictor.POLICY["coast"]["thresholds"][str(h)] for h in replay82.FUTURE]

    def fused(p):
        return np.column_stack(
            [
                p[:, 0],
                predictor.wet30(p[:, 1], regional[:, 1]),
                predictor.wet60(p[:, 2], regional[:, 2]),
            ]
        )

    np.testing.assert_array_equal(
        fused(wet) >= cutoff, fused(data["station"]) >= cutoff
    )


def regional_shares(data, source):
    station = data["station"][:, 2, None] * predictor.CHAMPION.station_shares[60]
    regional = data["regional"][:, 2, None] * data["shares60"]
    mixed = predictor.blend(station, regional, predictor.REGIONAL_WEIGHT_60)
    with np.load(source / "v83/direct.npz") as d:
        np.testing.assert_allclose(mixed, d["v7"][:, 12, 1:], rtol=0, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    source = args.source
    issues, direct = checked_inputs(source, args.history)
    with open_history(args.history) as bank, ProcessPoolExecutor(
        6, initializer=GRID.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        tasks = replay82.jobs(bank, issues)
        rows = []
        for i, row in enumerate(pool.map(extract, tasks, chunksize=4)):
            rows.append(row)
            if i % 100 == 0:
                print("Replayed", i + 1, flush=True)
    data = components(rows, issues, direct)
    data.update(station_history(source, args.ledger, issues))
    verify_motion(data)
    regional_shares(data, source)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **data)


if __name__ == "__main__":
    main()
