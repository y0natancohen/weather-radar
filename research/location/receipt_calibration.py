"""Fit issue-time decision cutoffs and compare GPS candidates on matched Coast issues."""

import argparse
import gzip
import hashlib
import itertools
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import gps_model as ml
import gps_study
import numpy as np
import radar_gps
import trees
import weather_gps
from decisions import evaluate
from gps_metrics import metrics, mix
from optional_sources import observed_cavok
from binary_replay import prepare
from rain_target import observed
from replay_scans import COAST
from scipy.optimize import minimize
from scipy.special import expit, logit
from score import checksum
from transfer_gps import transfer

LEADS = ml.LEADS
HERE = Path(__file__).resolve().parent


def read(path):
    with gzip.open(path) as stream:
        return json.load(stream)


def utc(stamp):
    return datetime.fromtimestamp(int(stamp), UTC).isoformat()


def revisions(rows, times):
    index = 0
    sources = {name: {} for name in ("coast_minute", "station", "metar", "gfs")}
    if any(a[3] > b[3] for a, b in itertools.pairwise(rows)):
        raise ValueError("Native revisions out of receipt order")
    for t in times:
        while index < len(rows) and rows[index][3] <= t:
            src, key, stamp, receipt, value = rows[index]
            if not isinstance(stamp, int) or not isinstance(receipt, int):
                raise TypeError("Invalid revision time")
            if src == "station" and (
                value["sid"] != key
                or weather_gps._ims_minute(value["date_for_sort"]) * 60 != stamp
            ):
                raise ValueError("Wrong station or clock")
            sources[src][key, stamp] = value
            index += 1
        yield sources


def airport(source, t):
    for stamp in range(t - 1200, t - 7201, -60):
        if ("LLBG", stamp) not in source:
            continue
        report = source["LLBG", stamp]
        receipt = datetime.fromisoformat(report["provider_receipt"])
        if receipt.utcoffset() is None or receipt.timestamp() > t:
            raise ValueError("Invalid provider receipt")
        rain = report["rain"]
        if rain is None:
            if not observed_cavok(report["raw"]):
                continue
            rain = 0
        values = [report["relh"], report["vsby"], report["sknt"], rain]
        if None not in values:
            return values, utc(stamp)
    return None, None


def packet(sources, t):
    at, stamp = airport(sources["metar"], t)
    station = [
        v for (_, s), v in sources["station"].items() if t - 265 * 60 <= s <= t - 1800
    ]
    rain = sources["coast_minute"]
    data = {
        "issue_utc": utc(t),
        "station_records": station,
        "airport": at,
        "airport_observed_utc": stamp,
        "gfs": None,
    }
    for age in range(20, 51):
        keys = [("299", t - offset * 60) for offset in range(age + 59, age - 1, -1)]
        if all(key in rain for key in keys):
            data.update(coast_mm=[rain[k] for k in keys], coast_age=age)
            return data, age
    return data, None


def four_field_weather(data, sources, t, motion, exclude):
    pixels = np.asarray(radar_gps.PIXELS[:1])
    minute = t // 60
    stations = weather_gps._gauges(
        data, minute, pixels, motion[None], exclude, 0, age_limit=75
    )[0]
    airport = np.broadcast_to(
        weather_gps._airport(data, minute), (4, len(weather_gps.METAR))
    )
    rows = []
    for h in LEADS:
        valid = (minute + max(h, 15)) // 60 * 3600
        points = []
        for site in ("onshore", "offshore"):
            entry = sources["gfs"][site, valid]
            if entry["model"] != "gfs_seamless" or entry["previous_day"] != 1:
                raise ValueError("Unexpected forecast product")
            points.append(
                [
                    entry["fields"][key]
                    for key in (
                        "precipitation",
                        "relative_humidity_2m",
                        "wind_speed_10m",
                        "cape",
                    )
                ]
            )
        on, off = weather_gps._values(points, (2, 4), [np.inf, 100, np.inf, np.inf])
        longitude = (
            weather_gps.WEST
            + (pixels[0, 0] + 0.5)
            * (weather_gps.EAST - weather_gps.WEST)
            / weather_gps.IMAGE_SIZE
        )
        weight = np.clip((longitude - 34.40) / (34.78 - 34.40), 0, 1)
        # Cloud is permanently masked in both training and replay for this separate fit.
        rows.append(
            [*(off + weight * (on - off)), 0, off[0], valid // 60 - minute - h, 1]
        )
    return np.concatenate([stations, airport, rows], axis=-1)


def live(folder, schedule, strict):
    native = gzip.decompress((folder / "native.json.gz").read_bytes())
    if (
        hashlib.sha256(native).hexdigest()
        != "421f23200f20c49ff2fdf90f8f359c2460b650c98f30c8d58d4e3d816ce88a60"
    ):
        raise ValueError("Native weather input differs from the registered replay")
    rows = json.loads(native)
    gfs = [v for src, _, _, _, v in rows if src == "gfs"]
    if not gfs or any(v["fields"]["cloud_cover_low"] is not None for v in gfs):
        raise ValueError("Expected the frozen low-cloud outage")
    with np.load(folder / "extended.npz") as src:
        keep = src["extra"] == 0 if strict else np.ones(len(src["issue"]), dtype=bool)
        scans = {k: src[k][keep] for k in src.files if k != "names"}
        scans["names"] = src["names"]
        t = scans["issue"]
        np.testing.assert_array_equal(scans["names"], radar_gps.NAMES)
        if np.any(scans["received"] > t[:, None]) or np.any(np.diff(t) <= 0):
            raise ValueError("Unordered or late radar inputs")
        weather = []
        partial = []
        counts = Counter()
        for issue, sources, motion in zip(
            t.tolist(), revisions(rows, t), scans["motion"], strict=True
        ):
            data, age = packet(sources, issue)
            aux = weather_gps.extract(
                data,
                radar_gps.PIXELS[:1],
                motion[None],
                exclude="coast" if age is None else None,
            )[0]
            weather.append(aux)
            alt = four_field_weather(
                data, sources, issue, motion, "coast" if age is None else None
            )
            partial.append(alt)
            counts["relaxed_all_stations"] += int(
                alt[0, weather_gps.NAMES.index("gauge_coverage")] == 1
            )
            counts["no_coast" if age is None else f"coast_age_{age}"] += 1
            counts["missing_airport"] += int(data["airport"] is None)
            counts["missing_gfs"] += 1
            counts["all_stations"] += int(
                aux[0, weather_gps.NAMES.index("gauge_coverage")] == 1
            )
        x = np.concatenate([scans["x"], weather], axis=-1)
        grid = scans["p"]
    by_issue = dict(schedule["issues"])
    if not np.isin(scans["extra"], np.arange(4)).all() or len(t) != (
        569 if strict else 1158
    ):
        raise ValueError("Unrecognized radar panel")
    coast = np.array([by_issue[int(stamp)] for stamp in t])
    if strict:
        frozen = {
            int(minute) * 60: p
            for minute, p in np.loadtxt(
                HERE.parent / "coast-transfer/now_predictions.csv.gz", delimiter=","
            )
        }
        overlaps = [
            abs(frozen[i] - (1 - q[0, 0]))
            for i, q in zip(t, grid, strict=True)
            if i in frozen
        ]
        if len(overlaps) != 568 or max(overlaps) > 1e-12:
            raise ValueError("Now controls differ from publication replay")
    counts.update(
        {f"radar_age_{10 + 5 * k}": int((scans["extra"] == k).sum()) for k in range(4)}
    )
    return (
        t,
        x,
        grid,
        coast,
        dict(counts),
        np.concatenate([scans["x"], partial], axis=-1),
    )


def candidates(model, x, tree, grid, coast):
    p = ml.predict(model, x)
    incumbent = grid.copy()
    incumbent[:, 1:] = mix(coast, grid[:, 1:])
    pooled = mix(0.9 * (1 - p[..., 0]) + 0.1 * tree, p)
    joint = transfer(pooled[:, None], np.array(radar_gps.PIXELS[:1]), coast, 0.25, 10)[
        :, 0
    ]
    return {"release": incumbent, "trajectory": p, "standalone": pooled, "joint": joint}


def probability_fit(p, y):
    if p.shape != y.shape or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Unpaired probabilities")
    known = y >= 0
    wet = y[known] > 0
    if not wet.any() or wet.all():
        raise ValueError("Both wet and dry labels required")
    z = logit(np.clip(p[known], 1e-8, 1 - 1e-8))

    def objective(weights):
        slope, offset = weights
        scores = z * slope + offset
        # Shrink towards the original probabilities with few storms in the fit block.
        return np.sum(np.logaddexp(0, scores) - scores * wet) + 5 * (
            (slope - 1) ** 2 + offset**2
        )

    result = minimize(
        objective, [1, 0], method="L-BFGS-B", bounds=[(0.05, 10), (-10, 10)]
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def rescale(p, y, fit, hold):
    if np.any(fit & hold):
        raise ValueError("Calibration overlaps holdout")
    out = {}
    q = p[:, 1:]
    for mode, groups in (("shared", [slice(None)]), ("per_lead", range(3))):
        adjusted = q.copy()
        coefficients = []
        for group in groups:
            slope, offset = probability_fit(q[fit, group], y[fit, 1:][:, group])
            coefficients.append([float(slope), float(offset)])
            adjusted[:, group] = expit(
                logit(np.clip(q[:, group], 1e-8, 1 - 1e-8)) * slope + offset
            )
        losses = []
        for j in range(3):
            keep = hold & (y[:, j + 1] >= 0)
            if not keep.any():
                raise ValueError("No complete holdout targets")
            losses.append(
                float(np.mean((adjusted[keep, j] - (y[keep, j + 1] > 0)) ** 2))
            )
        out[mode] = {
            "coefficients": coefficients,
            "by_lead": losses,
            "brier": float(np.mean(losses)),
        }
    return out


def neutral_inputs(train, x, names):
    # Sensitivity check for groups that are always present during fitting.
    out = x.copy()
    center = train.mean(axis=0)
    for prefix, flag in (
        ("gfs_", "gfs_available"),
        ("metar_", "metar_available"),
        ("gauge_", "gauge_coverage"),
        ("gauge_humidity", "gauge_humidity_available"),
        ("gauge_wind", "gauge_wind_available"),
    ):
        missing = x[..., names.index(flag)] == 0
        for j, name in enumerate(names):
            if name.startswith(prefix) and not name.endswith(
                ("_coverage", "_available")
            ):
                out[..., j] = np.where(missing, center[:, j], out[..., j])
    return out


def calibrate(directory, gps, folder, strict):
    output = folder / ("strict" if strict else "extended")
    output.mkdir(exist_ok=True)
    decision = json.loads(COAST.with_name("coast.json").read_bytes())
    if checksum(COAST) != decision["archive_sha256"]:
        raise ValueError("Coast reference archive changed")
    schedule = read(COAST)
    published = json.loads((HERE / "results.json").read_bytes())
    radar, weather, truth, ref = gps_study.load(gps)
    model = json.loads((gps / "model.json").read_bytes())
    train = truth["train"]
    x = gps_study.features(radar, weather, "normal")[:, 0]
    fit = trees.fit(
        "forest", trees.design(x[train], model["names"]), truth["labels"][train, 0]
    )
    forecast = trees.predict(fit, trees.design(x[~train], model["names"]))
    old = candidates(
        model, x[~train], forecast, radar["probs"][~train, 0], ref["coast"]
    )
    t, z, grid, coast, coverage, partial = live(folder, schedule, strict)
    new = candidates(
        model, z, trees.predict(fit, trees.design(z, model["names"])), grid, coast
    )
    for dest, features in ((old, x[~train]), (new, z)):
        centered = neutral_inputs(x[train], features, model["names"])
        probs = ml.predict(model, centered)
        tree = trees.predict(fit, trees.design(centered, model["names"]))
        dest["neutral"] = mix(0.9 * (1 - probs[..., 0]) + 0.1 * tree, probs)
    masked = x.copy()
    masked[..., model["names"].index("gfs_cloud")] = 0
    four, _, _ = ml.fit(
        masked[train],
        truth["labels"][train, 0],
        truth["issue"][train],
        model["names"],
        only_tracks=True,
    )
    forest = trees.fit(
        "forest", trees.design(masked[train], model["names"]), truth["labels"][train, 0]
    )
    for panel, features in ((old, masked[~train]), (new, partial)):
        probs = ml.predict(four, features)
        tree = trees.predict(forest, trees.design(features, model["names"]))
        panel["four_fields"] = mix(0.9 * (1 - probs[..., 0]) + 0.1 * tree, probs)
    gauge = dict(schedule["minutes"])

    def label(stamp):
        value = observed(gauge, int(stamp), unit=60)
        return -1 if value is None else value

    y = np.array([[label(stamp + 60 * h) for h in LEADS] for stamp in t])
    split = schedule["holdout_start"]
    release = [ref["grid_thresholds"][0], *ref["coast_thresholds"]]
    result = {
        "coverage": coverage,
        "scheduled": len(schedule["issues"]),
        "paired": len(t),
        "holdout_issues": int((t >= split).sum()),
        "holdout_start": utc(split),
        "input_counts": {
            "native": len(read(folder / "native.json.gz")),
            "exact": int(coverage["radar_age_10"]),
        },
        "coast_archive_sha256": checksum(COAST),
        "grid_control": {
            "historical": metrics(
                truth["labels"][~train, 0], radar["probs"][~train, 0]
            ),
            "holdout": metrics(y[t >= split], grid[t >= split]),
            "receipt_replay": metrics(y, grid),
        },
        "models": {},
    }
    for name, dist in new.items():
        submission = output / (name + ".csv")
        gps_study.save_predictions(submission, truth["issue"][~train], old[name])
        if name in ("trajectory", "joint"):
            key = "predictions.csv" if name == "trajectory" else "joint.csv"
            expected = published[
                "joint_sha256" if name == "joint" else "submission_sha256"
            ]
            if (
                checksum(submission) != checksum(gps / key)
                or checksum(submission) != expected
            ):
                raise ValueError("Cannot reproduce the submitted " + name + " forecast")
        if name == "release":
            np.testing.assert_allclose(
                1 - old[name][:, 1:, 0], ref["coast"], rtol=0, atol=1e-15
            )
        archive = {
            "model": f"gps_receipt_{name}_{output.name}_v1",
            "benchmark_sha256": checksum(submission),
            "target_id": ml.TARGET,
            "holdout_start": split,
            "minutes": schedule["minutes"],
            "leads": list(LEADS),
            "issues": [
                [int(ts), (1 - row[:, 0]).tolist()]
                for ts, row in zip(t, dist, strict=True)
            ],
        }
        earliest = int(truth["issue"].max()) + 62 * 60 + 1
        decisions = evaluate(archive, LEADS, earliest)
        future = dict(
            archive,
            leads=list(LEADS[1:]),
            issues=[[s, p[1:]] for s, p in archive["issues"]],
        )
        path = output / (name + ".json.gz")
        path.write_bytes(
            gzip.compress(json.dumps(future, allow_nan=False).encode(), mtime=0)
        )
        review = prepare(directory, path, submission)
        if review["status"] == "pending_approval" and any(
            review["decisions"]["leads"][str(h)] != decisions["leads"][str(h)]
            for h in LEADS[1:]
        ):
            raise ValueError(
                "Decision pipeline disagrees with inclusive four-lead calibration"
            )
        thresholds = [decisions["leads"][str(h)]["release_threshold"] for h in LEADS]
        diagnostic = [decisions["leads"][str(h)]["threshold"] for h in LEADS]
        hold = t >= split
        result["models"][name] = {
            "decisions": decisions,
            "probability_calibration": rescale(
                1 - dist[..., 0], y, t + 62 * 60 < split - 21600, hold
            ),
            "submission": checksum(submission),
            "status": review["status"],
            "historical": metrics(
                truth["labels"][~train, 0],
                old[name],
                release if name == "release" else thresholds,
            ),
            "receipt_replay": metrics(y, dist, thresholds),
            "current_policy": metrics(y, dist, release) if name == "release" else None,
            "holdout_current": metrics(y[hold], dist[hold], release)
            if name == "release"
            else None,
            "holdout": metrics(y[hold], dist[hold], diagnostic),
            "fit": metrics(
                y[t + 62 * 60 < split - 21600],
                dist[t + 62 * 60 < split - 21600],
                diagnostic,
            ),
        }
        for h in LEADS:
            holdout = result["models"][name]["holdout"][str(h)]
            for count, value in decisions["leads"][str(h)]["holdout"].items():
                if holdout[count] != value:
                    raise ValueError(
                        "Paired holdout scores differ from decision pipeline"
                    )
        gps_study.write(output / (name + "-decision.json"), review)
    gps_study.write(output / "calibration.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("gps", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for strict in (True, False):
        calibrate(args.directory, args.gps, args.folder, strict)
