"""Train on earlier issues and evaluate location models on identical issue and target keys."""

import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import gps_model as ml
import numpy as np
from gps_metrics import attainable, metrics, mix, paired
from transfer_gps import transfer

MASKS = (
    "all",
    "coast",
    "kfar",
    "dagan",
    "ashdod",
    "hadera",
    "delay",
    "no_airport",
    "no_forecast",
)


def load(folder):
    radar, weather, truth, ref = [
        dict(np.load(folder / (name + ".npz")))
        for name in ("radar", "weather", "truth", "reference")
    ]
    train, y, t = truth["train"], truth["labels"], truth["issue"]
    for cache in (radar, weather, truth, ref):
        np.testing.assert_equal(cache["benchmark"].item(), ml.CONTENT_SHA256)
    if (
        train.dtype != bool
        or train.sum() != 1333
        or len(t) != 1894
        or np.any(np.diff(t) <= 0)
        or t[train].max() + ml.GAP >= t[~train].min()
    ):
        raise ValueError("Wrong or overlapping splits")
    np.testing.assert_array_equal(truth["names"], ["coast", "dagan", "kfar"])
    np.testing.assert_array_equal(truth["pixels"], radar["pixels"][:3])
    np.testing.assert_array_equal(weather["pixels"], radar["pixels"])
    np.testing.assert_array_equal(radar["issue"], t)
    np.testing.assert_array_equal(weather["issue"], t)
    np.testing.assert_array_equal(ref["issue"], t[~train])
    np.testing.assert_array_equal(y[~train, 0, 1:], ref["labels"])
    np.testing.assert_array_equal(y[~train, 0, 0], ref["now"])
    np.testing.assert_allclose(
        1 - radar["probs"][~train, 0, 1:, 0], ref["grid"], atol=1e-6, rtol=0
    )
    return radar, weather, truth, ref


def features(radar, weather, mask):
    if mask in ("no_airport", "no_forecast"):
        w = weather["normal"].copy()
        prefix = "metar_" if mask == "no_airport" else "gfs_"
        w[..., np.char.startswith(weather["names"], prefix)] = 0
    else:
        w = weather[mask]
    return np.concatenate([radar["X"], w], axis=-1)


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + "\n")


def screen(x, y, train, names, eval_y):
    # This exploratory sweep explicitly uses the evaluation panel to compare designs.
    result = {}

    def add(key, p):
        errors = ((p - (eval_y > 0)) ** 2).mean(axis=0)
        result[key] = [*errors.tolist(), float(errors[1:].mean())]

    wet, known = (y[train] > 0).astype(int), y[train] >= 0

    def forecast(z, k, ridge):
        fit = ml.weighted(z[train], wet, known, ridge, k)
        return ml.distribution(fit, z[~train])[..., 1]

    for k in (1, 2, 4, 8):
        group = []
        for key, (fields, ridge) in ml.specifications(names).items():
            if key in (
                "coverage",
                "nearest",
                "distance",
                "upwind",
                "isotropic",
                "no_gfs",
            ):
                continue
            p = forecast(ml.design(x, names, fields), k, ridge)
            add(f"{key}_{k}", p)
            group.append(p)
        add(f"mean_{k}", np.mean(group, axis=0))
    tracks = {
        key: forecast(z, k, 30) for key, z, k, _ in ml.tracks(x, names, sweep=True)
    }
    for name, p in tracks.items():
        add(name, p)
    for k in (1, 2, 3):
        add(
            f"track_mean_{k}",
            np.mean([p for key, p in tracks.items() if key.endswith(str(k))], axis=0),
        )
    for index, early in enumerate(
        [
            ml.EARLY,
            ("allmet2", "detailmet2"),
            ("allmet2", "allraw3", "detailmet2", "detailraw3"),
        ]
    ):
        for fraction in (0, 0.1, 0.2, 0.4):
            add(f"combined_{index}_{fraction}", ml.track_mix(tracks, early, fraction))
    return result


def all_pixels(model, x):
    return ml.predict(model, x.reshape(-1, *x.shape[-2:])).reshape(*x.shape[:-1], 5)


def evaluate(folder, radar, weather, truth, ref, model, cv, x, oof):
    train = truth["train"]
    test = ~train
    labels = truth["labels"]
    y = labels[test, 0]
    t = truth["issue"]
    names = model["names"]
    base = radar["probs"][test]
    release = base[:, 0].copy()
    release[:, 1:] = mix(ref["coast"], release[:, 1:])
    policy = [ref["grid_thresholds"][0], *ref["coast_thresholds"]]
    reports = {
        "release": metrics(y, release, policy),
        "grid": metrics(y, base[:, 0], ref["grid_thresholds"]),
    }
    older = release.copy()
    older[:, 1:] = ref["phase43"]
    reports["phase43_future"] = {k: v for k, v in metrics(y, older).items() if k != "0"}
    candidate = all_pixels(model, x[test])
    target = candidate[:, 0]
    cutoffs = model["thresholds"]
    reports["trajectory"] = metrics(y, target, cutoffs)
    for key, p in ml.occurrence(model, x[test, 0], controls=True).items():
        reports[key + "_grid_intensity"] = metrics(
            y, mix(p, base[:, 0]), cv[key]["thresholds"]
        )
    for key in ("refit", "refit_iso", "refit_motion"):
        reports[key] = metrics(y, mix(x[test, 0, :, names.index(key)], base[:, 0]))
    with np.load(folder / "trees.npz") as archive:
        forest = dict(archive)
    if (
        forest["oof"].shape != oof.shape
        or not np.array_equal(np.isnan(forest["oof"]), np.isnan(oof))
        or not np.all(
            (forest["oof"][np.isfinite(oof)] >= 0)
            & (forest["oof"][np.isfinite(oof)] <= 1)
        )
        or forest["p"].shape != candidate.shape[:-1]
        or not ((forest["p"] >= 0) & (forest["p"] <= 1)).all()
    ):
        raise ValueError("Unpaired or invalid forest forecasts")
    for key, value in (
        ("issue", t[test]),
        ("train_issue", t[train]),
        ("pixels", radar["pixels"]),
        ("benchmark", ml.CONTENT_SHA256),
    ):
        np.testing.assert_array_equal(forest[key], value)
    for fraction in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        combined = (1 - fraction) * oof + fraction * forest["oof"]
        thresholds = []
        for j, column in enumerate(combined.T):
            good = np.isfinite(column) & (labels[train, 0, j] >= 0)
            thresholds.append(
                ml.best_threshold(
                    list(
                        zip(
                            column[good].tolist(),
                            (labels[train, 0, j][good] > 0).tolist(),
                            strict=True,
                        )
                    )
                )
            )
        q = (1 - fraction) * (1 - target[..., 0]) + fraction * forest["p"][:, 0]
        reports[f"tree_{fraction}"] = metrics(y, mix(q, target), thresholds)
    sites = {"grid": base, "trajectory": candidate}
    for fraction in (0.25, 0.5, 0.75):
        for radius in (4, 10, 20):
            blended = transfer(
                candidate, radar["pixels"], ref["coast"], fraction, radius
            )
            sites[f"transfer_{fraction}_{radius}"] = blended
            if radius == 4:
                reports[f"transfer_{fraction}"] = metrics(y, blended[:, 0])
    for fraction in (0.1, 0.2, 0.4):
        pooled = mix(
            (1 - fraction) * (1 - candidate[..., 0]) + fraction * forest["p"], candidate
        )
        for coast in (0.25, 0.5):
            key = f"joint_tree_{fraction}_coast_{coast}"
            sites[key] = transfer(pooled, radar["pixels"], ref["coast"], coast, 10)
            reports[key] = metrics(y, sites[key][:, 0])
    effects = {}
    for mask in MASKS:
        z = features(radar, weather, mask)
        masked = all_pixels(model, z[test])
        sites[mask] = masked
        reports[mask] = metrics(y, masked[:, 0], cutoffs)
        effects[mask] = np.abs(masked[..., 0] - candidate[..., 0]).mean(axis=0).tolist()
        if mask in ("coast", "dagan", "all"):
            refit, _, _ = ml.fit(
                z[train, 0], labels[train, 0], t[train], names, only_tracks=True
            )
            new = all_pixels(refit, z[test])
            sites[mask + "_refit"] = new
            reports[mask + "_refit"] = metrics(y, new[:, 0], refit["thresholds"])
    dagan = {key: metrics(labels[test, 1], p[:, 1]) for key, p in sites.items()}
    for key in ("trajectory", "grid", "release"):
        print(key, reports[key]["future"], flush=True)
    winner = "joint_tree_0.1_coast_0.25"
    results = {
        "paired_joint": paired(
            y, sites[winner][:, 0], release, t[test], truth["storm"][test, 0]
        ),
        "diagnostic_only": {
            key: attainable(y, sites[key][:, 0], reports["release"])
            for key in ("trajectory", "transfer_0.25_10", winner)
        },
        "benchmark": ml.CONTENT_SHA256,
        "target_id": ml.TARGET,
        "model": ml.MODEL,
        "pixels": radar["pixels"].tolist(),
        "cv": cv,
        "coast": reports,
        "dagan_wet_only": dagan,
        "mean_absolute_change": effects,
        "paired": paired(y, target, release, t[test], truth["storm"][test, 0]),
        "sweep": screen(x[:, 0], labels[:, 0], train, names, y),
    }
    np.testing.assert_allclose(
        results["sweep"]["combined_0_0.1"][:4],
        [reports["trajectory"][str(h)]["brier"] for h in ml.LEADS],
        atol=1e-10,
    )
    save_predictions(folder / "joint.csv", t[test], sites[winner][:, 0])
    results["joint_sha256"] = hashlib.sha256(
        (folder / "joint.csv").read_bytes()
    ).hexdigest()
    save_predictions(folder / "predictions.csv", t[test], target)
    results["submission_sha256"] = hashlib.sha256(
        (folder / "predictions.csv").read_bytes()
    ).hexdigest()
    write(folder / "results.json", results)


def save_predictions(path, t, p):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["issue_utc", "lead_min", "p_rain"])
        for issue, row in zip(t, p, strict=True):
            for h, dist in zip(ml.LEADS[1:], row[1:], strict=True):
                writer.writerow(
                    [
                        datetime.fromtimestamp(int(issue), UTC).strftime(
                            "%Y-%m-%dT%H:%M:%SZ"
                        ),
                        h,
                        1 - dist[0],
                    ]
                )


def run(folder):
    radar, weather, truth, ref = load(folder)
    train = truth["train"]
    t = truth["issue"]
    names = [*radar["names"].tolist(), *weather["names"].tolist()]
    x = features(radar, weather, "normal")
    y = truth["labels"]
    model, cv, oof = ml.fit(x[train, 0], y[train, 0], t[train], names)
    write(folder / "model.json", model)
    evaluate(folder, radar, weather, truth, ref, model, cv, x, oof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
