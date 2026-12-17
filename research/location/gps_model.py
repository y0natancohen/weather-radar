"""Pooled location models. Only train-window fits enter the features or stack."""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coast-benchmark"))
from decisions import best_threshold
from score import CONTENT_SHA256, TARGET

LEADS = (0, 15, 30, 60)
MODEL = "gps_multisource_trajectory_v1"
STARTS = ("2025-01-06", "2025-02-03", "2025-04-01", "2025-12-20")
GAP = 86400 + 62 * 60
POINT = ("growth", "rank", "persistence", "latest_rank", "rank_trend", "live", "peak")
ISOTROPIC = (*POINT, "growth_iso", "speed")
MOTION = (*ISOTROPIC, "growth_motion", "rank_motion", "vx", "vy")
RAIN = ("gauge_nearest", "gauge_local", "gauge_upwind", "gauge_wet", "gauge_trend")
STACK = (
    "point",
    "isotropic",
    "motion",
    "rain",
    "stations",
    "gfs",
    "metar",
    "full",
    "smooth",
    "flex",
)


def check_names(names):
    from radar_gps import NAMES as radar_fields
    from weather_gps import NAMES as weather_fields

    if tuple(names) != (*radar_fields, *weather_fields):
        raise ValueError("Wrong feature order")


def specifications(names):
    gauges, metar, gfs = [
        tuple(n for n in names if n.startswith(prefix))
        for prefix in ("gauge_", "metar_", "gfs_")
    ]
    full = MOTION + gauges + metar + gfs
    return {
        "coverage": (("growth",), 10),
        "point": (POINT, 10),
        "isotropic": (ISOTROPIC, 10),
        "motion": (MOTION, 10),
        "nearest": (MOTION + RAIN[:1], 10),
        "distance": (MOTION + RAIN[:2], 10),
        "upwind": (MOTION + RAIN[:3], 10),
        "rain": (MOTION + RAIN, 10),
        "stations": (MOTION + gauges, 10),
        "gfs": (MOTION + gfs, 10),
        "metar": (MOTION + metar, 10),
        "no_gauge": (MOTION + metar + gfs, 10),
        "no_gfs": (MOTION + gauges + metar, 10),
        "no_metar": (MOTION + gauges + gfs, 10),
        "full": (full, 10),
        "smooth": (full, 100),
        "flex": (full, 1),
    }


def design(x, names, fields):
    a = x[..., [names.index(n) for n in fields]]
    # A weak echo over many nearby pixels can carry information even at low coverage.
    curved = np.sqrt(
        a[..., [j for j, n in enumerate(fields) if n.startswith("growth")]]
    )
    lead = np.broadcast_to(np.eye(4), (*a.shape[:-1], 4))
    return np.concatenate([a, curved, lead, lead * curved[..., :1]], axis=-1)


def solve(x, y, classes, ridge):
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    x = np.clip((x - center) / scale, -6, 6)
    x[:, x.std(axis=0) < 1e-8] = 0
    x = np.column_stack([np.ones(len(x)), x])
    one_hot = np.eye(classes)[y]

    def loss(flat):
        weights = flat.reshape(x.shape[1], classes)
        logits = x @ weights
        log_p = logits - logsumexp(logits, axis=1, keepdims=True)
        # A weak prior on class intercepts keeps rare wet classes finite.
        penalty = ridge * weights
        penalty[0] = 0.01 * weights[0]
        cost = -(log_p * one_hot).sum() + 0.5 * (weights * penalty).sum()
        gradient = x.T @ (np.exp(log_p) - one_hot) + penalty
        return cost, gradient.ravel()

    fit = minimize(
        loss,
        np.zeros(x.shape[1] * classes),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-10},
    )
    if not fit.success:
        raise RuntimeError(f"Expert fit failed: {fit.message}")
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "weights": fit.x.reshape(x.shape[1], classes).tolist(),
    }


def distribution(fit, x, classes=2):
    center, scale, weights = (
        np.asarray(fit[k]) for k in ("center", "scale", "weights")
    )
    if (
        center.shape != x.shape[-1:]
        or scale.shape != center.shape
        or weights.shape != (len(center) + 1, classes)
        or (scale <= 0).any()
        or not all(np.isfinite(a).all() for a in (center, scale, weights))
    ):
        raise ValueError("Malformed expert coefficients")
    z = np.clip((x - center) / scale, -6, 6)
    return softmax(z @ weights[1:] + weights[0], axis=-1)


def convex(p, label):
    if not np.isfinite(p).all() or not len(label):
        raise ValueError("Missing stack predictions")
    delta = p - label[:, None]
    gram = delta.T @ delta / len(label)
    k = p.shape[-1]
    # Keep at least 10% equal mix to limit overconfidence from a few storm days.
    result = minimize(
        lambda w: (w @ gram @ w, 2 * gram @ w),
        np.ones(k) / k,
        jac=True,
        method="SLSQP",
        bounds=[(0.1 / k, 1)] * k,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"Stack fit failed: {result.message}")
    return result.x


def folds(issues):
    starts = [
        int(datetime.fromisoformat(date + "T00:00:00Z").timestamp()) for date in STARTS
    ]
    for start, stop in zip(starts, [*starts[1:], issues.max() + 1], strict=True):
        train = issues < start - GAP
        test = (issues >= start) & (issues < stop)
        if not train.any() or not test.any():
            raise ValueError("Empty chronological fold")
        yield train, test


AREA = ("growth_motion", "rank_motion", "growth_iso")
DETAIL = (*AREA[:2], "growth", "rank", "persistence")
ALL = (*AREA, "rank", "growth", "peak", "persistence")
TRACKS = {"motion": AREA[:2], "area": AREA, "detail": DETAIL, "all": ALL}
AIR = ("metar_rain", "metar_humidity", "metar_visibility")
EARLY = ("allmet2", "allraw2", "detailmet2", "detailraw2")
LATE = ("allmet3", "detailmet3", "motionmet3", "areamet3")
WEATHER = ("allfull2", "detailwx2", "allgfs2", "motionrain2")
MEMBERS = (*EARLY, *LATE, *WEATHER)


def trajectory(x, names, fields, weather):
    # All four projections are issued together. No observed future frame enters this track.
    u = x[..., [names.index(f) for f in fields]]
    return np.concatenate(
        [
            u,
            np.sqrt(u),
            np.broadcast_to(u.mean(axis=1, keepdims=True), u.shape),
            np.broadcast_to(u.max(axis=1, keepdims=True), u.shape),
            np.broadcast_to(u[:, 0:1], u.shape),
            np.broadcast_to(np.eye(4), (len(u), 4, 4)),
            x[..., [names.index(f) for f in weather]],
        ],
        axis=-1,
    )


def tracks(x, names, *, sweep=False):
    groups = {
        "raw": (),
        "rain": RAIN,
        "met": AIR,
        "wx": ("gfs_rain", "gfs_offshore_rain", "gfs_humidity", *AIR, *RAIN),
        "full": tuple(n for n in names if n.startswith(("gauge_", "metar_", "gfs_"))),
        "gfs": tuple(n for n in names if n.startswith("gfs_")),
    }
    for group, fields in TRACKS.items():
        for source, weather in groups.items():
            for k in (1, 2, 3):
                key = group + source + str(k)
                if sweep or key in MEMBERS:
                    yield key, trajectory(x, names, fields, weather), k, weather


def track_mix(probs, early=EARLY, fraction=0.1):
    def mean(keys):
        return np.mean([probs[n] for n in keys], axis=0)

    main = mean(early)
    main[:, -1] = mean(LATE)[:, -1]
    return (1 - fraction) * main + fraction * mean(WEATHER)


def weighted(features, wet, rows, ridge, multiple):
    idx = np.repeat(np.arange(rows.sum()), np.where(wet[rows] > 0, multiple, 1))
    return solve(features[rows][idx], wet[rows][idx], 2, ridge)


def forecast_tracks(model, x):
    result = {}
    names = model["names"]
    for key, features, _, fields in tracks(x, names):
        fit = model["tracks"][key]
        # Missing groups have explicit status. Remove their standardized contribution
        # instead of interpreting their placeholder zeros as observed weather.
        for prefix, flag in (
            ("gauge_", "gauge_coverage"),
            ("gfs_", "gfs_available"),
            ("metar_", "metar_available"),
        ):
            missing = x[..., names.index(flag)] == 0
            if missing.any():
                for j, field in enumerate(fields, start=-len(fields)):
                    if field.startswith(prefix):
                        features[..., j][missing] = fit["center"][j]
        result[key] = distribution(fit, features)[..., 1]
    return result


def fit(x, y, issues, names, *, only_tracks=False):
    check_names(names)
    if (
        x.shape != (*y.shape, len(names))
        or y.shape != (len(issues), 4)
        or not np.isfinite(x).all()
        or (np.diff(issues) < 0).any()
        or not np.isin(y, [-1, 0, 1, 2, 3, 4]).all()
    ):
        raise ValueError("Invalid training panel")
    known = y >= 0
    wet = (y > 0).astype(int)
    splits = list(folds(issues))
    oof = {}
    experts = {}
    eligible = np.zeros_like(known)
    weights = np.full(len(STACK), 1 / len(STACK))
    if only_tracks:
        for _, test in splits:
            eligible[test] = known[test]
    else:
        for name, (fields, ridge) in specifications(names).items():
            features = design(x, names, fields)
            oof[name] = np.full(y.shape, np.nan)
            for train, test in splits:
                rows = train[:, None] & known
                fitted = solve(features[rows], wet[rows], 2, ridge)
                oof[name][test] = distribution(fitted, features[test])[..., 1]
            experts[name] = solve(features[known], wet[known], 2, ridge)

        p = np.stack([oof[n] for n in STACK], axis=-1)
        eligible = np.zeros_like(known)
        oof["stack"] = np.full(y.shape, np.nan)
        oof["equal"] = p.mean(axis=-1)
        for _, test in splits:
            w = (
                convex(p[eligible], wet[eligible])
                if eligible.any()
                else np.full(len(STACK), 1 / len(STACK))
            )
            oof["stack"][test] = p[test] @ w
            eligible[test] = known[test]
        weights = convex(p[eligible], wet[eligible])
    track_fits = {}
    forecasts = {}
    for key, features, k, _ in tracks(x, names):
        pred = np.full(y.shape, np.nan)
        for train, test in splits:
            fitted = weighted(features, wet, train[:, None] & known, 30, k)
            pred[test] = distribution(fitted, features[test])[..., 1]
        forecasts[key] = pred
        track_fits[key] = weighted(features, wet, known, 30, k)
    oof["trajectory"] = track_mix(forecasts)
    thresholds = {}
    for name, probs in oof.items():
        thresholds[name] = [
            float(
                best_threshold(
                    [
                        (float(prob), int(label))
                        for prob, label in zip(
                            probs[mask, j], wet[mask, j], strict=True
                        )
                    ]
                )
            )
            for j, mask in enumerate(eligible.T)
        ]
    positive = y > 0
    intensity = solve(design(x, names, MOTION)[positive], y[positive] - 1, 4, 30)
    model = {
        "model": MODEL,
        "target_id": TARGET,
        "benchmark": CONTENT_SHA256,
        "names": list(names),
        "experts": experts,
        "weights": weights.tolist(),
        "intensity": intensity,
        "tracks": track_fits,
        "thresholds": thresholds["trajectory"],
    }
    report = {
        name: {
            "brier": float(np.mean((probs[eligible] - wet[eligible]) ** 2)),
            "thresholds": thresholds[name],
        }
        for name, probs in oof.items()
    }
    return model, report, oof["trajectory"]


def occurrence(model, x, *, controls=False):
    names = model["names"]
    check_names(names)
    weights = np.array(model["weights"])
    if (
        model["model"] != MODEL
        or model["target_id"] != TARGET
        or model["benchmark"] != CONTENT_SHA256
        or x.shape[1:] != (4, len(names))
        or not np.isfinite(x).all()
        or weights.shape != (len(STACK),)
        or (weights < 0).any()
        or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Invalid location model or features")
    q = {"trajectory": track_mix(forecast_tracks(model, x))}
    if not controls:
        return q
    for key, (fields, _) in specifications(names).items():
        q[key] = distribution(model["experts"][key], design(x, names, fields))[..., 1]
    matrix = np.stack([q[name] for name in STACK], axis=-1)
    q["equal"] = matrix.mean(axis=-1)
    q["stack"] = matrix @ weights
    return q


def predict(model, x):
    p = occurrence(model, x)["trajectory"]
    mix = distribution(model["intensity"], design(x, model["names"], MOTION), 4)
    classes = np.concatenate([(1 - p)[..., None], p[..., None] * mix], axis=-1)
    if (
        classes.shape != (*x.shape[:2], 5)
        or not np.isfinite(classes).all()
        or (classes < 0).any()
        or not np.allclose(classes.sum(axis=-1), 1)
    ):
        raise ValueError("Invalid class probabilities")
    return classes
