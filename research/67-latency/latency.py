"""Receipt-time regional comparison on the Coast issue calendar."""

import argparse
import gzip
import hashlib
import io
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
# The serving code imports a different module named features.
spec = spec_from_file_location("regional_latency", HERE / "features.py")
radar = module_from_spec(spec)
spec.loader.exec_module(radar)
import receipt_calibration as cal
from decisions import best_threshold, counts

NATIVE = "421f23200f20c49ff2fdf90f8f359c2460b650c98f30c8d58d4e3d816ce88a60"
GROUPS = {
    "gauges": (
        "gauge_local",
        "gauge_upwind",
        "gauge_wet",
        "gauge_trend",
        "gauge_age",
        "gauge_coverage",
    ),
    "surface": (
        "gauge_humidity",
        "gauge_humidity_trend",
        "gauge_wind_east",
        "gauge_wind_south",
        "gauge_humidity_available",
        "gauge_wind_available",
        "metar_humidity",
        "metar_visibility",
        "metar_wind",
        "metar_rain",
        "metar_age",
        "metar_available",
    ),
    "gfs": ("gfs_rain", "gfs_humidity", "gfs_wind", "gfs_cape", "gfs_offshore_rain"),
}


def weather(path, stamps, motion):
    raw = gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != NATIVE:
        raise ValueError("Unexpected native revisions")
    rows = [r for r in json.loads(raw) if r[0] != "coast_minute" and str(r[1]) != "299"]
    result = []
    for t, sources, m in zip(
        stamps.tolist(), cal.revisions(rows, stamps), motion, strict=True
    ):
        packet, _ = cal.packet(sources, t)
        result.append(cal.four_field_weather(packet, sources, t, m, "coast")[1:])
    x = np.asarray(result)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite weather observations")
    return {
        k: x[:, :, [cal.weather_gps.NAMES.index(field) for field in fields]]
        for k, fields in GROUPS.items()
    }


def split_labels(data, stamps):
    gauge = dict(data["minutes"])
    split = data["holdout_start"]
    end = split - 6 * 3600
    if len(gauge) != len(data["minutes"]) or any(
        t not in gauge or gauge[t] != 0 for t in range(end, split, 60)
    ):
        raise ValueError("Expected unique readings and six complete dry hours")
    fit = stamps + 62 * 60 < end
    hold = stamps >= split
    labels = []
    for t in stamps.tolist():
        row = [cal.observed(gauge, t + h * 60, unit=60) for h in radar.LEADS]
        labels.append([-1 if y is None else y for y in row])
    return fit, hold, np.asarray(labels)


def residual(p, x, y, train):
    score = logit(np.clip(p, 1e-6, 1 - 1e-6))
    cols = np.column_stack((score, x))
    mean = cols[train].mean(axis=0)
    sd = cols[train].std(axis=0)
    keep = sd > 1e-8
    scaled = np.clip((cols[:, keep] - mean[keep]) / sd[keep], -4, 4)
    design = np.column_stack((np.ones(len(score)), scaled))
    z = design[train]

    def objective(w):
        s = score[train] + z @ w
        return (np.logaddexp(0, s) - y[train] * s).sum() + 12.5 * (w @ w), z.T @ (
            expit(s) - y[train]
        ) + 25 * w

    solution = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True)
    if not solution.success:
        raise ValueError(solution.message)
    return expit(score + design @ solution.x)


def evaluate(p, y, train, test):
    def rows(mask):
        return list(zip(p[mask].tolist(), y[mask].tolist(), strict=True))

    threshold = best_threshold(rows(train))
    return dict(
        brier=float(np.mean((p[test] - y[test]) ** 2)),
        threshold=threshold,
        **counts(rows(test), threshold),
    )


def load(directory, forecasts):
    with (
        np.load(
            io.BytesIO(radar.verified(directory / "extended.npz", radar.SCANS))
        ) as panel,
        np.load(forecasts) as preds,
    ):
        stamps = panel["issue"]
        extra = panel["extra"]
        np.testing.assert_array_equal(stamps, preds["issue"])
        np.testing.assert_array_equal(extra, preds["extra"])
        if np.any(np.diff(stamps) <= 0) or np.any(panel["received"] > stamps[:, None]):
            raise ValueError("Invalid radar receipts")
        base = {
            "v1": 1 - panel["p"][:, 1:, 0],
            "nominal": preds["nominal"],
            "adjusted": preds["adjusted"],
        }
        exact = extra == 0
        for p in base.values():
            if p.shape != (len(stamps), 3) or not np.all((p >= 0) & (p <= 1)):
                raise ValueError("Invalid predictions")
        np.testing.assert_array_equal(base["nominal"][exact], base["adjusted"][exact])
        for j, h in enumerate(radar.LEADS):
            with np.load(HERE.parent / f"64-regional/lead{h}.npz") as frozen:
                index = np.searchsorted(frozen["issue"], stamps[exact])
                np.testing.assert_array_equal(frozen["issue"][index], stamps[exact])
                np.testing.assert_allclose(
                    frozen["p"][index], base["adjusted"][exact, j], rtol=0, atol=1e-12
                )
        return (
            stamps,
            extra,
            base,
            weather(directory / "native.json.gz", stamps, panel["motion"]),
        )


def previous_slot(revisions, issue):
    # The regional Worker expires a snapshot at exactly 30 minutes.
    return next(
        (
            t
            for t in range(issue - 300, issue - 1800, -300)
            if radar.quartet(revisions, t)
        ),
        None,
    )


def carry_forward(ledger, stamps, extra, adjusted, hold, labels):
    ledger_data = json.loads(gzip.decompress(radar.verified(ledger, radar.LEDGER)))
    rows = np.flatnonzero(hold & (extra > 0))
    previous = [(i, previous_slot(ledger_data["radar"], int(stamps[i]))) for i in rows]
    index, slots = map(
        np.asarray, zip(*[(i, t) for i, t in previous if t is not None], strict=True)
    )
    age = (stamps[index] - slots) // 60
    result = {
        "delayed_issues": len(rows),
        "no_unexpired_slot": len(rows) - len(index),
        "prior_age_minutes": {str(k): int((age == k).sum()) for k in range(5, 30, 5)},
    }
    held = []
    for h in radar.LEADS:
        with np.load(HERE.parent / f"64-regional/lead{h}.npz") as frozen:
            positions = np.searchsorted(frozen["issue"], slots)
            np.testing.assert_array_equal(slots, frozen["issue"][positions])
            np.testing.assert_array_equal(frozen["split"][positions], "receipt")
            held.append(frozen["p"][positions])

    def paired(j, prior, selected):
        valid = (labels[index, j] >= 0) & selected
        y = labels[index[valid], j] > 0
        return {
            "n": len(y),
            "wet": int(y.sum()),
            "prior_brier": float(np.mean((prior[valid] - y) ** 2)),
            "adjusted_brier": float(np.mean((adjusted[index[valid], j] - y) ** 2)),
        }

    result["same_lead_new_target"] = {
        str(h): paired(j, held[j], age > 0) for j, h in enumerate(radar.LEADS)
    }
    result["prior_30_same_target_15"] = paired(0, held[1], age == 15)
    return result


def experiment(directory, forecasts, ledger):
    stamps, extra, base, groups = load(directory, forecasts)
    data = radar.schedule()
    fit, hold, labels = split_labels(data, stamps)
    scheduled = np.asarray([t for t, _ in data["issues"]])
    hold_schedule = scheduled[scheduled >= data["holdout_start"]]
    availability = {
        key: int(np.count_nonzero(groups[group][:, 0, GROUPS[group].index(key)] > 0))
        for group, key in (
            ("gauges", "gauge_coverage"),
            ("surface", "gauge_wind_available"),
            ("surface", "gauge_humidity_available"),
            ("surface", "metar_available"),
        )
    }
    result = {
        "usable_weather_issues": availability,
        "holdout_scheduled": len(hold_schedule),
        "holdout_missed": len(hold_schedule) - int(hold.sum()),
        "target_id": data["target_id"],
        "holdout_start": cal.utc(data["holdout_start"]),
        "digests": {
            "ledger": radar.LEDGER,
            "scans": radar.SCANS,
            "native": NATIVE,
            "coast": radar.COAST_SHA,
            "model": hashlib.sha256(
                (radar.ROOT / "serving/regional.json").read_bytes()
            ).hexdigest(),
        },
        "issues": len(data["issues"]),
        "missed": len(data["issues"]) - len(stamps),
        "fit": int(fit.sum()),
        "holdout": int(hold.sum()),
        "gap": int((~(fit | hold)).sum()),
        "scan_age": {
            str(10 + 5 * k): {
                "all": int((extra == k).sum()),
                "holdout": int(((extra == k) & hold).sum()),
            }
            for k in range(4)
        },
    }
    cohorts = {
        "all": hold,
        "strict": hold & (extra == 0),
        "delayed": hold & (extra > 0),
    }
    for name in cohorts:
        result[name] = {"leads": {}}
    for j, h in enumerate(radar.LEADS):
        valid = labels[:, j] >= 0
        train = fit & valid
        y = labels[:, j] > 0
        models = {k: p[:, j] for k, p in base.items()}
        blocks = {k: v[:, j, :] for k, v in groups.items()}
        w = np.column_stack(list(blocks.values()))
        for k, x in dict(
            calibration=w[:, :0],
            age=extra,
            **blocks,
            weather=w,
            age_weather=np.column_stack([extra, w]),
        ).items():
            models[k] = residual(models["adjusted"], x, y, train)
        for name, mask in cohorts.items():
            test = mask & valid
            cohort = result[name]
            metrics = {k: evaluate(p, y, train, test) for k, p in models.items()}
            dates = (stamps + 60 * h) // 86400
            pairs = [("adjusted", "nominal"), ("adjusted", "v1")]
            if name == "all":
                pairs.extend([("age_weather", "age"), ("age_weather", "adjusted")])
            sensitivity = {}
            for a, b in pairs:
                delta = (models[a] - y) ** 2 - (models[b] - y) ** 2
                sensitivity[a + " minus " + b] = {
                    cal.utc(date * 86400)[:10]: float(
                        delta[test & (dates != date)].mean()
                    )
                    for date in np.unique(dates[test])
                }
            cohort["leads"][str(h)] = {
                "n": int(test.sum()),
                "wet": int(y[test].sum()),
                "fit": int(train.sum()),
                "fit_wet": int(y[train].sum()),
                "metrics": metrics,
                "omit_target_day": sensitivity,
            }
            if name == "all":
                omissions = {}
                for date in np.unique(dates[test]):
                    subset = test & (dates != date)
                    omissions[cal.utc(date * 86400)[:10]] = {
                        k: evaluate(models[k], y, train, subset)["f1"]
                        for k in ("adjusted", "surface")
                    }
                cohort["leads"][str(h)]["posthoc_alert_f1_omit_day"] = omissions
    for name in cohorts:
        cohort = result[name]
        cohort["mean_brier"] = {
            k: float(
                np.mean(
                    [lead["metrics"][k]["brier"] for lead in cohort["leads"].values()]
                )
            )
            for k in models
        }
    for k in range(4):
        test = hold & (extra == k) & (labels[:, 2] >= 0)
        wet = labels[test, 2] > 0
        result["scan_age"][str(10 + 5 * k)]["plus60"] = {
            "n": len(wet),
            "wet": int(wet.sum()),
            "brier": {
                name: float(np.mean((p[test, 2] - wet) ** 2))
                for name, p in base.items()
            },
        }
    result["posthoc_carry_forward"] = carry_forward(
        ledger, stamps, extra, base["adjusted"], hold, labels
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("forecasts", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(
            experiment(args.archive, args.forecasts, args.ledger),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
