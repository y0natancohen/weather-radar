"""Train Coast specialist, correction, source-role experts and blends on explicit row masks."""

import sys
import warnings

import numpy as np
from scipy.special import softmax
from sensor_archive import RESEARCH, replay

sys.path[:0] = [
    str(RESEARCH / p)
    for p in (
        "42-centered",
        "48-source-roles",
        "49-coast-combinations",
        "47-gauge-fusion",
    )
]
import blends
import correction
import e07
import e08
import experiment
import trials


def fit_reference(p, mask):
    return {
        (h, name): trials.fit(
            trials.features(p["x"][m], h, name), p["intensity"][m], maxiter=5000
        )
        for h in replay.LEADS
        if (m := mask & (p["h"] == h)).any()
        for name in ("nonlinear", "interaction")
    }


def reference(model, p, idx):
    result = np.empty(len(idx))
    for h in replay.LEADS:
        take = p["h"][idx] == h
        parts = []
        for name in ("nonlinear", "interaction"):
            mu, sd, b = model[h, name]
            x = trials.features(p["x"][idx[take]], h, name)
            parts.append(softmax((x - mu) / sd @ b[1:] + b[0], axis=1)[:, 0])
        result[take] = 1 - (parts[0] + parts[1]) / 2
    return result


def design47(p, idx, base):
    v = p["views"]["full"][idx, 0]
    rows = np.column_stack((idx, idx * 0, p["h"][idx]))
    return correction.design(
        (v, p["fields"], rows, base), {k.split("_")[0] for k in p["fields"]}
    )


def fit47(p, idx, base):
    x = design47(p, idx, base)
    with warnings.catch_warnings():
        # The serving station packet leaves the separate Phase 51 weather channels empty.
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")
        return correction.fit_residual(x, p["y"][idx], base, 1.0)


def predict47(model, p, idx, base):
    a = p["active"][idx]
    result = base.copy()
    if a.any():
        result[a] = correction.corrected(design47(p, idx[a], base[a]), base[a], model)
    return result


def training(p, mask, view="full", sites=(0, 1, 2, 3, 4)):
    gate = np.zeros_like(p["station_y"], dtype=bool)
    gate[:, sites] = True
    r, s = np.where(mask[:, None] & gate & np.isfinite(p["station_y"]))
    rows = np.column_stack((r, s, p["h"][r], p["station_y"][r, s]))
    return p["views"][view][r, s], rows, r, s


def fit_teacher(p, mask):
    x, rows, _, _ = training(p, mask)
    return experiment.fit(x, p["fields"], rows, e07.TEACHER)


def teacher_predictions(p, mask, model, teacher):
    x, _, r, s = training(p, mask)
    teacher[r, s] = experiment.predict(model, x, p["fields"], e07.TEACHER)


def fit_experts(p, mask, teacher):
    models = {}
    fields = p["fields"]

    def tree(keys, arm, view="full", sites=(0, 1, 2, 3, 4), keep=mask, relative=False):
        x, rows, _, _ = training(p, keep, view, sites)
        names = fields
        if relative:
            select = [
                k == "base_lead" or k.startswith(("rad_", "sector_")) for k in fields
            ]
            x, names = (
                x[:, select],
                [k for k, on in zip(fields, select, strict=True) if on],
            )
        if np.unique(rows[:, 3]).size != 2:
            raise ValueError(f"Single training class for {arm}")
        fit = experiment.fit(x, names, rows, arm)
        for key, serve in keys:
            models[key] = ("tree", fit, arm, names, serve)

    for arm in ("radar", "radar_local", "radar_neighbors", "radar_network"):
        tree([(arm, "full")], arm)
    tree(
        [
            ("radar_network_mixed", "full"),
            ("radar_network_mixed_local_hidden", "hidden"),
        ],
        "radar_network",
        "mixed",
    )
    for name, view in (("all_full", "full"), ("all_masked", "mixed")):
        tree([(name, "full"), (name + "_local_hidden", "hidden")], name, view)
    for arm in ("radar", "all_full", "all_masked"):
        tree(
            [("strict_" + arm, "hidden")],
            arm,
            "strict_mixed" if arm == "all_masked" else "hidden",
            (1, 2, 3, 4),
        )
    tree(
        [("only_named_donor", "donor"), ("no_gauges", "no_gauges")],
        "radar_network",
        "strict_mixed",
        (1, 2, 3, 4),
    )
    shared = mask & np.isfinite(p["station_y"][:, 1])
    for j, name in enumerate(("coast_relative_radar", "kfar_relative_radar")):
        tree([(name, "full")], "radar", sites=(j,), keep=shared, relative=True)
    x, rows, r, s = training(p, mask)
    y = rows[:, 3]
    soft = teacher[r, s]
    paired = e07.sample(np.flatnonzero(np.isfinite(soft)))
    all_rows = e07.sample(np.arange(len(y)))
    student = experiment.design(x, fields, e07.STUDENT)
    for key, ids, target in (
        ("hard_matched", paired, y[paired]),
        (
            "distilled_matched",
            paired,
            (1 - e07.TEACHER_WEIGHT) * y[paired] + e07.TEACHER_WEIGHT * soft[paired],
        ),
        ("hard_all_2025_eligible", all_rows, y[all_rows]),
    ):
        models[key] = ("student", e07.student(student[ids], target))
    future = p["echo_y"][r, s]
    candidates = np.flatnonzero(np.isfinite(future))
    rng = np.random.default_rng(4808)
    n = min(len(candidates), e08.SAMPLE_SIZE)
    ids = np.sort(rng.choice(candidates, n, replace=False))
    unrestricted = np.sort(rng.choice(len(r), n, replace=False))
    for key, sample, labels, joint in (
        ("gauge_only_matched", ids, y[ids], False),
        ("gauge_and_future_radar", ids, np.column_stack((y[ids], future[ids])), True),
        ("gauge_only_unrestricted", unrestricted, y[unrestricted], False),
    ):
        if np.unique(y[sample]).size != 2:
            raise ValueError(f"Single training class for {key}")
        models[key] = ("mlp", e08.fit_models(x[sample], labels), joint)
    if set(models) != {key for group in blends.ROLES.values() for key in group}:
        raise ValueError("Incomplete expert ensemble")
    return models


def predict_experts(models, p, idx):
    x = p["views"]["full"][idx, 0]
    fields = p["fields"]
    # Use the same feature overrides as the deployed Phase 49 packet.
    hidden = x.copy()
    local = [k.startswith("local_") for k in fields]
    surface = [k.startswith("surface_") for k in fields]
    peers = [k.startswith(("peer_", "geom_")) for k in fields]
    hidden[:, local] = np.nan
    hidden[:, surface] = p["views"]["hidden"][idx, 0][:, surface]
    none = hidden.copy()
    none[:, peers] = np.nan
    donor = none.copy()
    donor[:, peers] = p["views"]["donor"][idx, 0][:, peers]
    views = {"full": x, "hidden": hidden, "no_gauges": none, "donor": donor}
    result = {}
    for name, (kind, *params) in models.items():
        if kind == "tree":
            model, arm, names, v = params
            xx = views[v][:, [fields.index(k) for k in names]]
            result[name] = experiment.predict(model, xx, names, arm)
        elif kind == "student":
            result[name] = np.clip(
                params[0].predict(experiment.design(x, fields, e07.STUDENT)), 0, 1
            )
        else:
            (scale, nets), joint = params
            result[name] = e08.project_models(scale, nets, [x], joint)[0]
    return result


def blend_panel(p, idx, base, experts, labels=None):
    return {
        "rows": np.column_stack(
            (
                idx,
                idx * 0,
                p["h"][idx],
                np.zeros(len(idx)) if labels is None else labels,
            )
        ),
        "active": p["active"][idx],
        "champion": base,
        "expert": experts,
    }


def packets(p, idx, base):
    return [
        {
            "champion": {"probability": {str(p["h"][i]): v}},
            "features": {str(p["h"][i]): p["aux"][i]},
        }
        for i, v in zip(idx, base, strict=True)
    ]


def fit51(p, idx, base):
    pack = packets(p, idx, base)
    return {
        str(h): replay.auxiliary.estimate(
            [(k, p["y"][i]) for k, i in zip(pack, idx, strict=True) if p["h"][i] == h],
            str(h),
            replay.GROUPS,
        )
        for h in replay.LEADS
    }


def forecast51(model, p, idx, base):
    out = base.copy()
    for j, (i, packet) in enumerate(zip(idx, packets(p, idx, base), strict=True)):
        if p["active"][i]:
            h = str(p["h"][i])
            intercept, x = replay.auxiliary.design(packet, h, replay.GROUPS)
            out[j] = replay.auxiliary.expit(
                intercept + sum(a * b for a, b in zip(x, model[h], strict=True))
            )
    return out
