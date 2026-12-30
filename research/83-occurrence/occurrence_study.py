"""Offline occurrence-only experiments. No serving files or benchmark writes."""

import json
import sys
from pathlib import Path

import numpy as np
from cases import episodes, inputs, ledger
from diagnostics import evaluate, sweep, write
from occurrence_data import LEADS, A, F, M, R, checked, load, read, reproduce
from coast_data import open_history, reconstruct
from rain_target import rps
from rps_score import CONTRACT, compare
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from timing import describe

sys.path.insert(0, str(R.parent / "serving"))
import mobile
import predictor

WEIGHT = np.array([0.0, predictor.REGIONAL_WEIGHT_30, predictor.REGIONAL_WEIGHT_60])


def conditional(bars):
    wet = bars[..., 1:].sum(-1, keepdims=True)
    if np.any(wet <= 0):
        raise ValueError("Zero wet mass requires original conditional shares from the predictor")
    return bars[..., 1:] / wet


def timeline(anchors, shares, motion):
    if not np.isfinite(anchors).all() or np.any((anchors < 0) | (anchors > 1)):
        raise ValueError("Invalid wet probability")
    p = np.empty((len(anchors), 13))
    q = np.empty((*p.shape, 4))
    p[:, A] = anchors
    q[:, A] = shares
    for i, j in enumerate(M):
        b = np.searchsorted(A, j)
        a = b - 1
        w = (j - A[a]) / (A[b] - A[a])
        left = (1 - w) * anchors[:, a, None]
        right = w * anchors[:, b, None]
        p[:, j] = ((left + right)[:, 0] + motion[:, i]) / 2
        zero = left + right == 0
        left = np.where(zero, 1 - w, left)
        right = np.where(zero, w, right)
        q[:, j] = (left * shares[:, a] + right * shares[:, b]) / (left + right)
    return p, np.concatenate([(1 - p)[..., None], p[..., None] * q], axis=2)


def check_reader(d, p, bars, shares):
    # The full-grid expert replay already checks upstream inference. Use actual
    # production timeline and reader functions on the one affected cell.
    for i, t in enumerate(d.issue):
        anchors = [
            {"minutes": h, "wet_probability": [[p[i, h // 5]]], "wet_shares": q.tolist()}
            for h, q in zip(LEADS, shares[i], strict=True)
        ]
        motion = {str(5 * j): [[v]] for j, v in zip(M, d.e["motion"][i], strict=True)}
        snap = {"issue_time": int(t), "leads": anchors, "intermediate": predictor.timeline(anchors, motion)}
        rows = mobile.intermediate(snap, 0, 0, "coast")
        if np.max(abs(np.asarray([x["probabilities"] for x in rows]) - bars[i, M])) > 1e-12:
            raise ValueError("Reader mass mismatch")
        if [x["rain_signal"] for x in rows] != (p[i, M] >= d.cut[M]).tolist():
            raise ValueError("Reader cutoff mismatch")


def train(history, d):
    with open_history(history) as bank:
        data = reconstruct(bank, "regional")
    i, j = np.where(data["train"])
    last = data["issue"][i] + F[j] * 5 + 2
    if last.max() >= d.issue.min() // 60 - 25 or data["test"][i, j].any():
        raise ValueError("Training overlap")
    y = data["labels"][i, j + 1]
    assert (y >= 0).all()
    w = data["weights"][i].astype(float)
    panel = np.column_stack([np.sqrt(data["x"]), data["tracks"][:, :, :2].reshape(len(data["x"]), 24)])
    x = np.vstack([panel[i], np.repeat(d.x, 3, axis=0)])
    idx = np.arange(len(x))
    lead = np.r_[j, np.tile(np.arange(3), len(d.x))]
    point = x[:, 3:12].reshape(-1, 3, 3)[idx, lead]
    area = x[:, 14:23].reshape(-1, 3, 3)[idx, lead]
    flow = x[:, 23:].reshape(-1, 3, 8)[idx, lead]
    features = np.column_stack([np.eye(3)[lead], x[:, :3], point, x[:, 12:14], area, flow])
    prior = np.array([np.average(y[j == k] > 0, weights=w[j == k]) for k in range(3)])
    yield "climate", np.tile(prior, (len(d.x), 1))
    for name, n, unit, separate in [
        ("point", 9, False, False),
        ("area", 14, False, False),
        ("tracks", 22, False, False),
        ("unit", 22, True, False),
        ("separate", 22, False, True),
    ]:
        pred = np.full(len(d.issue) * 3, np.nan)
        for k in range(3 if separate else 1):
            fit = j == k if separate else np.ones(len(j), bool)
            test = lead[len(j) :] == k if separate else np.ones(len(pred), bool)
            weights = np.ones(fit.sum()) if unit else w[fit] / w[fit].mean()
            raw = features[: len(j), :n][fit]
            columns = np.ptp(raw, axis=0) > 0
            raw = raw[:, columns]
            scale = StandardScaler().fit(raw, sample_weight=weights)
            model = LogisticRegression(C=0.05, max_iter=1000, tol=1e-9).fit(
                scale.transform(raw).clip(-6, 6), y[fit] > 0, sample_weight=weights
            )
            pred[test] = model.predict_proba(
                scale.transform(features[len(j) :, :n][test][:, columns]).clip(-6, 6)
            )[:, 1]
        yield name, pred.reshape(-1, 3)


def transfer(d, out):
    p = d.p[:, F]
    e = d.e
    r = d.r
    base = logit(p)
    trend = np.broadcast_to((F * 5 - 35) / 30, p.shape)
    lead = np.broadcast_to(np.eye(3), (*p.shape, 3))
    features = {
        "cal": [base],
        "trend": [base, trend],
        "disagree": [base, e["regional"] - e["station"]],
        "by_lead": [*(base[..., None] * lead).transpose(2, 0, 1), lead[:, :, 0], lead[:, :, 1]],
        "mask": [base, r["pure"]],
        "perturb": [base, r["mask_ensemble"]],
        "flow": [base, r["ensemble"]],
        "spread": [base, r["ensemble"], r["spread"]],
        "growth": [base, r["ensemble"], r["growth"]],
    }
    rows = []
    for name, columns in features.items():
        x = np.stack(columns, axis=-1).reshape(-1, len(columns))
        fit = np.repeat(d.split == 1, 3)
        scale = StandardScaler().fit(x[fit])
        z = scale.transform(x)
        model = LogisticRegression(C=0.1, tol=1e-10, max_iter=1000).fit(
            z[fit], d.y[d.split == 1][:, F].ravel() > 0
        )
        coeff = model.coef_[0] / scale.scale_
        rows.append(
            {"model": name, "intercept": model.intercept_[0] - coeff @ scale.mean_, "slopes": coeff.tolist()}
        )
        yield name, model.predict_proba(z)[:, 1].reshape(-1, 3)
    write(out / "transfer_fits.csv", rows)


def experiments(d, history, out):
    e = d.e
    station, regional = e["station"], e["regional"]
    shares = conditional(d.bars[:, A])
    base = d.p[:, F]
    models = {}

    def add(name, future, scope="fixed", hour=None):
        qs = shares.copy()
        if hour is not None:
            qs[:, 3] = hour
        p, bars = timeline(np.column_stack([d.p[:, 0], future]), qs, e["motion"])
        if scope == "transfer":
            p[d.split == 1] = np.nan
            bars[d.split == 1] = np.nan
        if name == "release":
            np.testing.assert_array_equal(p, d.p)
            np.testing.assert_allclose(bars, d.bars, atol=1e-14, rtol=0)
            bars = d.bars
        if name in (
            "release",
            "equal_hour",
            "equal_hour_native",
            "motion55",
            "motion60",
            "motion_all",
            "flow_hour_native",
            "max3km_native",
            "grid30",
            "no_motion",
        ):
            check_reader(d, p, bars, qs)
        models[name] = (p, bars, scope)

    add("release", base)
    add("persist", np.broadcast_to(d.p[:, :1], base.shape))
    add("max", np.maximum(station, regional))
    mapping = np.asarray(read(R / "coast-benchmark/v7-rate-map.json")["60"])[1:, 1:]

    def mix(name, s=station, g=regional, w=WEIGHT):
        w = np.broadcast_to(w, (3,))
        mixed = predictor.blend(s, g, w)
        if w[2] == WEIGHT[2]:
            mixed[:, 2] = predictor.wet60(s[:, 2], g[:, 2])
        add(name, mixed)
        mass = predictor.blend(
            s[:, 2, None] * predictor.CHAMPION.station_shares[60], g[:, 2, None] * e["shares60"], w[2]
        )
        native = (mass @ mapping) / mass.sum(1, keepdims=True)
        if name == "grid30":
            np.testing.assert_allclose(native, shares[:, 3], rtol=0, atol=1e-12)
        else:
            add(name + "_native", mixed, hour=native)

    mix("station", w=0)
    mix("regional", w=1)
    mix("equal", w=0.5)
    mix("third", w=1 / 3)
    mix("equal_hour", w=[0, WEIGHT[1], 0.5])
    mix("no_motion", s=e["phase51"])
    mix("grid30", g=e["grid"][:, 1:])
    y, x = np.mgrid[-12:13, -12:13]
    field = e["fields"][:, 3, np.hypot(y, x) <= 5]
    for key, values in [("old_hour", e["base"][:, 2]), ("mean3km", field.mean(1)), ("max3km", field.max(1))]:
        alt = regional.copy()
        alt[:, 2] = values
        mix(key, g=alt)
    for key, values in [("motion55", e["motion"][:, -1]), ("smooth55", d.p[:, 11])]:
        alt = base.copy()
        alt[:, 2] = 0.75 * base[:, 2] + 0.25 * values
        add(key, alt)
    for key, pred in train(history, d):
        add(key, pred)
        if key != "climate":
            add("pull_" + key, 0.75 * base + 0.25 * pred)
    with np.load(out / "extend.npz") as extension:
        np.testing.assert_array_equal(extension["issue"], d.issue)
        np.testing.assert_allclose(extension["p55"], e["motion"][:, -1], rtol=0, atol=1e-12)
        extra = extension["p"]
    add("motion_all", 0.75 * base + 0.25 * extra)
    for key, values in [
        ("motion60", extra[:, 2]),
        ("shrink", models["climate"][0][:, 12]),
        ("regional_pull", regional[:, 2]),
    ]:
        alt = base.copy()
        alt[:, 2] = 0.75 * base[:, 2] + 0.25 * values
        add(key, alt)
    alt = regional.copy()
    alt[:, 2] = extra[:, 2]
    mix("flow_hour", g=alt)
    for key, pred in transfer(d, out):
        add(key, pred, "transfer")
    results = []
    folder = out / "submissions"
    folder.mkdir(exist_ok=True)
    sel = d.split == 1
    for key, (p, bars, scope) in models.items():
        if scope == "transfer":
            continue
        path = folder / (key + ".json")
        record = dict(
            CONTRACT,
            model="offline83_" + key,
            issues=list(zip(d.issue[sel].tolist(), bars[sel][:, A].tolist(), strict=True)),
        )
        path.write_text(json.dumps(record, allow_nan=False))
        score = compare(d.benchmark, path)
        np.testing.assert_allclose(
            score["candidate"]["rps"], rps(d.y[sel][:, A], bars[sel][:, A]), atol=1e-14, rtol=0
        )
        results.append(
            {
                "model": key,
                "verdict": score["verdict"],
                "rps": score["candidate"]["rps"],
                "delta": score["delta_rps"],
            }
        )
    write(out / "judge.csv", results)
    np.savez_compressed(out / "experiments.npz", issue=d.issue, **{k: v[0] for k, v in models.items()})
    return models


if __name__ == "__main__":
    q, h, o = map(Path, sys.argv[1:])
    checked(o / "receipts.jsonl", "034960f6dc102a69dd7f68a55795f8474495e0daf67d5659b62f907d556b926d")
    d = load(q, h)
    reproduce(d, q)
    inputs(d, o)
    episodes(d, o)
    describe(d, o)
    ledger(d, o)
    sweep(d, o)
    models = experiments(d, h, o)
    evaluate(d, models, o)
