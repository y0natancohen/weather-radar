"""Paired loss, probability, warning and block sensitivity diagnostics."""

import csv
from pathlib import Path

import numpy as np
from occurrence_data import RATE_CLASSES, ROLES, A, F, M, best_threshold, counts, rps
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


def write(path, rows):
    keys = dict.fromkeys(k for r in rows for k in r)
    with Path(path).open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(keys))
        out.writeheader()
        out.writerows(rows)


def ratio(a, b):
    return float(a / b) if b else None


def loss(y, bars):
    return (bars.cumsum(-1)[..., :4] - (y[..., None] <= np.arange(4))) ** 2


def episode_ids(d, gap=15):
    # Two downpours separated by continuous drizzle belong to the same rain episode.
    wet = np.flatnonzero(d.gauge > 0)
    missing = np.cumsum(d.gauge < 0)
    starts = wet[np.r_[True, (np.diff(wet) > gap) | (np.diff(missing[wet]) > 0)]]
    ix = (d.target - d.start) // 60 + 2
    ids = np.searchsorted(starts, ix)
    return np.where(d.y > 0, ids, -1)


def decisions(y, prev, burst, call, ref, event):
    wet = y > 0
    heavy = y >= 3
    hit = call & heavy
    new = call & ~ref
    gone = ref & ~call
    metrics = counts(zip(call.ravel(), wet.ravel(), strict=True), 0.5)
    fp = metrics["fp"]
    added = (new & ~wet).sum()
    gain = (new & heavy).sum()
    new_events = set(event[hit]) - set(event[heavy & ref])
    metrics.update(
        n=y.size,
        heavy=heavy.sum(),
        heavy_miss=(heavy & ~call).sum(),
        burst_miss=(burst & ~call).sum(),
        burst_recall=ratio((burst & call).sum(), burst.sum()),
        heavy_recall=ratio(hit.sum(), heavy.sum()),
        fpr=ratio(fp, (~wet).sum()),
        false_alarm_ratio=ratio(fp, call.sum()),
        miss_rate=ratio(metrics["fn"], wet.sum()),
        recovered=gain,
        lost=(gone & heavy).sum(),
        added_fp=added,
        removed_fp=(gone & ~wet).sum(),
        fp_change=fp - (~wet & ref).sum(),
        fp_per_recovery=ratio(added, gain),
        events=len(set(event[heavy])),
        detected=len(set(event[hit])),
        new_events=len(new_events),
        fp_per_new_event=ratio(added, len(new_events)),
        lost_events=len(set(event[heavy & ref]) - set(event[hit])),
    )
    for name, mask in [("onset", prev == 0), ("clearing", prev > 0)]:
        invert = name == "clearing"
        m = counts(zip(call[mask] ^ invert, wet[mask] ^ invert, strict=True), 0.5)
        metrics.update({name + "_" + k: v for k, v in m.items()})
    for name, mask in [
        ("continuing", (prev > 0) & wet),
        ("dry_to_heavy", (prev == 0) & heavy),
        ("heavy_onset", (prev >= 0) & (prev < 3) & heavy),
        *((RATE_CLASSES[k], y == k) for k in range(1, 5)),
    ]:
        metrics[name + "_n"] = mask.sum()
        metrics[name + "_recall"] = ratio(call[mask].sum(), mask.sum())
    return metrics


def probability(y, p, bars, burst, controls):
    wet = (y > 0).astype(int).ravel()
    u = p.ravel()
    brier = np.mean((u - wet) ** 2)
    cross = -np.mean(np.log(np.maximum(np.where(wet, u, 1 - u), 1e-15)))
    bins = []
    index = np.minimum((10 * u).astype(int), 9)
    rel = res = 0
    for j in np.unique(index):
        m = index == j
        pred, obs = u[m].mean(), wet[m].mean()
        rel += m.mean() * (pred - obs) ** 2
        res += m.mean() * (obs - wet.mean()) ** 2
        bins.append({"decile": j, "n": m.sum(), "mean": pred, "observed": obs})
    slope = intercept = None
    if np.ptp(u) > 0:
        model = LogisticRegression(C=np.inf, tol=1e-9, max_iter=1000).fit(
            logit(u.clip(1e-12, 1 - 1e-12))[:, None], wet
        )
        slope, intercept = model.coef_[0, 0], model.intercept_[0]
    precision, recall, _ = precision_recall_curve(wet, u)
    metrics = {
        "rps": rps(y, bars),
        "brier": brier,
        "prevalence": wet.mean(),
        "forecast": u.mean(),
        "logloss": cross,
        "ap": average_precision_score(wet, u),
        "pr_auc": auc(recall, precision),
        "roc": roc_auc_score(wet, u),
        "intercept": intercept,
        "slope": slope,
        "reliability": rel,
        "resolution": res,
        "uncertainty": wet.var(),
        "bin_residual": brier - (rel - res + wet.var()),
    }
    for k, c in controls.items():
        metrics["skill_" + k] = 1 - brier / np.mean((c.ravel() - wet) ** 2)
    metrics["wet_error"] = np.mean((1 - u[wet == 1]) ** 2)
    metrics["dry_error"] = np.mean(u[wet == 0] ** 2)
    err = loss(y, bars)
    for j, key in enumerate(["wet", "moderate", "heavy", "violent"]):
        metrics["boundary_" + key] = err[..., j].mean()
    for name, mask in [
        ("heavy", y >= 3),
        ("burst", burst),
        *((k, y == j) for j, k in enumerate(RATE_CLASSES)),
    ]:
        metrics["rps_" + name] = err[mask].mean() if mask.any() else None
    return metrics, bins


def uncertainty(diff, groups, higher=False):
    keys, ix = np.unique(groups, return_inverse=True)
    w = np.bincount(ix)
    sums = np.bincount(ix, weights=diff)
    draws = np.random.default_rng(83).integers(0, len(keys), size=(10000, len(keys)))
    samples = sums[draws].sum(1) / w[draws].sum(1)
    omit = (diff.sum() - sums) / (len(diff) - w)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "delta": diff.mean(),
        "low": lo,
        "high": hi,
        "omit_min": omit.min(),
        "omit_max": omit.max(),
        "groups": len(keys),
        "improved_groups": ((sums > 0) if higher else (sums < 0)).sum(),
    }, dict(zip(keys, omit, strict=True))


def fitted(p, y, beta=1):
    if not np.isfinite(p).all():
        raise ValueError("Threshold fitting requires finite probabilities")
    if beta == 1:
        return best_threshold(list(zip(p.tolist(), (y > 0).tolist(), strict=True)))
    order = np.argsort(-p)
    k = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
    score = (y[order] > 0).cumsum()[k] / (beta**2 * (y > 0).sum() + k + 1)
    return p[order[k[score.argmax()]]]


def sweep(d, out):
    event = episode_ids(d)
    rows = []
    for s, name in enumerate(ROLES, 1):
        use = d.split == s
        for j in A:
            p = d.p[use, j]
            y = d.y[use, j]
            rules = {
                "release": d.cut[j],
                "half": 0.5,
                "minus5": d.cut[j] - 0.05,
                "minus10": d.cut[j] - 0.1,
                "v7": d.old[j],
                "quarter": 0.25,
            }
            if s == 2:
                early = d.split == 1
                for beta in [1, 2]:
                    rules[f"earlier_F{beta}"] = fitted(d.p[early, j], d.y[early, j], beta)
            for rule, t in [
                *rules.items(),
                *(("curve", v) for v in np.unique(np.r_[np.arange(101) / 100, p])),
            ]:
                rows.append(
                    dict(
                        role=name,
                        lead=j * 5,
                        rule=rule,
                        threshold=t,
                        **decisions(
                            y, d.prev[use, j], d.burst[use, j], p >= t, d.call[use, j], event[use, j]
                        ),
                    )
                )
    write(out / "thresholds.csv", rows)


def schedule(d, cut):
    return [(s, n, d.split == s, cut) for s, n in enumerate(ROLES, 1)]


def evaluate(d, models, out):
    scores = []
    calls = []
    reliability = []
    blocks = []
    omitted = []
    event = episode_ids(d)
    for model, (p, bars, scope) in models.items():
        for s, name, use, cut in schedule(d, d.cut):
            if s == 1 and scope == "transfer":
                continue
            err = loss(d.y[use], bars[use]) - loss(d.y[use], d.bars[use])
            delta_fp = (p[use] >= cut).astype(int) - d.call[use]
            for metric, diff in [
                ("rps", err[:, A].mean((1, 2))),
                ("future_brier", err[:, F, 0].mean(1)),
                ("hour_brier", err[:, 12, 0]),
                ("hour_rps", err[:, 12].mean(1)),
                ("recovered_net", (delta_fp[:, F] * (d.y[use][:, F] >= 3)).sum(1)),
                ("fp_net", (delta_fp[:, F] * (d.y[use][:, F] == 0)).sum(1)),
            ]:
                stats, omit = uncertainty(diff, d.group[use], higher=metric == "recovered_net")
                desc = {"role": name, "model": model, "metric": metric}
                blocks.append(dict(**desc, **stats))
                omitted.extend(dict(**desc, drop=k, delta=v) for k, v in omit.items())
            if s == 2 and scope != "transfer":
                earlier = np.array([fitted(p[d.split == 1, j], d.y[d.split == 1, j]) for j in range(13)])
            for label, ix in [
                ("all", A),
                ("future", F),
                ("middle", M),
                *((str(j * 5), np.array([j])) for j in range(13)),
            ]:

                def select(a, use=use, ix=ix):
                    return a[use][:, ix]

                y = select(d.y)
                prob = select(p)
                meta = {"model": model, "role": name, "lead": label}
                baseline = {k: select(models[k][0]) for k in ("climate", "persist")}
                m, bins = probability(y, prob, select(bars), select(d.burst), baseline)
                scores.append(dict(**meta, **m))
                reliability.extend(dict(**meta, **b) for b in bins)
                rules = [("fixed", cut)]
                if s == 2 and scope != "transfer":
                    rules.append(("earlier_F1", earlier))
                if len(ix) == 1 and ix[0] in F:
                    budget = (select(d.call) & (y == 0)).sum()
                    dry = np.sort(prob[y == 0])[::-1]
                    limit = np.nextafter(dry[budget], np.inf) if budget < len(dry) else 0
                    rules.append(("oracle_fp", np.full_like(cut, limit)))
                for rule, t in rules:
                    pick = t[ix].copy()
                    if rule != "fixed":
                        pick[ix == 0] = cut[0]
                    metrics = decisions(
                        y, select(d.prev), select(d.burst), prob >= pick, select(d.call), select(event)
                    )
                    calls.append(
                        dict(**meta, rule=rule, threshold=pick[0] if len(ix) == 1 else None, **metrics)
                    )
    for key, items in [
        ("scores", scores),
        ("calls", calls),
        ("reliability", reliability),
        ("paired", blocks),
        ("omit", omitted),
    ]:
        write(out / (key + ".csv"), items)
