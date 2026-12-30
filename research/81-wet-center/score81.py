"""Score every forecast on the matched peak-rate contract."""

from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from models81 import BASES, CORE, PREVIOUS, R, fit, mix, radar
from decisions import counts
from rain_target import rate_labels, rps
from replay_station import FUTURE, observations, review, save
from rps_score import CONTRACT, LEADS, VERSION, benchmark_parser, read_json, report
from run_output import run_output


def panels(panel, mask):
    ticks = panel["ticks"][mask]
    issues = panel["issue"][mask]
    truth, prev = map(np.asarray, observations(issues.tolist(), ticks))
    labels = truth[:, 1:]
    windows = np.lib.stride_tricks.sliding_window_view(ticks, 5, axis=1)
    burst = radar.bursts(windows)
    near = burst & (windows[:, :, 0] == 0) & (windows[:, :, -1] == 0)
    bracket = np.stack([near[:, h - 2 : h + 3].any(1) for h in FUTURE], axis=1)
    prior = read_json(R.parent / "serving/thresholds.json")[0]["coast"]["thresholds"]
    p = 1 - panel["mass"][mask][:, [3, 6, 12], 0]
    cut = np.array([prior[str(h)] for h in FUTURE])
    active = p >= cut
    aligned = burst[:, FUTURE]
    heavy = labels >= 3
    center = ticks[:, np.array(FUTURE) + 2] > 0
    slices = dict(
        wet=labels > 0,
        dry=labels == 0,
        center=center,
        off_center=(labels > 0) & ~center,
        heavy=heavy,
        burst=aligned,
        bracket=bracket,
        burst_heavy=aligned & heavy,
        burst_milder=aligned & ~heavy,
        burst_call=aligned & active,
        burst_miss=aligned & ~active,
    )
    for j, h in enumerate(FUTURE):
        slices[f"burst{h}"] = aligned & (np.arange(3) == j)
    groups = panel["group"][mask]
    g = np.broadcast_to(groups[:, None], labels.shape)
    target = issues[:, None] + np.array(FUTURE) * 60
    sizes = {
        k: dict(
            n=int(use.sum()),
            times=len(np.unique(target[use])),
            groups=len(np.unique(g[use])),
            called=int(active[use].sum()),
        )
        for k, use in slices.items()
    }

    def contingency(select, clearing=False):
        calls, wet = active[select], labels[select] > 0
        if clearing:
            calls, wet = ~calls, ~wet
        return counts(zip(calls.ravel(), wet.ravel(), strict=True), 0.5)

    decisions = dict(
        rain=contingency(...),
        onset=contingency(prev[:, 1:] == 0),
        clearing=contingency(prev[:, 1:] > 0, True),
    )
    return issues.tolist(), truth, prev, slices, sizes, groups, decisions


def loss(p, y):
    return ((p.cumsum(-1)[..., :-1] - (y[..., None] <= np.arange(4))) ** 2).mean(-1)


def calibration(p, y):
    use = y > 0
    probability = p[..., 3:].sum(-1)[use] / (1 - p[..., 0][use])
    heavy = y[use] >= 3
    return dict(
        pred=float(probability.mean()),
        actual=float(heavy.mean()),
        auc=float(roc_auc_score(heavy, probability.round(10))),
        ap=float(average_precision_score(heavy, probability.round(10))),
        brier=float(np.mean((probability - heavy) ** 2)),
    )


def subset_scores(folder, mask, y, v7, slices):
    summary = {}
    with np.load(folder / "subsets.npz") as samples:
        for label in samples.files:
            for s in ("through", "taper"):
                result = []
                for wet in samples[label]:
                    errors = loss(mix(v7, wet[mask], s), y)
                    result.append(
                        [
                            errors.mean(),
                            errors[:, 1:][slices["burst"]].mean(),
                            errors[:, 1:][slices["heavy"]].mean(),
                        ]
                    )
                summary[label + "_" + s] = dict(
                    zip(
                        ("overall", "burst", "heavy"),
                        np.quantile(result, [0.025, 0.5, 0.975], axis=0).T.tolist(),
                        strict=True,
                    )
                )
    return summary


def evaluate(panel, bars, mask, destination, folder, split):
    issues, y, prev, slices, sizes, group, decisions = panels(panel, mask)
    mid = [1, 2, 4, 5, 7, 8, 9, 10, 11]
    ticks = panel["ticks"][mask]
    indices = np.arange(len(ticks))[:, None] * 65 + np.array(mid) * 5 + 2
    interim = rate_labels(ticks.ravel() / 10, indices.ravel()).reshape(indices.shape)
    times = np.asarray(issues)[:, None] + np.array(FUTURE) * 60
    weights = {}
    for key in ("burst", "bracket", "heavy"):
        _, ids, counts_at_time = np.unique(times[slices[key]], return_inverse=True, return_counts=True)
        weights[key] = 1 / counts_at_time[ids]
    rows, errors = {}, {}
    detail = destination / split
    detail.mkdir()
    for name, all_p in bars.items():
        p = all_p[mask]
        np.testing.assert_array_equal(p[:, 0], bars["v7"][mask, 0])
        np.testing.assert_array_equal(p[:, :, 0], bars["v7"][mask, :, 0])
        submission = dict(
            CONTRACT, model="spatial81_" + name, issues=list(zip(issues, p.tolist(), strict=True))
        )
        metrics = report(submission, y, prev, issues)
        save(detail / (name + ".metrics.json"), metrics)
        if split == "benchmark":
            save(detail / (name + ".json"), submission)
        errors[name] = loss(p, y)
        np.testing.assert_allclose(metrics["rps"], errors[name].mean(), atol=1e-14, rtol=0)
        masses = fit.interpolate(panel, all_p)[mask][:, mid]
        heavy = p[:, 1:, 3:].sum(-1)
        rows[name] = dict(
            rps=metrics["rps"],
            leads=[metrics["by_lead"][str(h)]["rps"] for h in LEADS],
            slices={k: rps(y[:, 1:][use], p[:, 1:][use]) for k, use in slices.items()},
            brier=metrics["brier"],
            calibration=calibration(p[:, 1:], y[:, 1:]),
            wet_by_lead={str(h): calibration(p[:, i], y[:, i]) for i, h in enumerate(LEADS) if i},
            equal_time={
                k: float(np.average(errors[name][:, 1:][slices[k]], weights=w)) for k, w in weights.items()
            },
            heavy_probability={k: float(heavy[slices[k]].mean()) for k in ("heavy", "burst", "dry")},
            intermediate=rps(interim, masses),
            mid_rps=loss(masses, interim).mean(0).tolist(),
        )
    prior = read_json(R / "80-tapered/results.json")[0][split]
    for name, before in PREVIOUS.items():
        np.testing.assert_allclose(rows[name]["rps"], prior["metrics"][before]["rps"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            rows[name]["slices"]["burst"], prior["burst"]["scores"][before]["rps"], atol=1e-10, rtol=0
        )
    ranked = sorted(rows, key=lambda k: rows[k]["rps"])
    return dict(
        n=len(issues),
        cases=sizes,
        decisions=decisions,
        ranked=ranked,
        rows=rows,
        random=subset_scores(folder, mask, y, bars["v7"][mask], slices),
        uncertainty=uncertainty(errors, group, slices),
    )


def uncertainty(errors, groups, slices):
    keys = list(errors)
    labels, idx, n = np.unique(groups, return_inverse=True, return_counts=True)
    draws = np.random.default_rng(81).multinomial(len(n), np.ones(len(n)) / len(n), 10000)
    scores = np.stack([errors[k].mean(1) for k in keys], axis=1)
    by_group = np.stack([scores[idx == j].sum(0) for j in range(len(n))])
    means = scores.mean(0)
    sampled = (draws @ by_group) / (draws @ n)[:, None]
    dropped = (scores.sum(0) - by_group) / (len(groups) - n)[:, None]
    result = {}
    for base in BASES:
        j = keys.index(base)
        diff = sampled - sampled[:, j : j + 1]
        drop = dropped - dropped[:, j : j + 1]
        margin = np.quantile(abs(diff - (means - means[j])).max(1), 0.95)
        result[base] = dict(
            margin=float(margin),
            interval=dict(zip(keys, np.quantile(diff, [0.025, 0.975], axis=0).T.tolist(), strict=True)),
            omit=dict(zip(keys, np.stack([drop.min(0), drop.max(0)], axis=1).tolist(), strict=True)),
        )
    leave = {}
    for name in ("burst", "heavy", "bracket", "burst15"):
        use = slices[name]
        ids = np.broadcast_to(groups[:, None], use.shape)[use]
        delta = np.stack([(errors[k][:, 1:] - errors["v7"][:, 1:])[use] for k in keys], axis=1)
        values = np.array([delta[ids != g].mean(0) for g in np.unique(ids)])
        leave[name] = dict(zip(keys, np.stack([values.min(0), values.max(0)], axis=1).tolist(), strict=True))
    winners = [keys[i] for i in dropped.argmin(1)]
    return dict(
        n_groups=len(labels),
        comparisons=result,
        omit_slices=leave,
        omit_winners=dict(zip(map(str, labels), winners, strict=True)),
    )


def run(root, folder, bench, out):
    if fit.checksum(root / "eval.npz") != fit.PANEL_SHA256:
        raise ValueError("Changed benchmark panel")
    with np.load(root / "eval.npz") as data, np.load(folder / "forecasts.npz") as pred:
        panel, bars = dict(data), dict(pred)
    benchmark = panel["split"] == 1
    cutoff_fit = panel["split"] == 2
    archive, digest = read_json(bench / "benchmark.json")
    np.testing.assert_array_equal(bars["v7"][benchmark], [p for _, p in archive["incumbent"]["issues"]])
    results = dict(
        contract=CONTRACT, benchmark_sha256=digest, core=CORE, training=read_json(folder / "training.json")[0]
    )
    for key, use in (("benchmark", benchmark), ("cutoff_fit", cutoff_fit)):
        results[key] = evaluate(panel, bars, use, out, folder, key)
    decisions = {}
    for key, mass in bars.items():
        entry = review(bench, out / "benchmark" / key, panel, cutoff_fit, mass)
        np.testing.assert_equal(entry["candidate"]["rps"], results["benchmark"]["rows"][key]["rps"])
        decisions[key] = entry["status"]
        if "decisions" in entry:
            if "refit" in results:
                assert results["refit"] == entry["decisions"]["leads"]
            results["refit"] = entry["decisions"]["leads"]
    results["review"] = decisions
    save(out / "results.json", results)


if __name__ == "__main__":
    parser = benchmark_parser(__doc__)
    for name in ("root", "folder", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with run_output(args.output) as out:
        run(args.root, args.folder, args.data / VERSION, out)
