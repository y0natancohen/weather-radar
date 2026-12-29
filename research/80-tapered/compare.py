"""Score replayed probabilities once on the locked peak-rate benchmark."""
from pathlib import Path

import numpy as np

from replay import ANCHORS, FUTURE, MODEL, PANEL_SHA256, checksum
import replay_radar as study
from rain_target import rate_labels, rps
from replay_station import observations, paired, review, save
from rps_score import CONTRACT, LEADS, VERSION, benchmark_parser, report
from run_output import run_output


def interpolate(panel, anchors):
    result = panel["mass"].copy()
    result[:, ANCHORS] = anchors
    for a, b in zip(ANCHORS, ANCHORS[1:]):
        for k in range(a + 1, b):
            mix = (b - k) * result[:, a, 1:] + (k - a) * result[:, b, 1:]
            result[:, k, 1:] = (1 - result[:, k, :1]) * mix / mix.sum(1, keepdims=True)
    return result


def parity(panel, actual, reference, prior):
    np.testing.assert_array_equal(actual["v7"][:, :, 0], actual["candidate"][:, :, 0])
    anchors = prior.copy()
    weights = np.array([1, .5, .25])[None, :, None]
    anchors[:, 1:, 1:] *= 1 - weights
    anchors[:, 1:, 1:] += weights * (1 - anchors[:, 1:, :1]) * reference
    expected = interpolate(panel, anchors)
    errors = {}
    for name, rows in (("rates", reference), ("v7", panel["mass"]), ("candidate", expected)):
        np.testing.assert_allclose(actual[name], rows, atol=1e-7, rtol=0)
        errors[name] = np.abs(actual[name] - rows).max(axis=(0, 2)).tolist()
    return errors


def diagnostics(panel, mask, bars, actual):
    ticks = panel["ticks"][mask]
    indices = np.arange(len(ticks))[:, None] * 65 + 2 + np.arange(0, 61, 5)
    truth = rate_labels(ticks.ravel() / 10, indices.ravel()).reshape(indices.shape)
    windows = np.lib.stride_tricks.sliding_window_view(ticks, 5, axis=1)
    pulse = study.bursts(windows)
    bracketed = pulse & (windows[:, :, 0] == 0) & (windows[:, :, -1] == 0)
    aligned = pulse[:, FUTURE]
    nearby = np.stack([bracketed[:, h-2:h+3].any(1) for h in FUTURE], axis=1)
    target = panel["issue"][mask, None] + np.asarray(FUTURE) * 60
    group = np.broadcast_to(panel["group"][mask, None], target.shape)
    labels = truth[:, ANCHORS[1:]]
    result = {}
    for name, use in (("burst", aligned), ("near_bracketed", nearby), ("heavy", labels >= 3)):
        scores = {}
        for model, mass in bars.items():
            p = mass[mask, 1:][use]
            scores[model] = dict(rps=rps(labels[use], p), heavy=float(p[:, 3:].sum(1).mean()))
        result[name] = dict(rows=int(use.sum()), targets=len(np.unique(target[use])),
                            groups=len(np.unique(group[use])), scores=scores)
    lead_scores = {}
    for j, h in enumerate(FUTURE):
        use = aligned[:, j]
        lead_scores[str(h)] = dict(rows=int(use.sum()), rps={
            model: rps(labels[use, j], mass[mask, j+1][use]) for model, mass in bars.items()})
    result["burst_by_lead"] = lead_scores
    result["burst_heavy_count"] = int((aligned & (labels >= 3)).sum())
    # Only anchors have a frozen map. Compare identical interpolation of translated anchors.
    prior = interpolate(panel, bars["total_center"])[mask]
    result["intermediate"] = {str(k * 5): [rps(truth[:, k], p[:, k]) for p in (prior, actual[mask])]
                              for k in range(13) if k not in ANCHORS}
    return result


def compare(root, bench, output):
    if checksum(root / "eval.npz") != PANEL_SHA256:
        raise ValueError("Unexpected Coast panel")
    with np.load(root / "eval.npz") as source, np.load(root / "out.npz") as replayed:
        panel, actual = dict(source), dict(replayed)
    baseline, _, _ = study.forecasts(panel)
    v7 = baseline["total_center"]
    with np.load(root / "reference.npz") as reference:
        scores = parity(panel, actual, reference["spatial"], v7)
        center = v7.copy()
        center[:, 1:3, 1:] = (1 - center[:, 1:3, :1]) * reference["wet_center"][:, :2]
    radar = v7.copy()
    radar[:, 1] = baseline["v7_projected"][:, 1]
    candidate = actual["candidate"][:, ANCHORS]
    bars = dict(total_center=v7, v7_radar=radar, half=baseline["half"],
                near68=baseline["half_near"], spatial=candidate, wet_center=center)
    with run_output(output) as out:
        result = dict(model=MODEL, max_absolute_error=scores)
        for name, split in (("frozen", 1), ("later", 2)):
            mask = panel["split"] == split
            issues = panel["issue"][mask].tolist()
            y, prev = map(np.asarray, observations(issues, panel["ticks"][mask]))
            metrics, losses = {}, {}
            for key, mass in bars.items():
                rows = mass[mask]
                submission = dict(CONTRACT, model="tapered80_" + key,
                                  issues=list(zip(issues, rows.tolist(), strict=True)))
                if key == "spatial" and split == 1:
                    save(out / "spatial.json", submission)
                score = report(submission, y, prev, issues)
                loss = ((rows.cumsum(2)[:, :, :4] - (y[..., None] <= np.arange(4))) ** 2).mean(2)
                losses[key] = loss.mean(1)
                metrics[key] = dict(rps=score["rps"], brier=score["brier"],
                                    leads=[score["by_lead"][str(h)]["rps"] for h in LEADS],
                                    dry=rps(y[:, 1:][y[:, 1:] == 0], rows[:, 1:][y[:, 1:] == 0]),
                                    wet=rps(y[:, 1:][y[:, 1:] > 0], rows[:, 1:][y[:, 1:] > 0]))
            comparisons = {k: paired(losses["spatial"] - losses[k], panel["group"][mask])
                           for k in losses if k != "spatial"}
            result[name] = dict(n=len(issues), metrics=metrics, paired=comparisons)
            result[name].update(diagnostics(panel, mask, bars, actual["candidate"]))
        decision = review(bench, out / "spatial", panel, panel["split"] == 2, candidate)
        if decision["candidate"]["model"] != MODEL:
            raise ValueError("Candidate identity mismatch")
        for name in ("status", "delta_rps", "benchmark_sha256", "metric_id", "target_id"):
            result[name] = decision[name]
        result["official_v7"] = decision["incumbent"]["rps"]
        result["refit"] = decision["decisions"]["leads"]
        save(out / "results.json", result)


if __name__ == "__main__":
    parser = benchmark_parser(__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.root, args.data / VERSION, args.output)
