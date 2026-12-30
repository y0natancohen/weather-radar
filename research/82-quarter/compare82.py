"""Check served timelines against independent Phase 81 probabilities and rescore anchors."""

import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "81-wet-center"))
from models81 import BASES, fit
from score81 import calibration, loss, panels
from rain_target import rate_labels, rps
from replay_station import paired, review, save
from rps_score import CONTRACT, LEADS, VERSION, benchmark_parser, read_json, report
from run_output import run_output

MODEL = "quarter82_spatial"
SELECTED = "soft25_mean_through"
ANCHORS = [h // 5 for h in LEADS]
OTHER = [i for i in range(13) if i not in ANCHORS]
CONTROLS = BASES + ["prior_peak_through", "prior_mean_through"]


def parity(panel, actual, expected):
    np.testing.assert_array_equal(actual["issues"], panel["issue"])
    np.testing.assert_array_equal(actual["v7"][:, :, 0], actual["candidate"][:, :, 0])
    wet = 1 - expected[:, 1:3, :1]
    if (wet <= 0).any():
        raise ValueError("Cannot recover conditional shares for zero rain probability")
    conditional = expected[:, 1:3, 1:] / wet
    np.testing.assert_allclose(actual["rates"], conditional, rtol=0, atol=1e-7)
    result = {"rates": abs(actual["rates"] - conditional).max(axis=(0, 2)).tolist()}
    for key, target in (("v7", panel["mass"]), ("candidate", fit.interpolate(panel, expected))):
        np.testing.assert_allclose(actual[key], target, rtol=0, atol=1e-7)
        result[key] = abs(actual[key] - target).max(axis=(0, 2)).tolist()
    return result


def evaluate(panel, mask, forecasts, timeline, historical, out):
    issues, y, prev, slices, sizes, groups, calls = panels(panel, mask)
    metrics, losses = {}, {}
    for key, predictions in forecasts.items():
        p = predictions[mask]
        submission = dict(CONTRACT, model=key, issues=list(zip(issues, p.tolist(), strict=True)))
        if key == MODEL and (panel["split"][mask] == 1).all():
            save(out / "candidate.json", submission)
        score = report(submission, y, prev, issues)
        losses[key] = loss(p, y).mean(1)
        reference = historical["rows"][SELECTED if key == MODEL else key]
        np.testing.assert_allclose(score["rps"], reference["rps"], atol=1e-8, rtol=0)
        metrics[key] = dict(
            rps=score["rps"],
            brier=score["brier"],
            leads=[score["by_lead"][str(h)]["rps"] for h in LEADS],
            calibration=calibration(p[:, 1:], y[:, 1:]),
            slices={k: rps(y[:, 1:][use], p[:, 1:][use]) for k, use in slices.items()},
        )
    ticks = panel["ticks"][mask]
    indices = np.arange(len(ticks))[:, None] * ticks.shape[1] + 2 + np.array(OTHER) * 5
    truth = rate_labels(ticks.ravel() / 10, indices.ravel()).reshape(indices.shape)
    mids = {}
    for key in ("v7", MODEL):
        # The incumbent's native classes require the same rate translation at both endpoints.
        p = timeline if key == MODEL else fit.interpolate(panel, forecasts[key])
        errors = loss(p[mask][:, OTHER], truth)
        mids[key] = dict(
            mean=float(errors.mean()),
            leads=dict(zip(map(str, np.array(OTHER) * 5), errors.mean(0).tolist(), strict=True)),
        )
    return dict(
        n=len(issues),
        metrics=metrics,
        intermediate=mids,
        cases=sizes,
        decisions=calls,
        paired={key: paired(losses[MODEL] - losses[key], groups) for key in CONTROLS},
    )


def compare(root, bench, out):
    if fit.checksum(root / "eval.npz") != fit.PANEL_SHA256:
        raise ValueError("Unexpected Coast panel")
    with np.load(root / "eval.npz") as data, np.load(root / "replayed.npz") as replayed:
        panel, actual = dict(data), dict(replayed)
    with np.load(root / "fits/forecasts.npz") as forecasts:
        bars = {k: forecasts[k] for k in CONTROLS}
        errors = parity(panel, actual, forecasts[SELECTED])
    history = read_json(R / "81-wet-center/results.json")[0]
    archive, digest = read_json(bench / "benchmark.json")
    if digest != history["benchmark_sha256"]:
        raise ValueError("Benchmark changed")
    np.testing.assert_array_equal(
        bars["v7"][panel["split"] == 1], [p for _, p in archive["incumbent"]["issues"]]
    )
    bars[MODEL] = actual["candidate"][:, ANCHORS]
    result = dict(model=MODEL, max_absolute_error=errors)
    for name, split in (("benchmark", 1), ("cutoff_fit", 2)):
        result[name] = evaluate(panel, panel["split"] == split, bars, actual["candidate"], history[name], out)
    decision = review(bench, out / "candidate", panel, panel["split"] == 2, bars[MODEL])
    if decision["candidate"]["model"] != MODEL:
        raise ValueError("Candidate identity mismatch")
    for name in ("status", "delta_rps", "benchmark_sha256", "metric_id", "target_id"):
        result[name] = decision[name]
    result["official_v7"] = decision["incumbent"]["rps"]
    if "decisions" in decision:
        result["refit"] = decision["decisions"]["leads"]
    save(out / "results.json", result)


if __name__ == "__main__":
    parser = benchmark_parser(__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with run_output(args.output) as destination:
        compare(args.root, args.data / VERSION, destination)
