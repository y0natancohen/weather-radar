"""Isolate station wet-class calibration in the four-anchor v7 forecast."""
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from station_fit import RESEARCH, fit, training_windows

sys.path.insert(0, str(RESEARCH / "70-dual-hour"))
import decision70 as release
from freeze_rate import PANEL_SHA256, observations
from promote import prepare
from rain_target import labels, rps
from rps_score import CONTRACT, LEADS, VERSION, benchmark_parser, report, read_json
from run_output import run_output
from score import checksum, read_values

BENCH = RESEARCH / "coast-benchmark"
FUTURE = LEADS[1:]


def station_mass(issue, v7):
    source = release.HERE / "lead60.npz"
    if checksum(source) != release.read(release.HERE / "decision.json")["features"]:
        raise ValueError("Changed Phase 70 replay")
    with np.load(source) as file:
        data = dict(file)
    motion = read_values(release.study.MOTION / "predictions.csv.gz", "p_rain")
    times = sorted({stamp for stamp, h in motion})
    benchmark = np.array([[motion[t, h] for h in FUTURE] for t in times])
    early = [int(datetime.fromisoformat(t).timestamp()) for t in times]
    np.testing.assert_array_equal(early, data["times"])
    _, cutoff_fit, recent, blend30, _, _, radar60 = release.extended(data, release.latest(data))
    np.testing.assert_array_equal(np.r_[early, cutoff_fit], issue)
    wet = np.vstack((benchmark, recent))
    model = release.predictor
    p30 = np.r_[model.wet30(benchmark[:, 1], data["base"][:, 1]), blend30]
    p60 = model.wet60(wet[:, 2], np.r_[data["forecast"], radar60])
    np.testing.assert_allclose(np.column_stack([wet[:, 0], p30, p60]),
                               1 - v7[:, 1:, 0], atol=1e-12, rtol=0)
    return wet * [1, 1 - model.REGIONAL_WEIGHT_30, 1 - model.REGIONAL_WEIGHT_60]


def fits():
    rows = list(training_windows())
    original = [row for row, historical in rows if historical]
    full = [row for row, _ in rows]
    return {
        "center": fit(original, center_only=True),
        "window": fit(original),
        "complete": fit(full),
    }


def replace_station(mass, station, original, updated):
    # Replace unconditional wet-class mass. This leaves the regional forecast,
    # Now and every rain probability intact even when the experts disagree.
    result = mass.copy()
    result[:, 1:, 1:] += station[..., None] * (updated - original)
    return result


def forecasts(v7, station, fitted):
    matrix = release.read(BENCH / "v7-rate-map.json")
    bridge = np.array([matrix[str(h)] for h in LEADS])
    control = np.array([release.predictor.CHAMPION.station_shares[h] for h in FUTURE])
    native = {"total_center": v7}
    parameters = {}
    for gate, params in fitted.items():
        shares = np.array([params[h]["total"] for h in FUTURE])
        if gate == "center":
            np.testing.assert_allclose(shares, control, rtol=0, atol=1e-15)
            continue
        parameters["total_" + gate] = shares
    parameters["half"] = (control + parameters["total_complete"]) / 2
    for name, shares in parameters.items():
        native[name] = replace_station(v7, station, control, shares)
    results = {k: np.einsum("nhi,hij->nhj", bar, bridge) for k, bar in native.items()}
    translated = np.einsum("hi,hij->hj", control, bridge[1:, 1:, 1:])
    for gate, params in fitted.items():
        shares = np.array([params[h]["rate"] for h in FUTURE])
        results["rate_" + gate] = replace_station(results["total_center"], station, translated, shares)
    return results, native, dict(zip(FUTURE, parameters["half"].tolist(), strict=True))


def candidate_predictor(shares):
    # Keep the unapproved parameters local to this replay instance.
    model = release.predictor
    if set(shares) != set(FUTURE) or not all(model.distribution(x) for x in shares.values()):
        raise ValueError("Invalid conditional station probabilities")
    config = release.read(RESEARCH / "unified/champion-v7.json")
    candidate = model.StationGridPredictor(dict(config, model="station76_half"))
    candidate.station_shares = {h: row.copy() for h, row in shares.items()}
    return candidate


def paired(delta, groups):
    unique, index, size = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.bincount(index, weights=delta)
    # Overlapping forecasts must stay together when resampling storm and dry-day groups.
    draws = np.random.default_rng(76).multinomial(len(unique), np.ones(len(unique)) / len(unique), 10000)
    interval = np.quantile((draws @ sums) / (draws @ size), [0.025, 0.975])
    omitted = (sums.sum() - sums) / (len(delta) - size)
    return dict(delta=float(delta.mean()), interval=interval.tolist(),
                omit_storm={str(g): float(d) for g, d in zip(unique, omitted, strict=True) if g > 0})


def analyze(panel, bars, native, mask, destination, *, prefix="station76_", pairs=None):
    issues = panel["issue"][mask].tolist()
    ticks = panel["ticks"][mask]
    y, previous = map(np.array, observations(issues, ticks))
    centers = np.array(LEADS) + 2
    total = labels(ticks.ravel() / 10, (np.arange(len(ticks))[:, None] * 65 + centers).ravel())
    group = panel["group"][mask]
    summary, losses = {}, {}
    center_wet = ticks[:, centers] > 0
    wet = y > 0
    slices = dict(dry=~wet, center=center_wet, off_center=wet & ~center_wet, heavy_plus=y >= 3)
    for name, all_rows in bars.items():
        mass = all_rows[mask]
        np.testing.assert_array_equal(mass[:, 0], bars["total_center"][mask, 0])
        np.testing.assert_array_equal(mass[:, :, 0], bars["total_center"][mask, :, 0])
        submission = dict(CONTRACT, model=prefix + name,
                          issues=list(zip(issues, mass.tolist(), strict=True)))
        metrics = report(submission, y, previous, issues)
        if destination is not None:
            save(destination / (name + ".json"), submission)
        losses[name] = ((mass.cumsum(2)[:, :, :4] - (y[..., None] <= np.arange(4))) ** 2).mean(2)
        np.testing.assert_allclose(losses[name].mean(), metrics["rps"], atol=1e-14, rtol=0)
        future = mass[:, 1:, 2:].sum(2)
        summary[name] = dict(
            rps=metrics["rps"], by_lead=[metrics["by_lead"][str(h)]["rps"] for h in LEADS],
            brier=metrics["brier"], moderate_forecast=future.mean(0).tolist(),
            future_slices={key: float(losses[name][:, 1:][use[:, 1:]].mean())
                           for key, use in slices.items()},
        )
        if name in native:
            summary[name]["native_total_rps"] = rps(total.reshape(y.shape), native[name][mask])
    comparisons = {
        name: paired((value - losses["total_center"]).mean(1), group)
        for name, value in losses.items() if name != "total_center"
    }
    if pairs is None:
        pairs = [("rate_window", "rate_center")]
    for candidate, reference in pairs:
        comparisons[f"{candidate}_vs_{reference}"] = paired(
            (losses[candidate] - losses[reference]).mean(1), group
        )
    return dict(n=len(issues), moderate_observed=(y[:, 1:] >= 2).mean(0).tolist(),
                future_counts={k: int(v[:, 1:].sum()) for k, v in slices.items()},
                wet_groups=np.unique(group[wet[:, 1:].any(1)]).tolist(),
                metrics=summary, paired=comparisons)


def save(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def review(bench, path, panel, cutoff_fit, mass):
    submission = path.with_suffix(".json")
    issues = panel["issue"][cutoff_fit].tolist()
    minutes = {}
    for t, row in zip(issues, panel["ticks"][cutoff_fit].tolist(), strict=True):
        for offset, value in enumerate(row, -2):
            if minutes.setdefault(t + offset * 60, value / 10) != value / 10:
                raise ValueError("Conflicting gauge reading")
    archive = dict(model=read_json(submission)[0]["model"], target_id=CONTRACT["target_id"],
                   benchmark_sha256=checksum(submission), leads=list(LEADS),
                   issues=list(zip(issues, (1 - mass[cutoff_fit, :, 0]).tolist(), strict=True)),
                   minutes=sorted(minutes.items()), holdout_start=None)
    file = path.with_suffix(".json.gz")
    file.write_bytes(gzip.compress(json.dumps(archive).encode(), mtime=0))
    result = prepare(bench, file, submission)
    save(path.with_suffix(".review.json"), result)
    return result


def run(source, bench, destination):
    if checksum(source) != PANEL_SHA256:
        raise ValueError("Unexpected Coast replay")
    with np.load(source) as file:
        panel = {name: file[name] for name in ("issue", "mass", "split", "group", "ticks")}
    benchmark, cutoff_fit = panel["split"] == 1, panel["split"] == 2
    v7 = panel["mass"][:, [h // 5 for h in LEADS]]
    fitted = fits()
    bars, native, candidate = forecasts(v7, station_mass(panel["issue"], v7), fitted)
    reference = read_json(bench / "benchmark.json")[0]["incumbent"]
    np.testing.assert_array_equal(bars["total_center"][benchmark], [p for _, p in reference["issues"]])
    with run_output(destination) as out:
        primary = analyze(panel, bars, native, benchmark, out)
        check = analyze(panel, bars, native, cutoff_fit, None)
        for name, mass in bars.items():
            decision = review(bench, out / name, panel, cutoff_fit, mass)
            row = primary["metrics"][name]
            if row["rps"] != decision["candidate"]["rps"]:
                raise ValueError("Official and replay RPS differ")
            row["status"] = decision["status"]
        save(out / "results.json", dict(fitted=fitted, half_shares=candidate, benchmark=primary, cutoff_fit=check))


if __name__ == "__main__":
    parser = benchmark_parser(__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.panel, args.data / VERSION, args.output)
