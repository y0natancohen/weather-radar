"""Compare issue-time echo conditioning with v7 and fixed station calibration."""
from pathlib import Path

import numpy as np

import radar_fit as radar
import replay_station as base
from rps_score import LEADS, VERSION, benchmark_parser, read_json
from run_output import run_output
from rain_target import RATE_THRESHOLDS, rps


def forecasts(panel):
    archive = radar.projections()
    # The matched panel stores square roots. Compare the common issues before
    # transferring the historical rank coefficients to receipt-time inputs.
    overlap, i, j = np.intersect1d(panel["issue"] // 60, archive[:, 0], return_indices=True)
    if len(overlap) != 244:
        raise ValueError("Unexpected projection overlap")
    np.testing.assert_allclose(panel["x"][i, :12] ** 2, archive[j, 1:], atol=5e-7, rtol=0)
    issues, lead, weights, x, labels = radar.training(archive)
    if issues.max() + 62 >= panel["issue"].min() // 60 - 25:
        raise ValueError("Overlapping radar training and evaluation periods")
    v7 = panel["mass"][:, [h // 5 for h in LEADS]]
    station = base.station_mass(panel["issue"], v7)
    fitted = base.fits()
    bars, native, half = base.forecasts(v7, station, fitted)
    bridge = read_json(base.BENCH / "v7-rate-map.json")[0]
    matrix = np.array([bridge[str(h)] for h in LEADS])
    control = np.array([base.release.predictor.CHAMPION.station_shares[h] for h in base.FUTURE])
    converted = np.einsum("hi,hij->hj", control, matrix[1:, 1:, 1:])
    full = {key: np.array([fitted["complete"][h][key] for h in base.FUTURE])
            for key in ("total", "rate")}
    priors = {"v7": control, "half": np.array([half[h] for h in base.FUTURE]), **full}
    output = {key: bars[key] for key in ("total_center", "half", "total_complete", "rate_complete")}
    totals = {key: native[key] for key in output if key in native}
    params = {
        target + "_" + view: radar.fit(x, lead, labels[target], weights, full[target], cols)
        for target in full
        for view, cols in [("projected", (0,)), ("now", (1,)), ("both", (0, 1))]
    }
    test = radar.signals(panel["x"])
    for source, shares in priors.items():
        target = "rate" if source == "rate" else "total"
        for view in ("projected", "now", "both"):
            key = f"{source}_{view}"
            adjusted = radar.predict(shares, test, params[target + "_" + view])
            if target == "rate":
                output[key] = base.replace_station(bars["total_center"], station, converted, adjusted)
            else:
                totals[key] = base.replace_station(v7, station, control, adjusted)
                output[key] = np.einsum("nhi,hij->nhj", totals[key], matrix)
    for key, strength in {"half_near": [1, 0, 0], "half_decay": [1, .5, .25]}.items():
        totals[key] = taper(totals["half"], totals["half_projected"], strength)
        output[key] = np.einsum("nhi,hij->nhj", totals[key], matrix)
    return output, totals, params


def taper(fixed, conditioned, strength):
    mixed = fixed.copy()
    mixed[:, 1:] += np.asarray(strength)[:, None] * (conditioned[:, 1:] - fixed[:, 1:])
    return mixed


def bursts(ticks):
    heavy = (ticks / 10 >= RATE_THRESHOLDS[1]).sum(-1)
    return np.isin(heavy, [1, 2]) & (ticks == 0).any(-1)


def burst_report(panel, mask, bars):
    ticks = panel["ticks"][mask]
    future = ticks[:, np.asarray(base.FUTURE)[:, None] + np.arange(5)]
    y = np.asarray(base.observations(panel["issue"][mask].tolist(), ticks)[0])[:, 1:]
    use = bursts(future)
    return dict(n=int(use.sum()), peak_heavy=int((y[use] >= 3).sum()),
                heavy_with_two_or_fewer_wet=int(((y >= 3) & ((future > 0).sum(-1) <= 2)).sum()),
                rps={name: rps(y[use], p[mask, 1:][use]) for name, p in bars.items()})


def run(source, bench, destination):
    if base.checksum(source) != base.PANEL_SHA256:
        raise ValueError("Unexpected Coast replay")
    with np.load(source) as file:
        panel = dict(file)
    benchmark, cutoff_fit = panel["split"] == 1, panel["split"] == 2
    bars, native, params = forecasts(panel)
    reference = read_json(bench / "benchmark.json")[0]["incumbent"]
    np.testing.assert_array_equal(bars["total_center"][benchmark], [p for _, p in reference["issues"]])
    pairs = [(name, "half") for name in bars if name not in ("total_center", "half")]
    with run_output(destination) as out:
        primary = base.analyze(panel, bars, native, benchmark, out, prefix="radar77_", pairs=pairs)
        check = base.analyze(panel, bars, native, cutoff_fit, None, prefix="radar77_", pairs=pairs)
        primary["bursts"] = burst_report(panel, benchmark, bars)
        check["bursts"] = burst_report(panel, cutoff_fit, bars)
        for name, mass in bars.items():
            decision = base.review(bench, out / name, panel, cutoff_fit, mass)
            row = primary["metrics"][name]
            if row["rps"] != decision["candidate"]["rps"]:
                raise ValueError("Official and replay RPS differ")
            row["status"] = decision["status"]
        base.save(out / "results.json", dict(parameters=params, benchmark=primary, cutoff_fit=check))


if __name__ == "__main__":
    parser = benchmark_parser(__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.panel, args.data / VERSION, args.output)
