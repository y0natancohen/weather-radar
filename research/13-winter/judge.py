"""Evaluate the frozen +5 model on paired winter forecasts under two sampling designs."""
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PHASE = HERE.parent / "12-departure"
sys.path.insert(0, str(PHASE))
from five_minute import LOCK_SHA256, TZ, X, Y, features, gain_intervals, input_stamps, load_minutes, radar_image, trial

START = date(2025, 1, 5)
END = date(2025, 3, 2)
MINUTE = timedelta(minutes=1)


def field(scan):
    frames = [radar_image(HERE / "cache/radar" / f"{stamp}.png") for stamp in input_stamps(scan)]
    if len(frames) != 4 or any(frame is None for frame in frames):
        raise ValueError(f"Invalid supported frames at {scan}")
    if not any(mask.any() for mask, _ in frames):
        return dict(growth=0., lag5=0., live=0.)
    projection = features(frames, (2, 3))
    return dict(growth=float(projection["combined"][1, Y, X]),
                lag5=float(projection["combined"][0, Y, X]),
                live=float(projection["live"][1, Y, X]))


def target(scan):
    return trial.gauge.issue_time(scan) + 5*MINUTE


def panel(data, name, lock, obs):
    selected = [r for r in data if r[name]]
    verified = [r for r in selected if r["y"] is not None]
    rows = [dict(r, w=float(r["weight"]) if name=="weighted" else 1.)
            for r in verified if r["supported"]]
    report = dict(scheduled=len(selected), target_observed=len(verified), radar_supported=sum(
        r["supported"] for r in selected), paired=len(rows), wet_before_radar=sum(r["y"] for r in verified),
        rainy_dates_before_radar=len({target(r["scan"]).astimezone(TZ).date() for r in verified if r["y"]}))
    if not rows:
        return dict(**report, metrics=None)
    pred = dict(growth=trial.gauge.base(rows, "finalist"), live=trial.gauge.base(rows, "reference"),
                challenger=trial.predict(rows, lock, obs, delay=20))
    _, usable = trial.matrix(rows, obs, 20)
    summary = trial.gauge.evaluate(rows, pred, usable, obs)
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows])
    day = [target(r["scan"]).astimezone(TZ).date() for r in rows]
    if not all(START <= d < END for d in day):
        raise ValueError("Target outside registered period")
    losses = {k:(p-y)**2 for k,p in pred.items()}
    blocks = np.zeros((28, 4))
    columns = np.column_stack([np.ones(len(y)), *(losses[k] for k in ("growth", "live", "challenger"))])
    np.add.at(blocks, [(d-START).days//2 for d in day], w[:,None]*columns)
    gains = gain_intervals([blocks])
    summary["gain_vs_growth"] = gains["reference"]
    summary["gain_vs_live"] = gains["climatology"]
    edges = np.array([0., .01, .025, .05, .1, .2, .4, .6, .8, 1.])
    for key, p in pred.items():
        calibration = []
        for lo, hi in zip(edges, edges[1:]):
            mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
            if mask.any():
                calibration.append(dict(lower=lo, upper=hi, n=int(mask.sum()), weight=float(w[mask].sum()),
                                        mean_forecast=float(np.average(p[mask], weights=w[mask])),
                                        observed=float(np.average(y[mask], weights=w[mask]))))
        summary["scores"][key]["reliability_bins"] = calibration
    trend = np.array([r["growth"]-r["lag5"] for r in rows])
    groups = {"falling_echo":trend < -.05, "rising_echo":trend > .05, "little_change":abs(trend)<=.05}
    groups.update({"wet":y==1,"dry":y==0,"missing_gauge_history":~usable})
    gain = losses["growth"]-losses["challenger"]
    summary["sampling_strata"] = {
        k:dict(selected=sum(r["stratum"] == k for r in verified),
               supported=sum(r["stratum"] == k for r in rows))
        for k in sorted({r["stratum"] for r in verified})}
    if name == "weighted":
        design_se = {}
        for reference in ("growth", "live"):
            difference = losses[reference]-losses["challenger"]
            center = np.average(difference, weights=w)
            variance = (w*w-w) @ ((difference-center)**2) / w.sum()**2
            design_se[reference] = float(np.sqrt(variance))
        summary["bernoulli_design_se_absolute_gain"] = design_se
    total = w @ gain
    day_skill = {}
    for d in sorted(set(day)):
        keep = np.array(day) != d
        error = w[keep] @ losses["growth"][keep]
        if error > 0:
            day_skill[d.isoformat()] = float((w[keep] @ gain[keep]) / error)
    if day_skill:
        summary["single_day_influence"] = dict(
            sign_flips=int(sum(s*total < 0 for s in day_skill.values())),
            min_skill=min(day_skill.values()), max_skill=max(day_skill.values()),
            min_skill_omitted_day=min(day_skill, key=day_skill.__getitem__),
            max_skill_omitted_day=max(day_skill, key=day_skill.__getitem__))
    leave_one_out = (total - w*gain) / (w.sum()-w) if len(rows) > 1 else None
    if leave_one_out is not None:
        summary["single_case_influence"] = dict(
            sign_flips=int(np.count_nonzero(leave_one_out * total < 0)),
            min_leave_one_out_gain=float(leave_one_out.min()),
            max_leave_one_out_gain=float(leave_one_out.max()))
    summary["groups"] = {k:dict(n=int(mask.sum()),wet=int(y[mask].sum()),weighted_gain=float(
        w[mask] @ gain[mask]/w.sum())) for k,mask in groups.items()}
    summary["wet_day_comparisons"] = {
        d.isoformat():float(np.average(gain[np.array(day)==d],weights=w[np.array(day)==d]))
        for d in sorted(set(d for d,r in zip(day,rows) if r["y"]))}
    for case in summary["cases"].values():
        i = [r["scan"] for r in rows].index(case["scan"])
        case.update(stratum=rows[i]["stratum"], projected_change=float(trend[i]),
                    gauge_history=bool(usable[i]), contribution=float(w[i]*gain[i]/w.sum()))
    return dict(**report, metrics=summary)


def main():
    cv2.setNumThreads(1)
    lockpath = PHASE / "lock.json"
    if hashlib.sha256(lockpath.read_bytes()).hexdigest() != LOCK_SHA256:
        raise ValueError("Model differs from secondary lock")
    lock = json.loads(lockpath.read_text())
    path = HERE / "manifest.json"
    manifest = json.loads(path.read_text())
    data = manifest["rows"]
    gauge_dir = HERE / "cache/gauge"
    digests = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in gauge_dir.glob("minute-*.json.gz")}
    if digests != manifest["gauge_sha256"]:
        raise ValueError("Gauge cache differs from manifest")
    if len({r["scan"] for r in data})!=len(data):
        raise ValueError("Duplicate verification scan")
    obs = load_minutes(cache=gauge_dir)
    for r in data:
        actual = obs.get(target(r["scan"]))
        if (int(actual > 0) if actual is not None else None) != r["y"]:
            raise ValueError(f"Verification target mismatch at {r['scan']}")
        if r["weighted"] and not (r["weight"] is not None and r["weight"] >= 1):
            raise ValueError("Missing or invalid sampling weight")
        if r["supported"] and r["y"] is not None:
            r.update(horizon=5, **field(r["scan"]))
    panels = {k:panel(data, k, lock, obs) for k in ("weighted","calendar")}
    counts = manifest["counts"]
    if panels["calendar"]["target_observed"] != counts["calendar_clock"] - counts.get("calendar_missing_target", 0):
        raise ValueError("Calendar target coverage does not reconcile with clock schedule")
    panels["calendar"]["scheduled"] = counts["calendar_clock"]
    wet,cal = (panels[k]["metrics"] for k in ("weighted","calendar"))
    checks = dict(wet_dates=wet is not None and wet["wet_days"] >= 5,
                  positive_intervals=wet is not None and all(wet[k]["ci"][0] > 0 for k in ("gain_vs_growth","gain_vs_live")),
                  calendar_no_clear_loss=cal is not None and all(cal[k]["ci"][1] >= 0 for k in ("gain_vs_growth","gain_vs_live")))
    output = dict(lock_sha256=LOCK_SHA256, manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  population=counts, panels=panels, secondary_checks=checks, secondary_supported=all(checks.values()))
    (HERE / "scores.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
