"""Run the registered secondary +5 test on the outcome-unselected April calendar."""
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "07-point"))
from predictors import FMT, TZ, X, Y, features, input_stamps, radar_image
from judge_point import gain_intervals
from observations import load_minutes
import trial

LOCK_SHA256 = "cd9f059e5f0ca8c08ed1ebe404cb2ce70a23e7d4d49f984f47aea5a8d1e18446"
START = datetime(2025, 4, 1, tzinfo=TZ)
MINUTE = timedelta(minutes=1)


def schedule():
    out = {}
    for day in range(28):
        for slot in range(6):
            scan = (START + timedelta(days=day, hours=slot*4+1, minutes=5*((day+slot)%12))).strftime(FMT)
            out[scan] = list(input_stamps(scan))
    return out


def radar_fields(stamps):
    frames = [radar_image(HERE / "cache/radar" / (s + ".png")) for s in stamps]
    if any(frame is None for frame in frames):
        raise ValueError(f"Accepted radar frame could not be decoded: {stamps}")
    if not any(mask.any() for mask, rank in frames):
        return dict(growth=0., live=0., lag5=0.)
    data = features(frames, (2, 3))
    return dict(growth=float(data["combined"][1, Y, X]), lag5=float(data["combined"][0, Y, X]),
                live=float(data["live"][1, Y, X]))


def main():
    cv2.setNumThreads(1)
    lock_file = HERE / "lock.json"
    if hashlib.sha256(lock_file.read_bytes()).hexdigest() != LOCK_SHA256:
        raise ValueError("Model lock differs from the secondary registration")
    manifest_file = HERE / "archive-manifest.json"
    manifest = json.loads(manifest_file.read_text())
    planned = schedule()
    if planned != manifest["schedule"]:
        raise ValueError("Archive schedule differs from the registered schedule")
    accepted = set(manifest["accepted"])
    if len(accepted) != manifest["supported"] or not accepted.issubset(planned):
        raise ValueError("Invalid accepted origins")
    gauge_cache = HERE / "cache/gauge"
    for name, digest in manifest["gauge_sha256"].items():
        if hashlib.sha256((gauge_cache/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Gauge archive changed: {name}")
    if {p.name for p in gauge_cache.glob("minute-*.json.gz")} != set(manifest["gauge_sha256"]):
        raise ValueError("Gauge cache and manifest disagree")
    obs = load_minutes(cache=gauge_cache) if manifest["gauge_sha256"] else {}
    lock = json.loads(lock_file.read_text())
    rows = []
    history_ok = []
    observed = []
    audit = []
    for scan, frames in planned.items():
        issue = trial.gauge.issue_time(scan)
        target = issue + 5*MINUTE
        history = all(issue - (20+j)*MINUTE in obs for j in range(60))
        label = target in obs
        if history:
            history_ok.append(scan)
        if label:
            observed.append(scan)
        audit.append(dict(scan=scan, radar=scan in accepted, target_observed=label, wet=bool(obs[target]>0) if label else None, gauge_history=history))
        if label and scan in accepted:
            rows.append(dict(scan=scan, target=target.astimezone(TZ).isoformat(), w=1, horizon=5,
                             y=int(obs[target] > 0), **radar_fields(frames)))
    paired = {r["scan"] for r in rows}
    report = dict(lock_sha256=LOCK_SHA256, archive_sha256=hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
                  scheduled=len(planned), radar=len(accepted), target_observed=len(observed),
                  wet_among_all_observed=sum(r["wet"] is True for r in audit),
                  wet_without_radar=sum(r["wet"] is True and not r["radar"] for r in audit),
                  gauge_history=len(history_ok), radar_and_history=len(accepted.intersection(history_ok)),
                  label_and_history=len(set(observed).intersection(history_ok)),
                  paired=len(paired), all_three=len(paired.intersection(history_ok)), audit=audit)
    if rows:
        pred = dict(growth=trial.gauge.base(rows, "finalist"), live=trial.gauge.base(rows, "reference"),
                    challenger=trial.predict(rows, lock, obs, delay=20))
        features_matrix, supported = trial.matrix(rows, obs, delay=20)
        if supported.sum() != report["all_three"]:
            raise ValueError("Gauge history coverage mismatch")
        metrics = trial.gauge.evaluate(rows, pred, supported, obs)
        y = np.array([r["y"] for r in rows])
        losses = np.column_stack([np.ones(len(rows))]+[(pred[k]-y)**2 for k in ("growth","live","challenger")])
        blocks = np.zeros((14,4))
        day_groups = [(datetime.fromisoformat(r["target"]).date()-START.date()).days//2 for r in rows]
        np.add.at(blocks, day_groups, losses)
        gains = gain_intervals([blocks])
        metrics["gain_vs_growth"] = gains["reference"]
        metrics["gain_vs_live"] = gains["climatology"]
        support = metrics["wet_days"] >= 5 and all(g["ci"][0] > 0 for g in gains.values())
        report.update(metrics=metrics, secondary_supported=support,
                      predictions=[dict(**row, **{key+"_p": float(p[i]) for key, p in pred.items()})
                                   for i, row in enumerate(rows)])
    else:
        report.update(metrics=None, secondary_supported=False, predictions=[])
    (HERE / "five-minute.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
