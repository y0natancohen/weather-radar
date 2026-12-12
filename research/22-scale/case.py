"""Compare observed radar scales and gauge timing around a live +15-minute miss."""
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0,str(R / "16-forward"))
from shadow import forecast
sys.path.insert(0, str(R / "17-texture"))
import cases

MIN = timedelta(minutes=1)
F = R / "16-forward"
ISSUE = "20261208T0145Z"
CACHE = F / "cache/shadow"
RADII = (1, 3, 8, 16)


def read(path):
    return json.loads(path.read_bytes())


def gauge_trace():
    minutes = {}
    for path in sorted((F / "shadow").glob("*.json")):
        record = read(path)
        receipt = record["receipts"].get("gauge")
        if not receipt or not receipt["ok"]:
            continue
        raw = (CACHE / path.stem / "gauge.json").read_bytes()
        if sha256(raw).hexdigest() != receipt["sha256"]:
            raise ValueError(path)
        for row in json.loads(raw)["data"]["records"]:
            if row["sid"] != "299":
                raise ValueError("Unexpected gauge")
            mm = row["Rain_1_min"]
            if mm is None:
                continue
            stamp = datetime.fromisoformat(row["orig_winter_date"])
            if stamp in minutes and mm != minutes[stamp]:
                raise ValueError(f"Conflicting gauge observations at {stamp}")
            minutes[stamp] = mm
    return minutes


def motion_probe(stem):
    path = F / "shadow" / (stem + ".json")
    issue = read(path)
    truth = read(F / "shadow-verification" / path.name)["labels"]["15"]
    pred = issue["predictions"]["15"]
    frames = []
    for key in cases.input_stamps(issue["scan"]):
        frame = CACHE / stem / (key + ".png")
        if sha256(frame.read_bytes()).hexdigest() != issue["receipts"][key]["sha256"]:
            raise ValueError(f"Input digest differs {frame}")
        frames.append(cases.image_fields(frame))
    flow = cases.radar_projector._flow([frame[0] for frame in frames[-3:]])
    scores = {}
    for factor in (0, 0.5, 0.75, 1, 1.25):
        with patch.object(cases.radar_projector, "_flow", return_value=flow * factor):
            fe = cases.features(frames, [5])
        row = dict(scan=issue["scan"], horizon=15,
                   growth=float(fe["combined"][0,cases.Y,cases.X]),
                   live=float(fe["live"][0,cases.Y,cases.X]))
        scores[str(factor)] = float(forecast.storm.g.base([row], "finalist")[0])
    if abs(scores["1"]-pred["growth"]) > 1e-7:
        raise ValueError(f"Canonical speed differs for {stem}")
    return dict(issue=issue["issue"],target=pred["target"],observed_mm=truth["mm"],
                growth_probability_by_velocity_factor=scores)


def run():
    issue = read(F / "shadow" / (ISSUE + ".json"))
    pred = issue["predictions"]["15"]
    truth = read(F / "shadow-verification" / (ISSUE + ".json"))["labels"]["15"]
    target = datetime.fromisoformat(pred["target"])
    scan = datetime.strptime(issue["scan"], "%Y%m%d%H%M").replace(tzinfo=cases.ZONE)
    obs = gauge_trace()
    if target != datetime.fromisoformat(truth["target"]) or obs[target] != truth["mm"]:
        raise ValueError("Timing or rainfall mismatch")
    seq = []
    for dt in range(-15, 46, 5):
        t = scan + dt * MIN
        stamp = t.strftime("%Y%m%d%H%M")
        files = [*sorted(CACHE.glob("*/" + stamp + ".png")), R / "21-long/work/case" / (stamp + ".png")]
        file = next((p for p in files if p.is_file() and p.read_bytes().startswith(b"\x89PNG")), None)
        if file is None:
            raise ValueError(f"Missing case radar {stamp}")
        digest = sha256(file.read_bytes()).hexdigest()
        if dt <= 0 and digest != issue["receipts"][stamp]["sha256"]:
            raise ValueError(f"Issue frame did not match capture {stamp}")
        mask, rank = cases.image_fields(file)
        seq.append(dict(time=t.isoformat(), available_at_issue=dt <= 0, sha256=digest,
                        station_rank=int(rank[cases.CY,cases.CX]), gauge_mm=obs.get(t),
                        echo_fraction={str(r):float(mask[cases.DIST<=r].mean()) for r in RADII},
                        nearest_echo=cases.nearest(mask>0)))
    probes = [motion_probe(file.stem) for file in sorted((F / "shadow-verification").glob("*.json"))
              if "15" in read(file)["labels"]]
    factors = probes[0]["growth_probability_by_velocity_factor"]
    live_brier = {f:sum((p["growth_probability_by_velocity_factor"][f] - int(p["observed_mm"]>0))**2
                        for p in probes)/len(probes) for f in factors}
    out = dict(issue=issue["issue"], scan=issue["scan"], target=pred["target"], mm=truth["mm"],
               probabilities={k:v for k,v in pred.items() if k != "target"}, frames=seq,
               motion_probe=probes, verified_15min_brier_by_velocity_factor=live_brier,
               wet_minutes={t.isoformat():v for t,v in sorted(obs.items()) if scan-15*MIN <= t <= target+20*MIN and v>0})
    (HERE / "case.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__=="__main__":
    run()
