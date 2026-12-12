"""Compare two-frame dense motion and Lucas–Kanade on fixed daily radar cases."""
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from judge import compare, metrics, safe
from models import CENTRAL, GRID, GX, GY, counts, cv2, image_fields
from prepare import DATA, LEADS, ROOT, stamps
from round2_variants import _flow, _sample
from study import HOME, clean

OUT = ROOT / "03-motion"
INC = "lk"


def velocity(kind, past):
    def frame(scan):
        raw = scan[0] * 255 if kind == "mask" else np.minimum(255, scan[1] * 16)
        return cv2.GaussianBlur(raw.astype(np.uint8), (0, 0), 1)
    before, current = [frame(s) for s in past[-2:]]
    if not before.any() and not current.any():
        return np.zeros((2, *before.shape), np.float32)
    tracker = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow = tracker.calc(before, current, None)
    return np.clip(flow.transpose(2, 0, 1), -10, 10)


def score(job):
    stamp, arms = job
    cv2.setNumThreads(1)
    t = datetime.fromisoformat(stamp)
    scans = [image_fields(DATA / s.strftime("%Y%m%d%H%M.png")) for s in stamps(t)]
    past = scans[:4]
    curr = past[-1][0].astype(np.float32)
    lk = _flow([scan[0] for scan in past[-3:]])
    grid = np.arange(GRID[0] - 8, GRID[-1] + 9, dtype=np.float32)
    other = {}
    scores = []
    for arm in arms:
        flow = lk
        if arm != INC:
            kind = arm.split("-")[0]
            if kind not in other:
                other[kind] = velocity(kind, past)
            flow = other[kind] if arm == kind else (lk + other[kind]) * 0.5
        x, y = np.meshgrid(grid, grid)
        leads = []
        for lead in range(1, 13):
            vx, vy = [_sample(v, x, y) for v in flow]
            x -= vx
            y -= vy
            if lead in LEADS:
                prob = cv2.GaussianBlur(_sample(curr, x, y), (0, 0), 2)[8:-8, 8:-8]
                obs = scans[4 + LEADS.index(lead)][0][GY, GX]
                leads.append(counts(prob >= .35, prob, obs, HOME))
        scores.append(leads)
    return stamp, scores


def run(stage, arms, accepted_file):
    source = json.loads((ROOT / "02-results" / accepted_file).read_text())
    start = datetime.fromisoformat(source["spec"]["start"])
    daily = np.zeros((len(arms), 28, len(LEADS), 3, 5))
    dates = source["meta"]["accepted"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for stamp, scores in pool.map(score, [(t, arms) for t in dates], chunksize=4):
            daily[:, (datetime.fromisoformat(stamp) - start).days] += scores
    expected = source["arms"]["lk:2:0.35"]["days"]
    np.testing.assert_allclose(daily[0], expected, rtol=1e-8, atol=1e-8)
    result = {arm: dict(metrics=metrics(days), delta=compare(days,daily[0]), days=days.tolist())
              for arm, days in zip(arms, daily)}
    (OUT / (stage + ".json")).write_text(json.dumps(clean(result), allow_nan=False))
    print(stage, {arm: row["delta"] for arm,row in result.items()}, flush=True)
    return result


if __name__ == "__main__":
    arms = [INC, "mask", "rank", "mask-blend", "rank-blend"]
    dev = run("development", arms, "01-footprint.json")
    feasible = [a for a in arms[1:] if safe(dev[a]["delta"])]
    if feasible:
        finalist = max(feasible, key=lambda a: dev[a]["delta"]["gain15"])
        run("selection", [INC, finalist], "03-selection.json")
