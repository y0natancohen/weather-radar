"""Secondary radar-only replay of the dated receipt ledger."""

import base64
import gzip
import io
import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from learned import HERE, REF, STEPS, features, infer
from measure import CONTROLS, save
from radar_inputs import digest

sys.path.insert(0, str(REF))
import fields
import replay
import tracker_benchmark as benchmark

from research.models import image_fields


def available(radar):
    # This ledger contains one revision per timestamp. A revised feed needs a
    # separate choice of verifying edition before it can enter this comparison.
    if any(len(revs) != 1 for revs in radar.values()):
        raise ValueError("Expected one revision per scan")
    for t in sorted(radar):
        past = tuple(t - lag for lag in (900, 600, 300, 0))
        if all(s in radar and radar[s][0][0] <= t + 600 for s in past):
            yield t, past


def run(file):
    raw = file.read_bytes()
    ledger = json.loads(gzip.decompress(raw))
    radar = {int(t): v for t, v in ledger["radar"].items()}

    @lru_cache(64)
    def read(t):
        sha = radar[t][0][1]
        b = base64.b64decode(ledger["images"][sha], validate=True)
        if digest(b) != sha:
            raise ValueError("Invalid receipt image")
        return image_fields(io.BytesIO(b))

    cv2.setNumThreads(1)
    choice = json.loads((HERE / "selection.json").read_text())
    arms = (HERE / "arms.json").read_bytes()
    if digest(arms) != choice["arms_sha256"]:
        raise ValueError("Frozen configurations changed")
    primary = choice["primary"]
    methods = list(CONTROLS)
    if primary not in methods:
        methods.append(primary)
        model = json.loads(arms)[primary]
    counts = np.zeros(3, int)
    totals = np.zeros((len(methods), 3, fields.SIZE))
    eligible = list(available(radar))
    for t, past in eligible:
        frames = [read(k) for k in past]
        predictions = [(p, r) for p, r, _ in replay.predict(frames, CONTROLS, STEPS)]
        if primary not in CONTROLS:
            p, r = infer(features(frames), model)
            predictions.append(((p >= model["cut"]).astype(np.float32), r))
        for j, step in enumerate(STEPS):
            if t + step * 300 not in radar:
                continue
            truth = read(t + step * 300)[1][123:205, 123:205]
            for row, (p, r) in zip(totals, predictions, strict=True):
                row[j] += fields.score(p[j], r[j], truth)
            counts[j] += 1
    result = {
        "primary": primary,
        "ledger_sha256": digest(raw),
        "scans": len(radar),
        "eligible": len(eligible),
        "origins": counts.tolist(),
        "scores": {},
    }
    for name, stats in zip(methods, totals, strict=True):
        leads = {}
        for h, row, n in zip(benchmark.LEADS, stats, counts, strict=True):
            metrics = benchmark.summarize_totals(row, n)
            leads[h] = {k: metrics[k] for k in benchmark.METRICS}
        result["scores"][name] = {"mean_fss": benchmark.mean_fss(leads), "leads": leads}
    save(HERE / "receipts.json", result)
    print({k: v["mean_fss"] for k, v in result["scores"].items()})


if __name__ == "__main__":
    run(Path(sys.argv[1]) / "recent.gz")
