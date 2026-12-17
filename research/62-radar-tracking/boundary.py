"""Repeat the archived coverage operator with its original zero exterior."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import cv2
import numpy as np
import transport
from compare import paired, summarize
from fields import SIZE, score
from inventory import minute
from radar_run import DIR, OUT, RESULTS, locked_selection
from replay import NAMES, index, quartet, read
from report import dump

sys.path.insert(0, str(DIR.parent / "05-sequence"))
import features

STEPS = (5, 8, 14)


def original(key):
    cv2.setNumThreads(1)
    t = minute(key)
    frames = quartet(t)
    with patch.object(features, "GRID", transport.GRID):
        maps = features.features(frames, STEPS)
    values = np.full((3, SIZE), np.nan)
    for i, step in enumerate(STEPS):
        end = t + 5 * step
        if end in index():
            truth = read(end)[1][123:205, 123:205]
            values[i] = score(maps["combined"][i], maps["rank"][i], truth)
    return values


def main():
    locked_selection()
    groups = json.loads((OUT / "splits.json").read_text())["confirmation"]
    baseline = []
    keys = []
    for path in sorted((OUT / "confirmation").glob("*.npz")):
        with np.load(path) as z:
            keys.extend(z["keys"].tolist())
            baseline.append(
                z["stats"][:, [NAMES.index("combined"), NAMES.index("spread")]][
                    :, :, np.subtract(STEPS, 1)
                ]
            )
    if keys != list(groups):
        raise ValueError("Incomplete confirmation")
    with ProcessPoolExecutor(max_workers=3) as pool:
        ref = np.stack(list(pool.map(original, keys, chunksize=16)))
    baseline = np.concatenate(baseline)
    out = {}
    for i, step in enumerate(STEPS):
        valid = np.isfinite(ref[:, i, 0])
        old = ref[valid, i]
        a, b = baseline[valid, 0, i], baseline[valid, 1, i]
        g = np.array(list(groups.values()))[valid]
        metrics = {
            name: {
                k: v
                for k, v in summarize(data).items()
                if k in ("origins", "fss", "brier", "csi", "central_csi", "recall")
            }
            for name, data in [("original", old), ("extended", a), ("spread", b)]
        }
        out[str(step * 5 - 10)] = {
            "scores": metrics,
            "changed_coverage_stats": int((old[:, :18] != a[:, :18]).any(axis=1).sum()),
            "spread_vs_original": paired(b, old, g),
        }
    dump(RESULTS / "boundary.json", out)


if __name__ == "__main__":
    main()
