"""Post hoc attribution of the frozen model's misses and false alarms."""

import json
import sys
from pathlib import Path

import numpy as np
from learned import HERE, REF, infer
from radar_inputs import shards

sys.path.insert(0, str(REF))
from fields import DOMAIN, INNER


def summarize(root, block):
    model = json.loads((HERE / "arms.json").read_bytes())["dual"]
    counts = {name: np.zeros((3, 2, 3), int) for name in ("rank", "dual")}
    for _, x, y in shards(root, block):
        p, _ = infer(x, model)
        for name, mask in [("rank", x[..., 0] >= 128), ("dual", p >= model["cut"])]:
            for k, crop in enumerate((INNER, DOMAIN)):
                obs = y[:, :, *crop]
                pred = mask[:, :, *crop]
                wet = (obs > 0) & (obs != 255)
                for i, v in enumerate([pred & wet, pred & (obs == 0), ~pred & wet]):
                    counts[name][:, k, i] += v.sum(axis=(0, 2, 3))
    result = {}
    for name, c in counts.items():
        c[:, 1] -= c[:, 0]
        result[name] = {}
        for lead, rows in zip((15, 30, 60), c):
            result[name][lead] = {}
            for zone, (hits, false, misses) in zip(("central", "ring"), rows):
                result[name][lead][zone] = {
                    "hits": int(hits),
                    "false": int(false),
                    "misses": int(misses),
                    "bias": (hits + false) / (hits + misses),
                    "recall": hits / (hits + misses),
                    "precision": hits / (hits + false),
                }
    return result


if __name__ == "__main__":
    rows = {b: summarize(Path(sys.argv[1]), b) for b in ("confirmation", "selection")}
    (HERE / "diagnostics.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
