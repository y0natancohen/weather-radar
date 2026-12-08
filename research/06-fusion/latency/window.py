"""Replay the preselected window alert for the fifteen minutes after a user checks."""
import json

import numpy as np

from scan_age import CENTRAL, DIRS, HERE, dayno, weighted_csi


def run(prefix, age):
    keys = [prefix + label for label in ("core", "notice20", "notice25") if label != "notice25" or age == 10]
    if not prefix:
        keys[0] = "fresh"
    samples = set.intersection(*(set(json.loads((DIRS[k] / "index.json").read_text())) for k in keys))
    days = 42 if prefix else 56
    acc = np.zeros((3, days, 2, 2), int)
    for stamp in sorted(samples):
        frames = {}
        for key in keys:
            with np.load(DIRS[key] / (stamp + ".npz")) as data:
                if key == keys[0]:
                    past = data["past"]
                elif not np.array_equal(past, data["past"]):
                    raise ValueError(stamp)
                frames.update({int(m): (p, y, c) for m, p, y, c in zip(data["minutes"], data["combined"], data["truth"], data["cutoff"])})
        p, y, c = map(np.array, zip(*(frames[age + i] for i in (5, 10, 15))))
        truth = y.any(axis=0)
        rules = (p[-1] >= c[-1], (p >= c[:, None, None]).any(axis=0), p.max(axis=0) >= .30)
        for model, pred in enumerate(rules):
            for zone, loc in enumerate((CENTRAL, ~CENTRAL)):
                keep = loc & (past[-1] == 0)
                acc[model, dayno(keys[0], stamp), zone] += [(keep & truth & pred).sum(), (keep & (truth | pred)).sum()]
    scores = [weighted_csi(a.sum(0)) for a in acc]
    blocks = acc.reshape(3, days//2, 2, 2, 2).sum(2)
    resampled = []
    for idx in np.random.default_rng(42).integers(days//2,size=(2000,days//2)):
        end, union, tuned = map(weighted_csi, blocks[:,idx].sum(1))
        resampled.append([union-end,tuned-end,tuned-union])
    return dict(cases=len(samples), age=age, scores=scores, paired_intervals=np.nanquantile(resampled,[.025,.975],axis=0).T.tolist())


if __name__ == "__main__":
    result = {s or "first": [run(s,a) for a in (5,10)] for s in ("", "second_")}
    (HERE/"window.json").write_text(json.dumps(result, indent=2, allow_nan=False))
