"""Diagnostic replay under alternative storm boundaries and scan ages."""

import json
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from compare import paired, summarize
from inventory import BLOCKS, minute
from radar_run import OUT, RESULTS, locked_selection
from replay import issue
from report import METRICS, dump
from splits import split

STEPS = (5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17)


def observed(job):
    cv2.setNumThreads(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stats, _, _, flags, _ = issue(*job)
    return stats, flags, {str(w.message) for w in caught}


def run():
    decision = locked_selection()["leads"]
    names = list(
        dict.fromkeys(
            ["still", "combined", "lk", "rank"] + [d["name"] for d in decision.values()]
        )
    )
    splits, counts = split(json.loads((OUT / "index.json").read_text()), gap=1440)
    cases = splits["confirmation"]
    hi = minute(BLOCKS["confirmation"][1] + "0000")
    keys = [k for k in cases if k[-2:] in ("00", "30") and minute(k) + 85 < hi]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = pool.map(
            observed, [(minute(k), names, STEPS) for k in keys], chunksize=12
        )
        a, b, warns = zip(*results)
        stats, flags = np.stack(a), np.stack(b)
    report = {
        "counts": counts["confirmation"],
        "sample": len(keys),
        "issues_with_warning": Counter(m for r in warns for m in r),
        "leads": {},
    }
    for lead, choice in decision.items():
        part = {}
        for age in (10, 15, 20, 25):
            k = STEPS.index((int(lead) + age) // 5)
            valid = np.isfinite(stats[:, 0, k, 0])
            scores = {}
            for i, name in enumerate(names):
                row = summarize(stats[valid, i, k])
                scores[name] = dict(
                    edge=int((flags[valid, i, k] > 0).sum()),
                    **{m: row[m] for m in METRICS},
                )
            groups = [cases[key] for key, v in zip(keys, valid, strict=True) if v]
            p = paired(
                stats[valid, names.index(choice["name"]), k], stats[valid, 1, k], groups
            )
            for m in ("brier", "fss", "csi"):
                p[m].pop("leave_one_out")
            part[str(age)] = {"scores": scores, "against_combined": p}
        report["leads"][lead] = part
    dump(RESULTS / "stress.json", report)


if __name__ == "__main__":
    run()
