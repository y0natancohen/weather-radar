"""Hold issue and target fixed while withholding the most recent three scans."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from compare import paired, summarize
from inventory import minute
from radar_run import OUT, RESULTS, locked_selection
from replay import NAMES
from report import TARGETS, dump
from stress import observed


def run():
    choices = locked_selection()["leads"]
    cases = json.loads((OUT / "splits.json").read_text())["confirmation"]
    rows = {minute(k): g for k, g in cases.items()}
    names = [choices[str(lead)]["name"] for lead in TARGETS]
    targets = list(TARGETS.values())
    keys, new = [], []
    for path in sorted((OUT / "confirmation").glob("*.npz")):
        with np.load(path) as z:
            t = np.array(list(map(minute, z["keys"])))
            take = [i for i, k in enumerate(t) if k % 30 == 0 and k - 15 in rows]
            data = z["stats"][take]
            keys.extend(t[take])
            new.extend(
                data[:, [NAMES.index(n) for n in names], np.subtract(targets, 1)]
            )
    if len(keys) != sum(t % 30 == 0 and t - 15 in rows for t in rows):
        raise ValueError("Incomplete replay")
    old_names = list(dict.fromkeys(names))
    jobs = [(t - 15, old_names, tuple(k + 3 for k in targets)) for t in keys]
    with ProcessPoolExecutor(max_workers=2) as pool:
        old = np.stack([r[0] for r in pool.map(observed, jobs, chunksize=12)])
    out = {}
    for j, lead in enumerate(TARGETS):
        a = np.stack(new)[:, j]
        b = old[:, old_names.index(names[j]), j]
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        valid = np.isfinite(a[:, 0])
        groups = [rows[t] for t in np.array(keys)[valid]]
        p = paired(a[valid], b[valid], groups)
        for name in ("fss", "csi", "brier"):
            p[name].pop("leave_one_out")
        out[lead] = {
            "gain_from_fresh": p,
            "forecast": names[j],
            "scores": {
                age: {
                    k: v
                    for k, v in summarize(data[valid]).items()
                    if k in ("origins", "fss", "csi", "brier", "central_csi")
                }
                for age, data in [(10, a), (25, b)]
            },
        }
    dump(RESULTS / "latency.json", out)


if __name__ == "__main__":
    run()
