"""Retrospective timing checks, separate from all model inputs."""

import numpy as np
from cases import utc
from diagnostics import write
from occurrence_data import RATE_CLASSES, ROLES, F


def describe(d, o):
    groups = []
    distributions = []
    arrival = []
    tolerance = []
    matches = []
    for s, name in enumerate(ROLES, 1):
        sel = d.split == s
        for group in np.unique(d.group[sel]):
            m = d.group == group
            y, p, call = [v[m][:, F] for v in (d.y, d.p, d.call)]
            groups.append(
                {
                    "role": name,
                    "group": group,
                    "n": m.sum(),
                    "wet": (y > 0).sum(),
                    "heavy": (y >= 3).sum(),
                    "missed": ((y >= 3) & ~call).sum(),
                    "fp": (call & (y == 0)).sum(),
                    "hour_heavy": (y[:, -1] >= 3).sum(),
                    "hour_missed": ((y[:, -1] >= 3) & ~call[:, -1]).sum(),
                    "hour_fp": (call[:, -1] & (y[:, -1] == 0)).sum(),
                    "hour_brier": ((p[:, -1] - (y[:, -1] > 0)) ** 2).mean(),
                }
            )
        for j in range(13):
            p = d.p[sel, j]
            y = d.y[sel, j]
            for label, mask in [
                *((k, y == i) for i, k in enumerate(RATE_CLASSES)),
                ("burst", d.burst[sel, j]),
                ("miss", (y >= 3) & ~d.call[sel, j]),
                ("hit", (y >= 3) & d.call[sel, j]),
            ]:
                v = p[mask]
                if not len(v):
                    continue
                distributions.append(
                    dict(
                        role=name,
                        lead=j * 5,
                        category=label,
                        n=len(v),
                        mean=v.mean(),
                        below05=(v < 0.05).sum(),
                        below10=(v < 0.10).sum(),
                        marginal=((v < d.cut[j]) & (v >= d.cut[j] - 0.05)).sum(),
                        **dict(
                            zip(
                                ["min", "q1", "median", "q3", "max"],
                                np.percentile(v, [0, 25, 50, 75, 100]),
                                strict=True,
                            )
                        ),
                    )
                )
            if j not in F:
                continue
            for distance in [0, 1, 2]:
                nearby = np.arange(max(1, j - distance), min(13, j + distance + 1))
                for rule in ("own", "same"):
                    cut = d.cut[nearby] if rule == "own" else d.cut[j]
                    yes = (d.p[sel][:, nearby] >= cut).any(1)
                    changed = yes & ~d.call[sel, j]
                    tolerance.append(
                        {
                            "role": name,
                            "lead": j * 5,
                            "radius": distance * 5,
                            "rule": rule,
                            "recovered": (changed & (y >= 3)).sum(),
                            "extra_fp": (changed & (y == 0)).sum(),
                        }
                    )
        for i in np.flatnonzero(sel):
            for kind, minimum in [("rain", 1), ("heavy", 3)]:
                obs = d.y[i] >= minimum
                starts = np.flatnonzero(obs[1:] & ~obs[:-1]) + 1
                if obs[0] or not len(starts):
                    continue
                first = int(starts[0])
                # The operational signal is for any rain, even when timed to heavy onset.
                calls = np.flatnonzero(d.call[i, 1:]) + 1
                pred = int(calls[0]) if len(calls) else None
                arrival.append(
                    {
                        "role": name,
                        "issue": utc(d.issue[i]),
                        "kind": kind,
                        "target": utc(d.target[i, first]),
                        "lead": first * 5,
                        "first_wet_signal": pred * 5 if pred else None,
                        "error": (pred - first) * 5 if pred else None,
                    }
                )
        for j in [3, 6, 11]:
            for kind in ("same_issue", "same_target"):
                right = np.flatnonzero(sel)
                index = {d.target[i, j]: i for i in right}
                if kind == "same_target":
                    right = np.asarray([i for i in right if d.target[i, 12] in index], int)
                    left = np.array([index[d.target[i, 12]] for i in right], int)
                else:
                    left = right
                heavy = d.y[right, 12] >= 3
                for k, idx in [(j, left), (12, right)]:
                    for threshold in [d.cut[j], d.cut[12]]:
                        yes = d.p[idx, k] >= threshold
                        matches.append(
                            {
                                "role": name,
                                "contrast": kind,
                                "short": j * 5,
                                "lead": k * 5,
                                "cut": threshold,
                                "n": len(idx),
                                "heavy60": heavy.sum(),
                                "mean_on_heavy60": d.p[idx[heavy], k].mean() if heavy.any() else None,
                                "signals_on_heavy60": yes[heavy].sum(),
                                "fp_on_dry60": yes[d.y[right, 12] == 0].sum(),
                                "brier_vs_60": ((d.p[idx, k] - (d.y[right, 12] > 0)) ** 2).mean()
                                if len(idx)
                                else None,
                            }
                        )
    for file, records in [
        ("storms", groups),
        ("distributions", distributions),
        ("arrival", arrival),
        ("tolerance", tolerance),
        ("aligned", matches),
    ]:
        write(o / (file + ".csv"), records)
