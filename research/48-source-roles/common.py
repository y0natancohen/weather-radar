"""Shared evaluation on identifiable station, issue, lead and complete outcome windows."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PHASE47 = HERE.parent / "47-gauge-fusion"
sys.path.insert(0, str(PHASE47))

from experiment import assemble, fit, predict
from features47 import CORE, LEADS, Network
from panel import CACHE, CLOCK

__all__ = [
    "CACHE",
    "CLOCK",
    "CORE",
    "HERE",
    "LEADS",
    "PHASE47",
    "Network",
    "assemble",
    "fit",
    "predict",
    "summary",
]


def summary(rows, p):
    """Balance site and lead cells equally within each reported population."""
    rows = np.asarray(rows)
    p = np.asarray(p, dtype=float)
    if p.shape != (len(rows),) or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("Expected one finite probability per case")
    if not np.isin(rows[:, 3], (0, 1)).all():
        raise ValueError("Expected binary outcomes")

    def subset(mask):
        r = rows[mask]
        if len(r) == 0:
            return {
                "cases": 0,
                "wet": 0,
                "cells": 0,
                "brier": None,
                "by_lead": {},
                "by_site": {},
            }
        loss = np.square(p[mask] - r[:, 3])
        cells, inv = np.unique(r[:, 1:3], axis=0, return_inverse=True)
        scores = np.bincount(inv, weights=loss) / np.bincount(inv)

        def marginal(axis):
            return {
                str(int(v)): float(scores[cells[:, axis] == v].mean())
                for v in np.unique(cells[:, axis])
            }

        return {
            "cases": len(r),
            "wet": int(r[:, 3].sum()),
            "cells": len(cells),
            "brier": float(scores.mean()),
            "by_lead": marginal(1),
            "by_site": marginal(0),
        }

    return {
        "active": subset((rows[:, 4] == 1) & (rows[:, 5] == 1)),
        "all": subset(np.ones(len(rows), bool)),
    }
