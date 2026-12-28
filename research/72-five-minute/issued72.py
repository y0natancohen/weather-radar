"""Separate verification on the released, matched Coast snapshots."""

from __future__ import annotations

import gzip
import json
from collections import Counter

import numpy as np
from export72 import START
from models72 import ANCHOR, Panel
from rain_target import observed

DAY = 86400


def read(path):
    with gzip.open(path, "rt") as stream:
        entries = [json.loads(line) for line in stream]
    tag, now = entries[0]
    if tag != "as_of" or entries[-1] != ["done", now]:
        raise ValueError("Truncated archive")
    gauge, issues = {}, []
    for tag, row in entries[1:-1]:
        if tag == "gauge":
            stamp, received, value, revision = row
            mm = json.loads(value)
            if stamp % 60 or not np.isfinite(mm) or mm < 0 or received > now:
                raise ValueError("Invalid gauge record")
            gauge.setdefault(stamp, []).append((revision, received, mm))
        elif tag == "issued":
            issues.append(row)
        else:
            raise ValueError("Unknown export record")
    return now, issues, gauge


def verified(gauge, target, now):
    deadline = ((target + 120) // DAY + 2) * DAY
    readings = {}
    for stamp in range(target - 120, target + 121, 60):
        if stamp in gauge:
            rows = [r for r in gauge[stamp] if r[1] <= min(deadline, now)]
            if rows:
                readings[stamp] = max(rows)[2]
    label = observed(readings, target, unit=60)
    return deadline <= now, -1 if label is None else label


def issued(path):
    now, issues, gauge = read(path)
    info = Counter(as_of=now, scheduled=(now - START) // 300, archived=len(issues))
    stamps, masses, labels, final = [], [], [], []
    for stamp, model, published, archived, fused, leads in issues:
        if model != "tel_aviv_unified_v6" or not stamp <= published < stamp + 300:
            raise ValueError("Wrong model or publication time")
        if not fused:
            info["unmatched"] += 1
            continue
        if [h for h, _, _ in leads] != ANCHOR.tolist():
            raise ValueError("Invalid lead set")
        if published >= stamp + 180:
            info["late_for_five"] += 1
        stamps.append(stamp)
        masses.append(
            [[1 - wet, *(wet * np.array(shares))] for _, wet, shares in leads]
        )
        flags, values = zip(
            *(verified(gauge, stamp + h * 60, now) for h in range(0, 61, 5))
        )
        final.append(flags)
        labels.append(values)
        # Now is diagnostic. Score only forecasts published before the first target minute.
        if published >= stamp + 180:
            labels[-1] = (values[0], -1, *values[2:])
    n = len(stamps)
    masses = np.array(masses)
    groups = np.array(stamps) // DAY
    cohorts = {}
    for name, subset in (("final", np.array(final)), ("provisional", ~np.array(final))):
        outcome = np.where(subset, labels, -1)
        mask = (outcome[:, 1:] >= 0).any(1)
        if mask.any():
            cohorts[name] = Panel(
                issue=np.array(stamps),
                mass=masses,
                prob=1 - masses[:, :, 0],
                receipt=np.ones(n, bool),
                weight=np.ones(n),
                split=np.full(n, 2),
                label=outcome,
                group=groups,
            ).subset(mask)
    return dict(info), cohorts
