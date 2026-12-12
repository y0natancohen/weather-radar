"""Issue-time ensemble of five radar projections from one physical scan."""
import csv
from functools import lru_cache
import gzip

import numpy as np

from models import HORIZONS, PARAMETERS, trials

PROJECTIONS = (5, 10, 15, 30, 60)


@lru_cache(maxsize=1)
def radar_panel():
    panel = {}
    with gzip.open(trials.study.prior.HERE / 'radar.csv.gz', 'rt') as source:
        previous = None
        for row in csv.DictReader(source):
            if row['scan'] != previous:
                previous = row['scan']
                minute = trials.study.prior.scan_minute(previous)
            if minute not in panel:
                panel[minute] = np.full(len(PROJECTIONS), np.nan)
            column = PROJECTIONS.index(int(row['horizon']))
            value = float(row['growth'])
            if np.isfinite(panel[minute][column]) or not 0 <= value <= 1:
                raise ValueError(f'Invalid radar projection at {previous}')
            panel[minute][column] = value
    return panel


def inputs(h, t, x):
    panel = radar_panel()
    missing = np.full(len(PROJECTIONS), np.nan)
    trajectory = np.stack([panel.get(int(target)-h-10, missing) for target in t])
    own = trajectory[:, PROJECTIONS.index(h)]
    known = np.isfinite(own)
    if not np.allclose(own[known], x[known, 0], atol=1e-7, rtol=0):
        raise ValueError('Archived growth mismatch at physical scan time')
    complete = np.isfinite(trajectory).all(axis=1)
    active = (x[:, :3].max(axis=1) > 0) | (x[:, 4] > 0) | (x[:, 6] > 0)
    return trajectory, complete, active


def coverage(h, t, x):
    _, complete, active = inputs(h, t, x)
    return dict(rows=len(t), complete=int(complete.sum()), active=int(active.sum()),
                active_complete=int((active & complete).sum()))


def templates(h, t, x):
    trajectory, complete, active = inputs(h, t, x)
    coeff, shares = PARAMETERS[h]
    shares = np.asarray(shares)
    calibrate = trials.study.prior.growth_probability
    wet = calibrate(x[:, 0], coeff)
    base = np.column_stack((1-wet, wet[:, None]*shares))
    trajectory[~(active & complete)] = x[~(active & complete), :1]
    summaries = np.column_stack((trajectory[:, :2].mean(1), trajectory[:, 2:4].mean(1),
                                 trajectory[:, 4], trajectory.mean(1)))
    wet_change = calibrate(summaries, coeff) - wet[:, None]
    delta = np.r_[-1., shares][None, :, None] * wet_change[:, None, :]
    delta[~(active & complete)] = 0
    return base, delta


def fit(train):
    model = {'shared': [], 'specialized': {}, 'coverage': {}}
    blocks = []
    for h in HORIZONS:
        t, y, _, w, x = train[h]
        model['coverage'][str(h)] = coverage(h, t, x)
        use = w > 0
        base, delta = templates(h, t[use], x[use])
        model['specialized'][str(h)] = trials.fit(base, delta, y[use], w[use]).tolist()
        blocks.append((base, delta, y[use], w[use]/w[use].sum()))
    model['shared'] = trials.fit(*(np.concatenate(group) for group in zip(*blocks))).tolist()
    return model


def predict(fitted, h, t, x):
    base, delta = templates(h, t, x)
    return {'trajectory_shared': base + delta @ fitted['shared'],
            'trajectory_specialized': base + delta @ fitted['specialized'][str(h)]}
