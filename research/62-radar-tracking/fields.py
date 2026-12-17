"""Additive statistics for radar echo fields. No surface observations enter here."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serving.geometry import radar_cell

CUTS = (1, 5, 9)
WIDTHS = (5, 9, 17)
ZONES = ("central", "ring")
CELLS = (256, 66**2 - 256)
DOMAIN = np.s_[8:74, 8:74]
INNER = np.s_[33:49, 33:49]
CENTER = np.s_[25:41, 25:41]
N_BINS = 10
POINTS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]


def _lattice():
    # Match the public lattice and coordinate rounding from phase 44.
    lat, lon = 32.08, 34.78
    x, y = radar_cell(lat, lon)
    cells = [
        radar_cell(
            lat + 2 * j / 111.195, lon + 2 * i / (111.195 * np.cos(np.radians(lat)))
        )
        for i, j in POINTS
    ]
    return tuple((np.asarray(cells) - [x, y] + 33).T[::-1])


LATTICE = _lattice()
# Store squared counts, since both FSS terms share a fixed area-squared divisor.
OVERLAP = slice(0, 54)  # cut × zone × [hits, false, missed, (error, ref) per width]
LOSS = slice(54, 60)  # zone × [wet SSE, dry SSE, absolute error on echo union]
GRID = slice(60, 87)  # point × [hits, false, missed]
BINS = slice(87, 147)  # zone × bin × [count, sum probability, sum observed]
SIZE = BINS.stop


def _counts(p, o):
    hits = cv2.countNonZero(cv2.bitwise_and(p, o))
    return hits, cv2.countNonZero(p) - hits, cv2.countNonZero(o) - hits


def _fractions(p, o):
    return (
        cv2.norm(p, o, cv2.NORM_L2SQR),
        cv2.norm(p, cv2.NORM_L2SQR) + cv2.norm(o, cv2.NORM_L2SQR),
    )


def _binned(prob, obs):
    prob = prob.ravel()
    idx = np.minimum((prob * N_BINS).astype(np.intp), N_BINS - 1)
    return np.column_stack(
        [
            np.bincount(idx, weights, minlength=N_BINS)
            for weights in (None, prob, obs.ravel())
        ]
    )


def score(prob, rank, truth):
    """Score all 66² centers using an eight-pixel halo for full FSS windows."""
    if prob.shape != (82, 82) or prob.shape != rank.shape or rank.shape != truth.shape:
        raise ValueError("expected matching 82×82 fields")
    for a, limit in ((prob, 1), (rank, 16), (truth, 16)):
        if not (a.min() >= 0 and a.max() <= limit):
            raise ValueError(f"field must be finite and in [0, {limit}]")
    stats = np.empty(SIZE, dtype=np.float64)
    overlap = stats[OVERLAP].reshape(3, 2, 9)
    for cut, row in zip(CUTS, overlap):
        p = (prob >= 0.5 if cut == 1 else rank >= cut).view(np.uint8)
        o = (truth >= cut).view(np.uint8)
        row[0, :3] = _counts(p[INNER], o[INNER])
        row[1, :3] = _counts(p[DOMAIN], o[DOMAIN])
        for k, width in enumerate(WIDTHS):
            window = width, width
            pf = cv2.boxFilter(p, cv2.CV_32F, window, normalize=False)
            of = cv2.boxFilter(o, cv2.CV_32F, window, normalize=False)
            pair = slice(3 + 2 * k, 5 + 2 * k)
            row[0, pair] = _fractions(pf[INNER], of[INNER])
            row[1, pair] = _fractions(pf[DOMAIN], of[DOMAIN])
        row[1] -= row[0]
        if cut == 1:
            predicted, observed = p[DOMAIN], o[DOMAIN]
    a, b = predicted[LATTICE], observed[LATTICE]
    stats[GRID].reshape(9, 3)[:] = np.column_stack((a & b, a > b, b > a))
    loss = stats[LOSS].reshape(2, 3)
    bins = stats[BINS].reshape(2, N_BINS, 3)
    residual = np.subtract(prob[DOMAIN], observed, dtype=np.float64) ** 2
    union_error = np.abs(np.subtract(rank[DOMAIN], truth[DOMAIN], dtype=np.float64)) * (
        predicted | observed
    )
    wet = residual * observed
    for i, area in enumerate((CENTER, np.s_[:, :])):
        wet_sum = wet[area].sum(dtype=np.float64)
        loss[i] = (
            wet_sum,
            residual[area].sum(dtype=np.float64) - wet_sum,
            union_error[area].sum(dtype=np.float64),
        )
        bins[i] = _binned(prob[DOMAIN][area], observed[area])
    loss[1] -= loss[0]
    bins[1] -= bins[0]
    return stats
