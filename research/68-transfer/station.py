"""Rebuild all the radar features at a point for a known scan delay."""

from unittest.mock import patch

import numpy as np


def station(grid, frames, location, extra):
    reg = grid.regional
    x, y = np.subtract(grid.live.pixel(*location), grid.live.CENTER)
    row, col = y + 33, x + 33
    if not (12 <= row < 54 and 12 <= col < 54):
        raise ValueError("Incomplete station window")
    steps = tuple(k + extra for k in (5, 8, 14))
    fields = grid.live.features(frames, (2 + extra, *steps))
    projected = np.stack(
        [fields[k] for k in ("combined", "rank", "persistence")], axis=1
    ).astype(float)
    velocity = np.stack([fields[k][1:, row, col] for k in ("vx", "vy")], axis=-1)
    weights = reg.motion_kernel(velocity[None])[0]
    means = np.einsum(
        "hyx,hfyx->hf",
        weights,
        projected[1:, :, row - 12 : row + 13, col - 12 : col + 13],
    )
    r, c = grid.GRID[[row, col]]
    local = [
        rank[r - 1 : r + 2, c - 1 : c + 2].mean(dtype=float)
        for _, rank in frames[-1:-3:-1]
    ]
    predictors = np.r_[projected[:, :, row, col].ravel(), local, means.ravel()]
    tr = reg.learned.tr
    flow = tr.flows(frames, ["rank", "lk"])
    with patch.object(reg.learned, "STEPS", steps):
        bank = reg.learned.features(frames)[:, y + 29 : y + 54, x + 29 : x + 54]
    dual, _ = reg.learned.infer(bank, reg.model()["dual"])
    rank = tr.forecast(frames, flow["rank"], steps)
    combined = tr.forecast(frames, flow["lk"], steps, "combined")

    def summarize(pair):
        values = np.stack(pair, axis=-1)[:, y + 29 : y + 54, x + 29 : x + 54]
        area = np.einsum("hyxf,hyx->hf", values, reg.NEIGHBORHOOD)
        return np.sqrt(np.column_stack((values[:, 12, 12], area)))

    tracker = summarize(rank)
    tracker[:, 0] = np.sqrt(dual[:, 12, 12])
    tracker[:, 2] = np.sqrt(np.einsum("hyx,hyx->h", dual, reg.NEIGHBORHOOD))
    return (
        predictors,
        np.stack([summarize(rank), summarize(combined), tracker], axis=1),
        bank,
    )
