"""Exploratory transfer of the station expert's residual to nearby forecasts."""

import numpy as np


def transfer(p, pixels, coast, fraction, radius, *, station=0):
    """Taper correction by radar-pixel distance. Preserve local intensity shares."""
    if (
        p.shape != (len(coast), len(pixels), 4, 5)
        or pixels.shape[1:] != (2,)
        or not 0 <= station < len(pixels)
        or not np.array_equal(pixels[station], [461, 463])
        or not np.isfinite(pixels).all()
        or coast.shape[1:] != (3,)
        or not ((coast >= 0) & (coast <= 1)).all()
        or not 0 <= fraction <= 1
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Expected Coast pixel and matched station forecasts")
    weights = fraction * np.exp(
        -np.square(pixels.astype(float) - pixels[station]).sum(axis=1) / (2 * radius**2)
    )
    wet = 1 - p[:, :, 1:, 0]
    if not ((wet > 0) & (wet < 1)).all():
        raise ValueError("Cannot transfer residual to degenerate forecasts")
    local = np.clip(
        wet + weights[None, :, None] * (coast - wet[:, station])[:, None, :], 0, 1
    )
    result = p.copy()
    result[:, :, 1:, 0] = 1 - local
    result[:, :, 1:, 1:] *= (local / wet)[..., None]
    return result
