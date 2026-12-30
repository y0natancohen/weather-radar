"""Local radar statistics shared by spatial training and grid inference."""

import numpy as np


def summarize(patch):
    if patch.shape[1:] != (25, 25, 15) or patch.dtype != np.uint8:
        raise ValueError("Invalid radar patch")
    parts = [patch[:, 12, 12, 2:14] / 255]
    for r in (2, 5, 12):
        ranks = patch[:, 12 - r : 13 + r, 12 - r : 13 + r, 1].astype(float) / 15
        parts.extend([ranks.max((1, 2)), ranks.mean((1, 2)), ranks.std((1, 2)), (ranks >= 6).mean((1, 2))])
    return np.column_stack(parts)
