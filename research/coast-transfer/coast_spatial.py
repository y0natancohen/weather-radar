"""Frozen Coast correction shared by retrospective replay and the scheduled client."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import softmax

RESEARCH = Path(__file__).resolve().parents[1]
MODEL = "coast_motion_25_v1"
CENTER = 12
LEADS = (15, 30, 60)


@lru_cache(maxsize=2)
def frozen(name, digest):
    raw = (RESEARCH / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected fit for {name}")
    return json.loads(raw)


def neighborhood(patches):
    if patches.shape != (4, 3, 25, 25) or not np.isfinite(patches).all():
        raise ValueError("Invalid projected Coast neighborhood")
    # Phase 58 was evaluated on double precision features. Phase 57 used native float32.
    projected = patches[:2].transpose(0, 2, 3, 1).astype(float)
    projected[..., 0] = np.sqrt(projected[..., 0])
    features = np.concatenate(
        [np.ones((25, 25, 1)), projected[1], projected[0]], axis=-1
    )
    fit = frozen(
        "58-future/results.json",
        "c9976d1f41daa9aacb175d159deae913ed2af9c0be973b009bf8e160f4e8092f",
    )
    beta = fit["leads"]["15"]["coefficients"]["echo_local"]
    early = 1 - softmax(features @ beta, axis=-1)[..., 0]
    growth, rank, persistence = np.moveaxis(patches[2:], 1, 0)
    x = np.stack([np.ones_like(growth), np.sqrt(growth), rank, persistence], axis=-1)
    later_fit = frozen(
        "57-now/model.json",
        "c4f7ca4151319f1967f7bfdfe634d0f532419ed3bc72abd4dec82612e2f396b4",
    )
    late = 1 - softmax(x @ later_fit, axis=-1)[..., 0]
    return np.concatenate([early[None], late])


def motion_kernel(velocity: np.ndarray) -> np.ndarray:
    """Convolve the Gaussian location error with half a step of timing error."""
    axis = np.arange(-CENTER, CENTER + 1)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    sigma2 = ((np.asarray(LEADS) + 10) / 10) ** 2
    vx, vy = (velocity.astype(float) * 0.5).transpose(2, 0, 1)
    along = x * vx[..., None, None] + y * vy[..., None, None]
    # Invert the covariance sigma²I + vvᵀ using its rank-one update.
    squared = x * x + y * y - along**2 / (sigma2 + vx**2 + vy**2)[..., None, None]
    weights = np.exp(-0.5 * squared / sigma2[:, None, None])
    return weights / weights.sum(axis=(-2, -1), keepdims=True)


def predict(base, patches, velocity):
    base = np.asarray(base, dtype=float)
    if base.shape != (3,) or not ((0 <= base) & (base <= 1)).all():
        raise ValueError("Invalid Phase 51 probabilities")
    wet = neighborhood(patches)
    if velocity.shape != (4, 2) or not np.isfinite(velocity).all():
        raise ValueError("Invalid Coast velocity")
    kernel = motion_kernel(velocity[None, 1:])[0]
    center = wet[:, 12, 12]
    delta = np.einsum("hyx,hyx->h", wet - center[:, None, None], kernel)
    adjusted = base * np.exp(delta)
    result = adjusted / (1 - base + adjusted)
    result[0] = 0.75 * base[0] + 0.25 * (center[0] + delta[0])
    if not ((0 <= result) & (result <= 1)).all():
        raise ValueError("Invalid spatial correction")
    return result


def sequence(issue, available):
    for extra in range(4):
        times = [issue - (age + 5 * extra) * 60 for age in (25, 20, 15, 10)]
        if all(t in available for t in times):
            return extra, times
    return -1, []


def project_frames(frames, extra_steps=0):
    import extra_reference as live

    if len(frames) != 4 or extra_steps not in range(4):
        raise ValueError("Expected a complete sequence at an eligible scan age")
    patches = np.zeros((4, 3, 25, 25), dtype=np.float32)
    velocity = np.zeros((4, 2), dtype=np.float32)
    if any(mask.any() for mask, _ in frames[-2:]):
        col, row = live.pixel(*live.COAST)
        x = col - live.CENTER[0] + live.HALF_SCORE
        y = row - live.CENTER[1] + live.HALF_SCORE
        f = live.features(frames, tuple(k + extra_steps for k in (2, 5, 8, 14)))
        for j, k in enumerate(("combined", "rank", "persistence")):
            patches[:, j] = f[k][:, y - 12 : y + 13, x - 12 : x + 13]
        velocity[:] = np.column_stack([f[k][:, y, x] for k in ("vx", "vy")])
    return patches, velocity
