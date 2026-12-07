"""Tel Aviv radar-motion configurations and leads, measured from scan time."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import HALF_INPUT, HALF_SCORE, LEADS, dense_lucaskanade, pixel, velocity

CENTER = pixel(32.08, 34.78)
GRID = np.arange(HALF_INPUT - HALF_SCORE, HALF_INPUT + HALF_SCORE)
GX, GY = np.meshgrid(GRID, GRID)
CENTRAL = np.zeros(GX.shape, dtype=bool)
CENTRAL[25:41, 25:41] = True
# Ordered low-to-high IMS radar legend. Palette indexes vary from file to file.
LEGEND = np.array(
    [
        tuple(bytes.fromhex(s))
        for s in "0165ef 00c3c9 00a09b 008c4d 00b02c 01d31c 12f218 7cff21 fefd19 ffcf00 ffa800 ff7d01 fb3f00 e10a12 d00078 ff00fe".split()
    ],
    dtype=np.float32,
)


class UnsupportedFrame(ValueError):
    pass


def image_fields(file):
    with Image.open(file) as im:
        if (im.size, im.mode, im.info.get("transparency")) != ((940, 940), "P", 0):
            raise UnsupportedFrame(f"Unknown radar product {getattr(file, 'name', 'in-memory frame')}")
        x, y = CENTER
        a = np.asarray(
            im.crop((x - HALF_INPUT, y - HALF_INPUT, x + HALF_INPUT, y + HALF_INPUT))
        )
        palette = np.asarray(im.getpalette(), dtype=np.float32).reshape(-1, 3)
        if np.any(np.ptp(palette[np.unique(a[a != 0])], axis=1) == 0):
            raise UnsupportedFrame(f"Opaque gray overlay {getattr(file, 'name', 'in-memory frame')}")
        rank = 1 + np.sum(
            (palette[:, None, :] - LEGEND[None, :, :]) ** 2, axis=2
        ).argmin(axis=1)
        rank[0] = 0
        return (a != 0).astype(np.uint8), rank[a].astype(np.float32)


def fields(past, configs, leads=LEADS):
    masks, ranks = zip(*past)
    curr = masks[-1]
    dx, dy = velocity(masks[-2], curr)
    # An eight-pixel halo supplies real neighbors for the widest Gaussian kernel.
    grid = np.arange(GRID[0] - 8, GRID[-1] + 9)
    target_x, target_y = np.meshgrid(grid, grid)
    flow_cache = {}
    for base in sorted({c.split(":")[0] for c in configs}):
        x, y = target_x.astype(np.float32), target_y.astype(np.float32)
        if base not in ("stationary", "shift"):
            track = base.removeprefix("reverse_")
            if track not in flow_cache:
                inputs = ranks if track == "ranks" else masks
                length = 4 if track == "four" else 3
                if not any(np.any(frame) for frame in inputs[-length:]):
                    flow = np.zeros((2, *curr.shape), np.float32)
                else:
                    flow = dense_lucaskanade(
                        np.stack(inputs[-length:]).astype(np.float32)
                    )
                flow_cache[track] = np.clip(flow, -10, 10).astype(np.float32)
            forward = flow_cache[track]
        for lead in range(1, 13):
            if base == "shift":
                x -= dx
                y -= dy
            elif base != "stationary":
                vx, vy = [cv2.remap(v, x, y, cv2.INTER_LINEAR) for v in forward]
                sign = 1 if base.startswith("reverse_") else -1
                x += sign * vx
                y += sign * vy
            if lead not in leads:
                continue
            nearest = curr[np.rint(y).astype(int), np.rint(x).astype(int)]
            linear = cv2.remap(curr.astype(np.float32), x, y, cv2.INTER_LINEAR)
            for config in configs:
                family, mode, threshold = config.split(":")
                if family != base:
                    continue
                if mode == "nearest":
                    p = nearest
                elif mode == "blend":
                    p = (
                        0.5 * linear
                        + 0.5 * curr[target_y - lead * dy, target_x - lead * dx]
                    )
                elif mode == "linear":
                    p = linear
                else:
                    p = cv2.GaussianBlur(linear, (0, 0), float(mode))
                p = p[8:-8, 8:-8]
                yield config, lead, p, p >= float(threshold)


def counts(pred, prob, obs, home):
    stats = []
    for mask in (CENTRAL, ~CENTRAL, home):
        a = pred[mask]
        b = obs[mask]
        stats.append(
            [
                np.count_nonzero(a & b),
                np.count_nonzero(a | b),
                np.count_nonzero(b),
                np.square(prob[mask].astype(float) - b).sum(),
                a.size,
            ]
        )
    return stats
