"""Learn dual-flow radar coverage on the five-minute lattice, without gauge labels."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "63-learned-radar"))
import radar_inputs as radar

LEADS = np.arange(0, 61, 5)
STEPS = tuple((LEADS + 10) // 5)
CUTOFF = int(datetime(2025, 4, 2, tzinfo=UTC).timestamp())
SEED = 63
SAMPLE = 96


def schedule(root, block):
    keys, index = radar.schedule(root, block)
    stamps = np.array([index[k]["t"] for k in keys])
    origins = stamps[stamps % 20 == 0]
    if len(origins) == 0 or np.any(np.diff(origins) <= 0):
        raise ValueError("Missing or unordered origin times")
    if block == "development":
        if len(origins) != 5613 or (origins[-1] + 70) * 60 >= CUTOFF:
            raise ValueError("Wrong development schedule")
    elif block != "confirmation" or (origins[0] - 15) * 60 < CUTOFF:
        raise ValueError("Wrong confirmation schedule")
    return origins


def sample(origin):
    import fields73

    frames = [radar.read(origin + lag) for lag in (-15, -10, -5, 0)]
    features = fields73.features(frames)
    if features.shape != (13, 82, 82, 15) or features.dtype != np.uint8:
        raise ValueError("Expected quantized multiscale projections")
    rng = np.random.default_rng([SEED, int(origin)])
    # Confirmation must sample the same pixels at all horizons to compare
    # interpolation and motion. Training retains independent draws per horizon.
    count = 1 if (origin + 10) * 60 >= CUTOFF else 13
    y, x = np.broadcast_to(
        rng.integers(0, 82, size=(2, count, SAMPLE)), (2, 13, SAMPLE)
    )
    row = features[np.arange(13)[:, None], y, x]
    # The verifying frame may be absent even when all four inputs exist.
    target = np.full((13, SAMPLE), 255, dtype=np.uint8)
    for j, step in enumerate(STEPS):
        stamp = origin + step * 5
        if stamp in radar.minutes:
            target[j] = radar.read(stamp)[1][123 + y[j], 123 + x[j]]
    return row, target


def extract(root, block, path):
    origins = schedule(root, block)
    x = np.empty((len(origins), 13, SAMPLE, 15), dtype=np.uint8)
    y = np.empty(x.shape[:-1], dtype=np.uint8)
    with ProcessPoolExecutor(
        max_workers=5, initializer=radar.init, initargs=(root, block)
    ) as pool:
        for j, (features, target) in enumerate(pool.map(sample, origins, chunksize=8)):
            x[j], y[j] = features, target
            if j % 256 == 0:
                print(block, j, "/", len(origins), flush=True)
    print(
        block,
        len(origins),
        "valid",
        (y != 255).sum(),
        "wet",
        ((y > 0) & (y != 255)).sum(),
        flush=True,
    )
    np.savez_compressed(path, issue=(origins + 10) * 60, x=x, y=y)


def lead_codes(width):
    if width == 13:
        return np.eye(13, dtype=np.float32)
    if width == 3:
        # Reproject the echo first. Only interpolate the lead indicator.
        return np.stack(
            [np.interp(LEADS, [15, 30, 60], column) for column in np.eye(3)], axis=1
        ).astype(np.float32)
    raise ValueError("Expected three or thirteen lead indicators")


def design(x, width):
    if (
        x.ndim < 3
        or x.shape[1] != len(LEADS)
        or x.shape[-1] != 15
        or x.dtype != np.uint8
    ):
        raise ValueError("Invalid dual-flow patches")
    codes = lead_codes(width).reshape(1, 13, *([1] * (x.ndim - 3)), width)
    return np.concatenate(
        [x.astype(np.float32) / 255, np.broadcast_to(codes, (*x.shape[:-1], width))],
        axis=-1,
    )


def predict(x, config):
    width = np.shape(config["layers"][0][0])[1] - 15
    a = design(x, width).reshape(-1, 15 + width)
    for i, (w, b) in enumerate(config["layers"]):
        if i:
            np.maximum(a, 0, out=a)
        a = a @ np.asarray(w, np.float32).T + np.asarray(b, np.float32)
    logits = a.reshape(x.shape[:-1])
    if not np.isfinite(logits).all():
        raise ValueError("Invalid echo logits")
    return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))


def frozen_model():
    model = json.loads((R.parent / "serving/regional.json").read_bytes())["dual"]
    if model != json.loads((R / "63-learned-radar/arms.json").read_bytes())["dual"]:
        raise ValueError("The production radar fit has changed")
    return model


def models(fit_path):
    with np.load(fit_path) as fit:
        layers = [(fit[f"w{i}"], fit[f"b{i}"]) for i in range(3)]
        for (w, b), shape in zip(layers, [(24, 28), (12, 24), (1, 12)], strict=True):
            if w.shape != shape or b.shape != shape[:1]:
                raise ValueError("Invalid dense model")
        if fit["last_target"].item() >= CUTOFF:
            raise ValueError("Training reaches the rain study")
    return {"frozen": frozen_model(), "dense": {"layers": layers}}


def samples(root, path, block):
    with np.load(path) as saved:
        issue, x, y = saved["issue"], saved["x"], saved["y"]
    np.testing.assert_array_equal(issue, (schedule(root, block) + 10) * 60)
    if x.shape != (len(issue), 13, SAMPLE, 15) or y.shape != x.shape[:-1]:
        raise ValueError("Invalid sampled input shape")
    if x.dtype != np.uint8 or y.dtype != np.uint8 or not np.all((y <= 16) | (y == 255)):
        raise ValueError("Invalid sampled radar data")
    if np.any((y == 255).any(2) != (y == 255).all(2)):
        raise ValueError("Partial radar image")
    return issue, x, y


def fit(root, out):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn

    issue, x, y = samples(root, out / "dual-train.npz", "development")
    valid = y != 255
    mx.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    model = nn.Sequential(
        nn.Linear(28, 24), nn.ReLU(), nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1)
    )
    trainer = optim.Adam(learning_rate=0.004)
    a = mx.array(design(x, 13)[valid])
    b = mx.array((y[valid] > 0).astype(np.float32))

    def objective(model, features, target):
        return nn.losses.binary_cross_entropy(
            model(features)[:, 0], target, with_logits=True, reduction="mean"
        )

    step = nn.value_and_grad(model, objective)
    for epoch in range(16):
        order = mx.array(rng.permutation(len(b)).astype(np.int32))
        for start in range(0, len(b), 8192):
            idx = order[start : start + 8192]
            loss, grad = step(model, a[idx], b[idx])
            trainer.update(model, grad)
            mx.eval(model.parameters(), trainer.state, loss)
        print("epoch", epoch + 1, "last batch loss", loss.item(), flush=True)

    layers = [
        (np.array(layer.weight), np.array(layer.bias))
        for layer in model.layers
        if isinstance(layer, nn.Linear)
    ]
    check = x[::83]
    with mx.stream(mx.cpu):
        expected = np.array(mx.sigmoid(model(mx.array(design(check, 13))))[..., 0])
    np.testing.assert_allclose(
        predict(check, {"layers": layers}), expected, rtol=0, atol=1e-5
    )
    np.savez(
        out / "dual-fit.npz",
        last_target=issue[-1] + 3600,
        **{f"w{i}": w for i, (w, _) in enumerate(layers)},
        **{f"b{i}": b for i, (_, b) in enumerate(layers)},
    )


def interpolate(values):
    result = values.copy()
    anchors = (0, 3, 6, 12)
    for start, end in itertools.pairwise(anchors):
        for k in range(start + 1, end):
            fraction = (k - start) / (end - start)
            result[:, k] = (1 - fraction) * values[:, start] + fraction * values[:, end]
    return result


def score_pixels(y, forecasts):
    valid = y != 255
    if not valid.any(axis=(0, 2)).all():
        raise ValueError("No verifying radar image for an entire lead")
    result = {}
    for name, p in forecasts.items():
        if p.shape != y.shape or not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Invalid coverage")
        losses = (p.astype(float) - (y > 0)) ** 2
        result[name] = np.mean(losses, axis=(0, 2), where=valid).tolist()
    return result


def check(root, out):
    _, x, y = samples(root, out / "dual-check.npz", "confirmation")
    configs = models(out / "dual-fit.npz")
    p = {name: predict(x, config) for name, config in configs.items()}
    np.testing.assert_array_equal(
        x[:, :, :, 9], np.broadcast_to(x[:, :1, :, 9], x.shape[:3])
    )
    p["frozen_linear"] = interpolate(p["frozen"])
    p["dense_linear"] = interpolate(p["dense"])
    p["rank"] = x[..., 0].astype(float) / 255
    keys, index = radar.schedule(root, "confirmation")
    groups = np.array(
        [group for key, group in keys.items() if index[key]["t"] % 20 == 0]
    )
    omitted = {}
    for group in np.unique(groups):
        if group.startswith("storm"):
            keep = groups != group
            omitted[str(group)] = score_pixels(
                y[keep], {k: v[keep] for k, v in p.items()}
            )
    report = {
        "omit": omitted,
        "targets": (y != 255).sum(axis=(0, 2)).tolist(),
        "echoes": ((y != 255) & (y > 0)).sum(axis=(0, 2)).tolist(),
        "brier": score_pixels(y, p),
    }
    print("Confirmation", json.dumps(report, allow_nan=False), flush=True)


def coverage(p, weights):
    if p.ndim != 4 or p.shape[1:] != (13, 25, 25) or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid predicted neighborhood")
    area = np.einsum("nhyx,hyx->nh", p, weights)
    return np.stack([p[:, :, 12, 12], area], axis=-1)


def project(out, regional):
    import fields73

    patches = np.load(out / "patches.npy", mmap_mode="r")
    with np.load(regional) as data:
        issue = data["issue"]
        tracks = data["x"][:, 23:].reshape(len(issue), 3, 3, 4)
    with np.load(out / "fields.npz") as fields:
        np.testing.assert_array_equal(issue, fields["issue"])
        if fields["digest"].item() != hashlib.sha256(patches).hexdigest():
            raise ValueError("Changed input patches")
    if patches.shape != (len(issue), 13, 25, 25, 15) or patches.dtype != np.uint8:
        raise ValueError("Invalid patch bank")
    configs = models(out / "dual-fit.npz")
    arrays = {name: np.empty((len(issue), 13, 2)) for name in configs}
    for j in range(0, len(issue), 32):
        idx = slice(j, j + 32)
        for name, config in configs.items():
            p = predict(patches[idx], config)
            arrays[name][idx] = coverage(p, fields73.s.WEIGHT)
        if j % 1024 == 0:
            print("Project", j, "/", len(issue), flush=True)
    use = issue >= CUTOFF
    expected = tracks[use, :, 2, ::2] ** 2
    actual = arrays["frozen"][use][:, [3, 6, 12]]
    diff = np.abs(expected - actual).max()
    print("Frozen projection max absolute difference", float(diff), flush=True)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    np.savez_compressed(out / "dual.npz", issue=issue, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage", choices=["extract", "fit", "check", "project"])
    args = parser.parse_args()
    if args.stage == "extract":
        extract(args.root, "development", args.out / "dual-train.npz")
        extract(args.root, "confirmation", args.out / "dual-check.npz")
    elif args.stage == "fit":
        fit(args.root, args.out)
    elif args.stage == "check":
        check(args.root, args.out)
    else:
        project(args.out, args.root)


if __name__ == "__main__":
    main()
