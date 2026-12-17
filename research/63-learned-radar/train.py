"""Fit two radar classifiers using MLX. Store weights for NumPy inference."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from learned import design, infer
from mlx import nn
from radar_inputs import OUT, shards

SEED = 63
SAMPLE = 96


def sample(root):
    rng = np.random.default_rng(SEED)
    rows = []
    labels = []
    for _, x, y in shards(root, "development"):
        i, j = np.indices(x.shape[:2])
        pixels = rng.integers(0, 82, size=(2, *x.shape[:2], SAMPLE))
        idx = (i[..., None], j[..., None], *pixels)
        rows.append(x[idx])
        labels.append(y[idx])
    return np.concatenate(rows), np.concatenate(labels)


def fit(x, y, method):
    rng = np.random.default_rng(SEED)
    mx.random.seed(SEED)
    features = design(x, method)[y != 255]
    truth = (y[y != 255] > 0).astype(np.float32)
    print(method, len(x), len(truth), int(truth.sum()), flush=True)
    model = nn.Sequential(
        nn.Linear(features.shape[-1], 24),
        nn.ReLU(),
        nn.Linear(24, 12),
        nn.ReLU(),
        nn.Linear(12, 1),
    )
    trainer = optim.Adam(learning_rate=0.004)

    def objective(model, a, b):
        return nn.losses.binary_cross_entropy(
            model(a)[:, 0], b, with_logits=True, reduction="mean"
        )

    update = nn.value_and_grad(model, objective)
    a, b = mx.array(features), mx.array(truth)
    for epoch in range(16):
        order = mx.array(rng.permutation(len(truth)).astype(np.int32))
        for start in range(0, len(truth), 8192):
            idx = order[start : start + 8192]
            loss, grad = update(model, a[idx], b[idx])
            trainer.update(model, grad)
            mx.eval(model.parameters(), trainer.state, loss)
        if epoch in (0, 7, 15):
            print(method, epoch, objective(model, a, b).item(), flush=True)
    layers = [
        [l.weight.tolist(), l.bias.tolist()]
        for l in model.layers
        if isinstance(l, nn.Linear)
    ]
    config = {"method": method, "layers": layers}
    check = x[::59, :, None]
    with mx.stream(mx.cpu):
        predicted = mx.sigmoid(model(mx.array(design(check, method))))[..., 0]
    np.testing.assert_allclose(infer(check, config)[0], np.array(predicted), atol=1e-5)
    return config


if __name__ == "__main__":
    x, y = sample(Path(sys.argv[1]))
    for name in ["single", "dual"]:
        (OUT / (name + ".json")).write_text(
            json.dumps(fit(x, y, name), allow_nan=False)
        )
