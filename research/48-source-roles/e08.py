"""Train a shared hidden layer to forecast gauge rain and future radar echo."""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np
from common import Network, assemble, summary
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

LOG = logging.getLogger(__name__)
SEEDS = (4808, 4818)
SAMPLE_SIZE = 60_000
EPOCHS = 22


def future_echo(radar, rows):
    """Label 9×9 local echo at either scan in the ten-minute verifying interval."""
    last = rows[:, 0] + rows[:, 2] // 5 + 1
    sites = rows[:, 1]
    echo = radar[last - 1, sites, 1]
    end_echo = radar[last, sites, 1]
    observed = np.isfinite(echo) & np.isfinite(end_echo)
    return observed, np.maximum(echo, end_echo) >= 0.1


def with_missingness(x):
    missing = ~np.isfinite(x)
    return np.column_stack((np.where(missing, 0, x), missing))


def fit_models(x, targets):
    scale = StandardScaler().fit(with_missingness(x))
    train = scale.transform(with_missingness(x)).clip(-8, 8)
    models = []
    for seed in SEEDS:
        model = MLPClassifier(
            hidden_layer_sizes=(32,),
            max_iter=EPOCHS,
            n_iter_no_change=EPOCHS,
            batch_size=512,
            learning_rate_init=0.002,
            random_state=seed,
        )
        # All arms use a fixed training budget. No evaluation period controls convergence.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=ConvergenceWarning, message="Stochastic Optimizer:"
            )
            model.fit(train, targets)
        models.append(model)
    return scale, models


def project_models(scale, models, evaluations, joint):
    inputs = [scale.transform(with_missingness(a)).clip(-8, 8) for a in evaluations]
    probabilities = []
    for model in models:
        probabilities.append(
            [model.predict_proba(a)[:, 0 if joint else 1] for a in inputs]
        )
    return [np.mean(fold, axis=0) for fold in zip(*probabilities, strict=True)]


def fit_predict(x, targets, evaluations):
    return project_models(*fit_models(x, targets), evaluations, targets.ndim == 2)


def fit_fold(net, training_sites, target_sites, hidden_sites):
    input_mode = "hidden" if hidden_sites else "full"
    training_mode = "mixed" if hidden_sites else "full"
    train_x, features, train = assemble(
        net, "train", training_sites, hidden_sites, training_mode
    )
    radar_available, echo_wet = future_echo(net.data["radar"], train)
    common = np.flatnonzero(radar_available)
    rng = np.random.default_rng(4808)
    n = min(len(common), SAMPLE_SIZE)
    matched_sample = np.sort(rng.choice(common, n, replace=False))
    official_sample = np.sort(rng.choice(len(train), n, replace=False))
    y = train[:, 3]
    eval_keys = [
        f"{split}/{mode}"
        for split in ("test", "spring")
        for mode in ((input_mode,) if hidden_sites else ("full", "hidden"))
    ]
    eval_packets = []
    for key in eval_keys:
        split, mode = key.split("/")
        x, names, rows = assemble(net, split, target_sites, hidden_sites, mode)
        np.testing.assert_array_equal(features, names)
        if hidden_sites:
            np.testing.assert_array_equal(np.unique(rows[:, 1]), hidden_sites)
            assert not np.isin(train[:, 1], hidden_sites).any()
            assert np.isnan(x[:, names.index("local_rate")]).all()
        eval_packets.append((x, rows))
    arrays = [x for x, _ in eval_packets]
    paired = y[matched_sample]
    arms = {
        "gauge_only_matched": (matched_sample, paired),
        "gauge_and_future_radar": (
            matched_sample,
            np.column_stack((paired, echo_wet[matched_sample])),
        ),
        "gauge_only_unrestricted": (official_sample, y[official_sample]),
    }
    projections = {
        arm: fit_predict(train_x[sample], labels, arrays)
        for arm, (sample, labels) in arms.items()
    }
    records = {
        key: (rows, {arm: predictions[i] for arm, predictions in projections.items()})
        for i, (key, (_, rows)) in enumerate(zip(eval_keys, eval_packets, strict=True))
    }
    return records, {
        "eligible_gauge_rows": len(train),
        "eligible_paired_rows": len(common),
        "sample_rows_per_arm": n,
        "radar_positive_fraction": float(echo_wet[matched_sample].mean()),
        "gauge_positive_fraction_matched": float(paired.mean()),
        "gauge_positive_fraction_unrestricted": float(y[official_sample].mean()),
    }


def run():
    net = Network()
    core = [
        net.sites.index(name) for name in ("coast", "kfar", "dagan", "ashdod", "hadera")
    ]
    settings = {
        "epochs": EPOCHS,
        "seed_ensemble": list(SEEDS),
        "hidden_units": 32,
        "future_radar_label": "At least 10% local 9x9 echo coverage on either of the two verifying scans. Require both scans.",
        "strict_training": "Exclude held gauge observations and target-site future echo labels. Train with station masking on the remaining gauges.",
        "inference_inputs": "Identical phase 47 inputs for all arms. Score only the ground-rain output.",
        "scores": {},
        "training": {},
    }
    strict_records = {f"{s}/hidden": [] for s in ("test", "spring")}
    for excluded in (None, *core):
        label = "pooled" if excluded is None else str(net.sites[excluded])
        blocked = () if excluded is None else (excluded,)
        train_sites = [site for site in core if site not in blocked]
        LOG.info("Training future-echo comparison for %s.", label)
        records, sizes = fit_fold(net, train_sites, blocked or core, blocked)
        settings["training"][label] = sizes
        for key, (rows, probabilities) in records.items():
            settings["scores"][f"{label}/{key}"] = {
                arm: summary(rows, p) for arm, p in probabilities.items()
            }
            if excluded is not None:
                strict_records[key].append((rows, probabilities))
    for key, folds in strict_records.items():
        rows = np.concatenate([rows for rows, _ in folds])
        settings["scores"][f"strict/{key}"] = {
            arm: summary(rows, np.concatenate([p[arm] for _, p in folds]))
            for arm in folds[0][1]
        }
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(settings, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
