"""Measure the cost of withholding the destination station during training."""

import json

import numpy as np
from common import CORE, HERE, Network, assemble, fit, predict, summary

ARMS = ("radar", "all_full")
PERIODS = ("test", "spring")


def run():
    network = Network()
    sites = [network.sites.index(name) for name in CORE]
    pooled_train = assemble(network, "train", sites, (), "full")
    pooled_rows = len(pooled_train[2])
    pooled = fit_arms(pooled_train)
    del pooled_train
    panels = {period: {} for period in PERIODS}
    training_rows = {}
    for held, name in zip(sites, CORE, strict=True):
        donors = [site for site in sites if site != held]
        train = assemble(network, "train", donors, (held,), "full")
        if held in train[2][:, 1]:
            raise ValueError("Held station entered the training labels")
        training_rows[name] = len(train[2])
        strict = fit_arms(train)
        for period, folds in panels.items():
            full = assemble(network, period, [held], (), "full")
            hidden = assemble(network, period, [held], (held,), "hidden")
            np.testing.assert_array_equal(full[2], hidden[2])
            folds[name] = (
                full[2],
                {
                    "known_full": predict_arms(pooled, full),
                    "known_local_hidden": predict_arms(pooled, hidden),
                    "strict_holdout": predict_arms(strict, hidden),
                },
            )

    report = {
        "method": {
            "training": "2025 frozen phase 47 calendar",
            "training_arms": ARMS,
            "strict_holdout_eligible_training_rows": training_rows,
            "pooled_eligible_training_rows": pooled_rows,
            "target": "future official station rain in a complete 10-minute window",
            "paired_conditions": {
                "known_full": "all five stations fit; all available predictors at issue",
                "known_local_hidden": "all five stations fit; target station observations excluded at issue",
                "strict_holdout": "held station observations and outcomes excluded from fitting; target observations excluded at issue",
            },
        },
        "periods": {period: evaluate(folds) for period, folds in panels.items()},
    }
    (HERE / "e03.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def fit_arms(training):
    return {arm: fit(*training, arm) for arm in ARMS}


def predict_arms(models, dataset):
    features, fields, _ = dataset
    return {arm: predict(models[arm], features, fields, arm) for arm in ARMS}


def evaluate(folds):
    rows = np.concatenate([pair[0] for pair in folds.values()])
    if len(np.unique(rows[:, :3], axis=0)) != len(rows):
        raise ValueError("Duplicate station, issue and lead")
    conditions = tuple(next(iter(folds.values()))[1])
    aggregate = {
        condition: {
            arm: summary(
                rows,
                np.concatenate(
                    [predictions[condition][arm] for _, predictions in folds.values()]
                ),
            )
            for arm in ARMS
        }
        for condition in conditions
    }
    by_station = {
        name: {
            condition: {
                arm: summary(target, p) for arm, p in predictions[condition].items()
            }
            for condition in conditions
        }
        for name, (target, predictions) in folds.items()
    }
    return {"aggregate": aggregate, "by_station": by_station}


if __name__ == "__main__":
    run()
