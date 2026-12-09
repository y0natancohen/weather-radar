"""Test whether whole-station training masks improve all-source forecasts."""

from __future__ import annotations

import json

import numpy as np
from common import CORE, HERE, Network, assemble, fit, predict, summary

TRAINING_MODES = {
    "unmasked": ("full", "all_full"),
    "random_station_masks": ("mixed", "all_masked"),
}
TEST_SPLITS = ("test", "spring")


def train(network: Network, sites: list[int], blocked: tuple[int, ...]):
    models = {}
    reference_rows = None
    reference_fields = None
    for name, (mode, arm) in TRAINING_MODES.items():
        features, fields, rows = assemble(network, "train", sites, blocked, mode)
        if reference_rows is None:
            reference_rows, reference_fields = rows, fields
        else:
            np.testing.assert_array_equal(rows, reference_rows)
            if fields != reference_fields:
                raise ValueError("Training masks changed the feature order")
        models[name] = fit(features, fields, rows, arm)
    return models, len(rows)


def infer(
    network: Network,
    models: dict,
    split: str,
    sites: list[int],
    blocked: tuple[int, ...],
    mode: str,
):
    features, fields, rows = assemble(network, split, sites, blocked, mode)
    if blocked or mode == "hidden":
        local = [i for i, field in enumerate(fields) if field.startswith("local_")]
        if np.isfinite(features[:, local]).any():
            raise ValueError(
                "A hidden verifying station contributed local gauge history"
            )
    predictions = {
        name: predict(models[name], features, fields, arm)
        for name, (_, arm) in TRAINING_MODES.items()
    }
    return rows, predictions


def scores(rows, predictions):
    return {name: summary(rows, values) for name, values in predictions.items()}


def run():
    network = Network()
    sites = [network.sites.index(station) for station in CORE]
    models, training_rows = train(network, sites, ())
    trained_rows = {"pooled": training_rows}
    known = {}
    excluded = {split: [] for split in TEST_SPLITS}
    for split in TEST_SPLITS:
        all_available = infer(network, models, split, sites, (), "full")
        temporary_outage = infer(network, models, split, sites, (), "hidden")
        np.testing.assert_array_equal(all_available[0], temporary_outage[0])
        known[split] = {
            "all_available": all_available,
            "temporarily_hidden": temporary_outage,
        }

    for station, site in zip(CORE, sites, strict=True):
        models, training_rows = train(network, [i for i in sites if i != site], (site,))
        trained_rows[station] = training_rows
        for split in TEST_SPLITS:
            # The permanent block applies before inference mode and keeps the target hidden.
            excluded[split].append(
                infer(network, models, split, [site], (site,), "full")
            )
        print(f"Experiment 6 completed the {station} holdout", flush=True)

    evaluations = {}
    for split in TEST_SPLITS:
        held_out_folds = excluded[split]
        held_out_rows = np.concatenate([rows for rows, _ in held_out_folds])
        np.testing.assert_array_equal(held_out_rows, known[split]["all_available"][0])
        held_out_predictions = {
            name: np.concatenate(
                [predictions[name] for _, predictions in held_out_folds]
            )
            for name in TRAINING_MODES
        }
        evaluations[split] = {
            mode: scores(rows, predictions)
            for mode, (rows, predictions) in known[split].items()
        }
        evaluations[split]["permanently_held_out"] = scores(
            held_out_rows, held_out_predictions
        )

    result = {
        "experiment": 6,
        "policy": "Phase 47 mixed training mask. It hides the local station for 35% of issue times and independently hides each station with 35% probability on a disjoint 20% of issue times.",
        "training_eligible_rows": trained_rows,
        "training_sample_limit": 120000,
        "site_ids": {site: station for station, site in zip(CORE, sites, strict=True)},
        "evaluations": evaluations,
    }
    (HERE / "e06.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
