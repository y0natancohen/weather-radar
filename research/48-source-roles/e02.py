"""Measure how past local and neighboring gauge readings change radar forecasts."""

from __future__ import annotations

import json
import logging

import numpy as np
from common import CORE, HERE, Network, assemble, fit, predict, summary

LOGGER = logging.getLogger(__name__)
ARMS = ("radar", "radar_local", "radar_neighbors", "radar_network")


def verify_mask(full, hidden, fields):
    local = [i for i, field in enumerate(fields) if field.startswith("local_")]
    stable = [
        i
        for i, field in enumerate(fields)
        if field.split("_")[0] in {"base", "rad", "sector", "peer", "geom"}
    ]
    if not local or not np.isfinite(full[:, local]).any():
        raise ValueError("Full-input test has no usable local gauge observations")
    if np.isfinite(hidden[:, local]).any():
        raise ValueError("Outage test supplied local gauge observations")
    np.testing.assert_array_equal(full[:, stable], hidden[:, stable])


def main():
    network = Network()
    sites = [network.sites.index(station) for station in CORE]
    x_train, fields, train_rows = assemble(network, "train", sites, (), "full")
    models = {arm: fit(x_train, fields, train_rows, arm) for arm in ARMS}
    mixed_train, mixed_fields, mixed_rows = assemble(
        network, "train", sites, (), "mixed"
    )
    np.testing.assert_array_equal(mixed_rows, train_rows)
    np.testing.assert_array_equal(mixed_fields, fields)
    models["radar_network_mixed"] = fit(
        mixed_train, fields, train_rows, "radar_network"
    )

    evaluations = {}
    for split in ("test", "spring"):
        full, full_fields, rows = assemble(network, split, sites, (), "full")
        hidden, hidden_fields, hidden_rows = assemble(
            network, split, sites, (), "hidden"
        )
        np.testing.assert_array_equal(full_fields, fields)
        np.testing.assert_array_equal(hidden_fields, fields)
        np.testing.assert_array_equal(hidden_rows, rows)
        verify_mask(full, hidden, fields)

        evaluations[split] = {}
        for setting, x in (("full", full), ("hidden", hidden)):
            scores = {}
            for family, model in models.items():
                arm = "radar_network" if family == "radar_network_mixed" else family
                scores[family] = summary(rows, predict(model, x, fields, arm))
            evaluations[split][setting] = scores
        for arm in ("radar", "radar_neighbors"):
            if evaluations[split]["full"][arm] != evaluations[split]["hidden"][arm]:
                raise ValueError(f"Masking the local gauge changed {arm} scores")
        LOGGER.info("Scored %s on %s matched forecasts", split, len(rows))

    result = {
        "experiment": 2,
        "train_inputs": (
            "Radar only or radar with local, neighboring, or all gauge histories. "
            "The four primary arms use unmasked training inputs. "
            "The additional radar_network_mixed arm uses random training masks."
        ),
        "train_labels": "Complete future 10-minute rain outcomes from five official stations.",
        "inference_inputs": (
            "Full uses every feature in its arm. Hidden suppresses only the local "
            "station's observations at issue time."
        ),
        "evaluation_labels": (
            "Later complete 10-minute rain outcomes at the same stations. "
            "Every arm and inference setting uses the same rows within each period."
        ),
        "training_eligible_rows": len(train_rows),
        "training_sample_rows_per_arm": min(len(train_rows), 120_000),
        "site_ids": dict(zip(sites, CORE, strict=True)),
        "evaluations": evaluations,
    }
    (HERE / "e02.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
