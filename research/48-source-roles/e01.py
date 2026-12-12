"""Fit radar-only rain probabilities against future official-gauge labels."""

from __future__ import annotations

import json

import numpy as np
from common import CORE, HERE, PHASE47, Network, assemble, fit, predict, summary
from experiment import design

FIT_LIMIT = 120_000
FIT_SEED = 4703
ARCHIVE_SCORE_TOLERANCE = 1e-8


def run() -> None:
    network = Network()
    sites = [network.sites.index(name) for name in CORE]
    features, names, training_rows = assemble(network, "train", sites, (), "full")
    radar_model = fit(features, names, training_rows, "radar")
    climate_model = fit(features, names, training_rows, "climate")
    outcomes = training_rows[:, 3]
    sample = np.random.default_rng(FIT_SEED).choice(
        len(outcomes), min(FIT_LIMIT, len(outcomes)), replace=False
    )
    archive = json.loads((PHASE47 / "scores.json").read_text())
    evaluations = {}
    for period in ("test", "spring"):
        features, names, rows = assemble(network, period, sites, (), "full")
        hidden, hidden_names, hidden_rows = assemble(
            network, period, sites, (), "no_network"
        )
        np.testing.assert_array_equal(rows, hidden_rows)
        np.testing.assert_array_equal(
            design(features, names, "radar"), design(hidden, hidden_names, "radar")
        )
        probabilities = predict(radar_model, features, names, "radar")
        hidden_probabilities = predict(radar_model, hidden, hidden_names, "radar")
        np.testing.assert_array_equal(probabilities, hidden_probabilities)

        radar = summary(rows, probabilities)
        climate = summary(rows, predict(climate_model, features, names, "climate"))
        archived = archive[f"{period}-10-full-0"]
        for population, archive_population in (
            ("active", "active"),
            ("all", "scheduled"),
        ):
            archived_score = archived[archive_population]["radar"]
            np.testing.assert_allclose(
                radar[population]["brier"],
                archived_score,
                atol=ARCHIVE_SCORE_TOLERANCE,
                rtol=0,
            )
            np.testing.assert_equal(
                [radar[population]["cases"], radar[population]["wet"]],
                [
                    archived[archive_population]["cases"],
                    archived[archive_population]["wet"],
                ],
            )
        evaluations[period] = {
            "radar": radar,
            "climate": climate,
            "all_gauges_hidden_at_inference_max_abs_probability_change": float(
                np.max(np.abs(probabilities - hidden_probabilities))
            ),
            "phase47_radar": {
                "active_brier": archived["active"]["radar"],
                "all_brier": archived["scheduled"]["radar"],
            },
        }

    result = {
        "experiment": 1,
        "training_predictors": "Phase 47 radar and sector features, location and lead",
        "training_labels": "Complete official ten-minute rain windows at the five historical gauges",
        "inference_predictors": "Same issue-time radar, location and lead features",
        "scoring_labels": "Later official gauge outcomes at the target location",
        "site_ids": {int(site): name for site, name in zip(sites, CORE, strict=True)},
        "training": {
            "eligible_rows": len(outcomes),
            "eligible_wet": int(outcomes.sum()),
            "eligible_wet_fraction": float(outcomes.mean()),
            "radar_fit_rows": len(sample),
            "radar_fit_wet": int(outcomes[sample].sum()),
            "radar_fit_wet_fraction": float(outcomes[sample].mean()),
            "climate_wet_probability": climate_model,
        },
        "evaluations": evaluations,
    }
    (HERE / "e01.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
