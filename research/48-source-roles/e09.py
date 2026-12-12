"""Switch municipal peer observations on for a frozen forecast at unseen stations."""

import csv
import gzip
import json

import numpy as np
from common import CORE, HERE, PHASE47, Network, assemble, fit, predict, summary

ARMS = ("radar_network", "all_masked")


def city_station_names():
    with gzip.open(PHASE47 / "municipal.csv.gz", "rt") as stream:
        stations = {
            row["map_station_id"]: row["station"]
            for row in csv.DictReader(stream)
            if row["map_station_id"] not in ("82", "83")
        }
    if len(stations) != 12:
        raise ValueError(f"Expected 12 municipal gauges, found {len(stations)}")
    return stations


def score_pair(rows, x_off, x_on, fields, arm, model, city, network):
    offline = summary(rows, predict(model, x_off, fields, arm))
    online = summary(rows, predict(model, x_on, fields, arm))
    scores = {}
    for population in offline:
        a, b = offline[population], online[population]
        scores[population] = {
            "cases": a["cases"],
            "wet": a["wet"],
            "site_lead_cells": a["cells"],
            "official_only_brier": a["brier"],
            "municipal_peers_brier": b["brier"],
            "brier_improvement": a["brier"] - b["brier"],
            "improvement_by_lead": {
                lead: score - b["by_lead"][lead] for lead, score in a["by_lead"].items()
            },
            "improvement_by_station": {
                network.sites[index]: a["by_site"][str(index)]
                - b["by_site"][str(index)]
                for index in city
            },
            "official_only": a,
            "municipal_peers": b,
        }
    return scores


def main():
    network = Network()
    city_names = city_station_names()
    city = [network.sites.index(station) for station in city_names]
    official = [network.sites.index(station) for station in CORE]
    excluded_training = tuple(i for i in range(len(network.sites)) if i not in official)
    personal = tuple(i for i in excluded_training if i not in city)
    if any((site, 10) not in network.labels for site in city):
        raise ValueError("Expected ten-minute labels for all municipal gauges")

    train, fields, train_rows = assemble(
        network, "train", official, excluded_training, "mixed"
    )
    assert not np.isin(train_rows[:, 1], city).any()
    models = {arm: fit(train, fields, train_rows, arm) for arm in ARMS}

    x_off, names_off, rows = assemble(
        network, "city", city, excluded_training, "hidden"
    )
    x_on, names_on, paired_rows = assemble(network, "city", city, personal, "hidden")
    np.testing.assert_array_equal(rows, paired_rows)
    assert fields == names_off == names_on

    peer = np.array([name.startswith(("peer_", "geom_")) for name in fields])
    np.testing.assert_array_equal(x_off[:, ~peer], x_on[:, ~peer])
    changed = ~np.isclose(x_off[:, peer], x_on[:, peer], rtol=0, atol=0, equal_nan=True)
    if not changed.any():
        raise ValueError("Municipal observations did not change any peer feature")
    station_coverage = {}
    for site in city:
        mask = rows[:, 1] == site
        issue = rows[mask, 0]
        donors = [other for other in city if other != site]
        # The shared features sample station history at issue minus thirty minutes.
        donor_rate = network.history[issue[:, None] - 6, donors, 0]
        station_coverage[network.sites[site]] = {
            "name": city_names[network.sites[site]],
            "cases": int(mask.sum()),
            "wet": int(rows[mask, 3].sum()),
            "cases_any_observed_municipal_peer": int(
                np.isfinite(donor_rate).any(axis=1).sum()
            ),
            "cases_any_wet_municipal_peer": int((donor_rate > 0).any(axis=1).sum()),
            "cases_any_peer_feature_changed": int(changed[mask].any(axis=1).sum()),
        }

    payload = {
        "experiment": 9,
        "primary_arm": ARMS[0],
        "training_predictors": "Issued radar and historic official gauge history with station masking. Secondary arm adds all available phase 47 weather sources.",
        "training_labels": list(CORE),
        "training_complete_rows": len(train_rows),
        "inference": "Official gauge history in both replays. In the municipal peers replay, add all observable 30-minute-lagged municipal peer histories except the verifier.",
        "evaluation": "Ten-minute municipal outcomes, December 7–9, 2026. Each forecast omits the verifying station from both predictor arms.",
        "days_nominal": 3,
        "municipal_peer_feature_changed_cases": int(changed.any(axis=1).sum()),
        "coverage_by_station": station_coverage,
        "scores": {
            arm: score_pair(rows, x_off, x_on, fields, arm, model, city, network)
            for arm, model in models.items()
        },
    }
    HERE.joinpath("e09.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
