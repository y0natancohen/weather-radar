"""Measure the effect of receiving a single donor at an unseen destination."""

import json

import numpy as np
from common import CORE, HERE, Network, assemble, fit, predict, summary
from experiment import design

ARM = "radar_network"
DIRECTIONS = (("coast", "kfar"), ("kfar", "coast"))


def compare(net, model, donor, destination, split):
    blocked = tuple(i for i in range(len(net.sites)) if i != donor)
    x_on, fields, rows = assemble(net, split, [destination], blocked, "hidden")
    x_off, off_fields, off_rows = assemble(net, split, [destination], (), "no_network")
    np.testing.assert_array_equal(rows, off_rows)
    np.testing.assert_array_equal(fields, off_fields)
    radar = [
        i
        for i, name in enumerate(fields)
        if name.startswith(("base_", "rad_", "sector_"))
    ]
    np.testing.assert_array_equal(x_on[:, radar], x_off[:, radar])

    donor_rates = [
        i for i, name in enumerate(fields) if name.startswith("peer_nearest")
    ]
    local = [i for i, name in enumerate(fields) if name.startswith("local_")]
    if np.isfinite(x_on[:, local]).any() or np.isfinite(x_off[:, donor_rates]).any():
        raise ValueError("Unexpected access to the destination or a blocked donor")

    available = np.isfinite(x_on[:, donor_rates]).any(axis=1)
    np.testing.assert_array_equal(
        design(x_on[~available], fields, ARM),
        design(x_off[~available], fields, ARM),
    )
    p_on = predict(model, x_on, fields, ARM)
    p_off = predict(model, x_off, fields, ARM)
    active = (rows[:, 4] == 1) & (rows[:, 5] == 1)
    scores_on = summary(rows, p_on)
    scores_off = summary(rows, p_off)
    return {
        "official_verifier": str(net.sites[destination]),
        "scores": {"no_gauges": scores_off, "only_named_donor": scores_on},
        "gain": {
            name: scores_off[name]["brier"] - scores_on[name]["brier"]
            for name in ("active", "all")
        },
        "availability": {
            "any_donor_rate_active_cases": int(available[active].sum()),
            "any_donor_rate_all_cases": int(available.sum()),
            "per_rate_active_cases": {
                fields[i]: int(np.isfinite(x_on[active, i]).sum()) for i in donor_rates
            },
            "per_rate_all_cases": {
                fields[i]: int(np.isfinite(x_on[:, i]).sum()) for i in donor_rates
            },
        },
    }


def main():
    net = Network()
    out = {
        "experiment": 5,
        "fit": "Phase 47 radar-and-gauge boosting with random station masking, 2025",
        "gauge_input_delay_minutes": 30,
        "directions": {},
    }
    for donor_name, destination_name in DIRECTIONS:
        donor, destination = map(net.sites.index, (donor_name, destination_name))
        training_names = [name for name in CORE if name != destination_name]
        train = assemble(
            net,
            "train",
            [net.sites.index(name) for name in training_names],
            (destination,),
            "mixed",
        )
        if np.any(train[2][:, 1] == destination):
            raise ValueError("The destination supplied training labels")
        model = fit(*train, ARM)
        out["directions"][f"{donor_name}_to_{destination_name}"] = {
            "training_sites": training_names,
            "training_eligible_rows": len(train[2]),
            "periods": {
                split: compare(net, model, donor, destination, split)
                for split in ("test", "spring")
            },
        }
    (HERE / "e05.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
