"""Attribute inference-time observations using paired masking and family-specific refits."""

import json

import numpy as np
from common import CORE, HERE, Network, assemble, fit, predict, summary
from experiment import ALL, ARMS

FAMILIES = {
    "local_gauge": {"local"},
    "neighbor_gauges": {"peer", "geom"},
    "radar": {"rad", "sector"},
    "surface_weather": {"surface"},
    "airport": {"airport"},
    "infrared": {"ir"},
    "upper_air": {"sonde"},
    "day_ahead_forecast": {"nwp"},
}


def main():
    network = Network()
    stations = [network.sites.index(s) for s in CORE]
    train, fields, labels = assemble(network, "train", stations, (), "full")
    base = fit(train, fields, labels, "all_full")
    tests = {
        key: assemble(network, key, stations, (), "full") for key in ("test", "spring")
    }
    result = {}
    for split, (x, names, rows) in tests.items():
        assert names == fields
        result[split] = {
            "all_sources": summary(rows, predict(base, x, names, "all_full"))
        }
    for family, groups in FAMILIES.items():
        arm = "excluding_" + family
        ARMS[arm] = (
            " ".join(n for n in ALL.split() if n not in groups),
            "boost",
            "full",
        )
        model = fit(train, fields, labels, arm)
        columns = [i for i, f in enumerate(fields) if f.split("_")[0] in groups]
        for split, (x, names, rows) in tests.items():
            masked = x.copy()
            masked[:, columns] = np.nan
            result[split][family] = {
                "availability": float(np.isfinite(x[:, columns]).any(axis=1).mean()),
                "hidden_at_inference": summary(
                    rows, predict(base, masked, fields, "all_full")
                ),
                "withheld_at_fit_and_inference": summary(
                    rows, predict(model, x, fields, arm)
                ),
            }
    (HERE / "source-families.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
