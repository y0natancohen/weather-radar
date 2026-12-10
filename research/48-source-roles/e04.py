"""Train at Coast and Kfar separately and score both radar models at each station."""

from __future__ import annotations

import json

import numpy as np
from common import HERE, Network, assemble, fit, predict, summary

STATIONS = ("coast", "kfar")
PERIODS = ("test", "spring")


def dataset(net, split, station):
    features, fields, rows = assemble(
        net, split, [net.sites.index(station)], (), "no_network"
    )
    columns = [
        i
        for i, name in enumerate(fields)
        if name == "base_lead" or name.startswith(("rad_", "sector_"))
    ]
    return features[:, columns], [fields[i] for i in columns], rows


def shared_indices(first, second):
    dtype = [("issue", np.int64), ("lead", np.int64)]
    keys = [
        np.rec.fromarrays([rows[:, 0], rows[:, 2]], dtype=dtype)
        for rows in (first, second)
    ]
    if any(len(key) != len(np.unique(key)) for key in keys):
        raise ValueError("Duplicate issue and lead at a station")
    _, a, b = np.intersect1d(*keys, assume_unique=True, return_indices=True)
    if not len(a):
        raise ValueError("The stations share no observed issue and lead pairs")
    np.testing.assert_array_equal(first[a][:, (0, 2)], second[b][:, (0, 2)])
    return a, b


def main():
    net = Network()
    base = {name: dataset(net, "train", name) for name in STATIONS}
    common_rows = shared_indices(*(base[name][2] for name in STATIONS))
    report = {
        "method": {
            "inputs": base["coast"][1],
            "label": "Completed 10-minute rain window from the source gauge only",
            "inference": "Relative radar fields centered on the destination and forecast lead",
            "estimator": "Phase 47 radar tree and fixed training configuration",
            "matched_training": "Identical issue and lead keys with complete labels at both stations",
            "matched_evaluation": "Identical issue and lead keys with complete outcomes at both stations",
        },
        "training": {},
        "periods": {},
    }
    models = {}
    for name, common in zip(STATIONS, common_rows, strict=True):
        x, fields, rows = base[name]
        for name_scope, indices in (
            ("all", np.arange(len(rows))),
            ("matched", common),
        ):
            models[name, name_scope] = fit(x[indices], fields, rows[indices], "radar")
            report["training"].setdefault(name, {})[name_scope] = {
                "eligible": len(indices),
                "fit": min(len(indices), 120_000),
                "wet_eligible": int(rows[indices, 3].sum()),
            }
    for period in PERIODS:
        tests = {name: dataset(net, period, name) for name in STATIONS}
        common_rows = shared_indices(*(tests[name][2] for name in STATIONS))
        station_scores = {}
        for name, common in zip(STATIONS, common_rows, strict=True):
            x, fields, rows = tests[name]
            if fields != base[name][1]:
                raise ValueError("Radar feature definitions changed between periods")
            station_scores[name] = {}
            for eval_scope, indices in (
                ("all", np.arange(len(rows))),
                ("matched", common),
            ):
                station_scores[name][eval_scope] = {
                    train_scope: {
                        source: summary(
                            rows[indices],
                            predict(
                                models[source, train_scope], x[indices], fields, "radar"
                            ),
                        )
                        for source in STATIONS
                    }
                    for train_scope in ("all", "matched")
                }
        report["periods"][period] = station_scores
    (HERE / "e04.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
