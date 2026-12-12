"""Exploratory asymmetric shrinkage for excessive upward Coast adjustments on dry cases."""

import argparse
import json

import numpy as np
from correction import corrected, data, design
from experiment import HERE
from features47 import Network
from results import verify


def apply(features, fields, incumbent, forecast, gate, quiet, rising):
    def col(k):
        return features[:, fields.index(k)]

    if gate == "uniform":
        supported = np.zeros(len(forecast), bool)
    elif gate == "radar_growth":
        supported = (col("sector_growth") > 0) | (col("sector_west_growth") > 0)
    elif gate == "local_tip":
        supported = col("local_rate") > 0
    elif gate == "either":
        supported = (
            (col("sector_growth") > 0)
            | (col("sector_west_growth") > 0)
            | (col("local_rate") > 0)
        )
    else:
        raise ValueError(gate)
    change = forecast - incumbent
    return (
        incumbent
        + np.minimum(change, 0)
        + np.maximum(change, 0) * np.where(supported, rising, quiet)
    )


def main(archive):
    fit = json.loads((HERE / "coast-correction-fit.json").read_text())
    net = Network()
    with np.load(archive) as a:
        ref = {k: a[k] for k in ("split", "active", "reference", "y", "issue", "lead")}

    def rows(split):
        d = data(net, split, ref)
        x, fields, r, p = d
        np.testing.assert_array_equal(fields, fit["fields"])
        pars = tuple(np.asarray(fit[k]) for k in ("mean", "scale", "coefficients"))
        raw = p + fit["weight"] * (
            corrected(design(d, set(fit["families"])), p, pars) - p
        )
        return x, fields, r, p, raw

    def assess(packet, params):
        x, fields, r, p, raw = packet
        prediction = p if params is None else apply(x, fields, p, raw, *params)
        score = verify(r, prediction, p, np.ones(len(r), bool))
        score["incumbent"] = score.pop("radar")
        score["dry_increase"] = float((prediction - p)[r[:, 3] == 0].mean())
        return score

    selection = rows("select")
    choices = {"incumbent": None}
    for gate in ("uniform", "radar_growth", "local_tip", "either"):
        for quiet in (0, 0.25, 0.5, 0.75, 1):
            for rising in (quiet,) if gate == "uniform" else (1,):
                choices[f"{gate}-{quiet}-{rising}"] = (gate, quiet, rising)
    metrics = {name: assess(selection, v) for name, v in choices.items()}
    winner = min(
        (name for name, v in metrics.items() if v["dry_increase"] <= 0.01),
        key=lambda k: metrics[k]["model"],
    )
    test = rows("test")
    result = {
        "choice": winner,
        "parameters": choices[winner],
        "selection": metrics,
        "confirmation": assess(test, choices[winner]),
    }
    (HERE / "dry-risk.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    main(parser.parse_args().archive)
