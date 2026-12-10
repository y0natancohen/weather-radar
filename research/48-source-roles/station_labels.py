"""Remove a station's training labels while preserving its predictor history."""

import json

import numpy as np
from common import CORE, HERE, Network, assemble, fit, predict, summary


def main():
    net = Network()
    sites = [net.sites.index(name) for name in CORE]
    x, names, train = assemble(net, "train", sites, (), "full")
    common_fit = fit(x, names, train, "all_full")
    result, collected = {}, {}
    for j in sites:
        keep = train[:, 1] != j
        other_labels = fit(x[keep], names, train[keep], "all_full")
        for split in ("test", "spring"):
            for mode in ("full", "hidden"):
                xt, fields, rows = assemble(net, split, [j], (), mode)
                key = f"{split}/{mode}"
                paired = [
                    predict(model, xt, fields, "all_full")
                    for model in (common_fit, other_labels)
                ]
                cell = {
                    "all_training_labels": summary(rows, paired[0]),
                    "target_labels_removed": summary(rows, paired[1]),
                }
                result.setdefault(key, {})[net.sites[j]] = cell
                collected.setdefault(key, []).append((rows, *paired))
    for key, packets in collected.items():
        rows, a, b = (np.concatenate(parts) for parts in zip(*packets, strict=True))
        result[key]["aggregate"] = {
            "all_training_labels": summary(rows, a),
            "target_labels_removed": summary(rows, b),
        }
    (HERE / "station-labels.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
