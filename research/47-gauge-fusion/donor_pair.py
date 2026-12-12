"""Isolate information from one named neighboring gauge with a frozen model."""

import json
import pickle

from experiment import HERE, assemble, predict
from features47 import Network
from panel import CACHE
from results import verify


def main():
    net = Network()
    out = {}
    for target, donor in (("coast", "kfar"), ("kfar", "coast")):
        j, k = map(net.sites.index, (target, donor))
        arm = "radar_network"
        model = pickle.loads(
            (CACHE / f"fits-{target}-10" / (arm + ".pkl")).read_bytes()
        )
        for split in ("test", "spring"):
            preds = []
            for allowed in ((k,), ()):
                blocked = tuple(s for s in range(len(net.sites)) if s not in allowed)
                x, n, r = assemble(net, split, [j], blocked, "hidden")
                preds.append(predict(model, x, n, arm))
            row = verify(r, *preds, r[:, 4].astype(bool))
            row["same_model_all_gauges_hidden"] = row.pop("radar")
            out[f"{donor}-to-{target}-{split}"] = row
    (HERE / "paired-gauges.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
