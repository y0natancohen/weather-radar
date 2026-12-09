"""Issue a binary probability at a station from the frozen local observation archive."""

import argparse
import json
import pickle
import sys
from datetime import datetime

import numpy as np
from experiment import HERE, predict
from features47 import LEADS, Network
from panel import CACHE, CLOCK, index

sys.path.insert(0, str(HERE.parents[1] / "serving"))
import coast_binary


def coast_correction(features, names, lead, incumbent):
    fit = coast_binary.load_model()
    if names != fit["fields"]:
        raise ValueError("Incompatible correction feature order")
    weather = {
        name: float(value)
        for name, value in zip(names, features[0], strict=True)
        if not name.startswith("base_") and np.isfinite(value)
    }
    return coast_binary.predict(fit, lead, incumbent, True, weather)["wet_probability"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station")
    parser.add_argument("issue", help="Five-minute ISO timestamp with UTC offset")
    parser.add_argument("lead", type=int, choices=LEADS)
    parser.add_argument(
        "--arm", choices=("all_deep", "radar_network", "radar"), default="all_deep"
    )
    parser.add_argument(
        "--active-coast-reference",
        type=float,
        help="Wet probability from the phase 43 Coast reference, only for issues passing its active gate",
    )
    a = parser.parse_args()
    t = datetime.fromisoformat(a.issue)
    if t.utcoffset() is None or t.second or t.microsecond or t.minute % 5:
        parser.error("Supply an offset-aware five-minute issue time")
    i = index(int(t.timestamp()) // 60)
    if not 264 <= i < len(CLOCK) - a.lead // 5:
        parser.error("Issue outside the supported archive grid")
    net = Network()
    if a.station not in net.sites:
        parser.error("Unknown station. Choices: " + ", ".join(net.sites))
    x, n, _, _ = net.features(
        np.array([i]), net.sites.index(a.station), a.lead, mode="full"
    )
    avail = [k for k, v in zip(n, x[0]) if np.isfinite(v) and not k.startswith("base_")]
    if not avail:
        parser.error("No source observations or forecasts are usable at this issue")
    model = pickle.loads((CACHE / "fits-pooled-10" / (a.arm + ".pkl")).read_bytes())
    out = {
        "station": a.station,
        "issue": t.isoformat(),
        "lead_minutes": a.lead,
        "model": a.arm,
        "probability": float(predict(model, x, n, a.arm)[0]),
        "available_families": sorted({k.split("_")[0] for k in avail}),
    }
    if a.active_coast_reference is not None:
        if a.station != "coast" or not 0 <= a.active_coast_reference <= 1:
            parser.error(
                "Active reference must be a Coast probability between zero and one"
            )
        out["corrected_incumbent"] = coast_correction(
            x, n, a.lead, a.active_coast_reference
        )
    print(json.dumps(out))


if __name__ == "__main__":
    main()
