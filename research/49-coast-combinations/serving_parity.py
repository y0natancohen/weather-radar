"""Compare deployed expert and blend inference with the frozen research predictions."""

import json
import sys

import numpy as np
from blends import predict as blend_predict
from coast_packet import packets
from panels import (
    CACHE,
    HERE,
    Network,
    aligned_sum,
    coast_binary,
    e10,
    indices,
    load_panel,
)

sys.path.insert(0, str(HERE.parents[1] / "serving"))
import coast_blend


def main():
    net = Network()
    anchor = coast_binary.load_model()
    model = coast_blend.load_model()
    rng = np.random.default_rng(5010)
    spec = json.loads((HERE / "selection.json").read_text())["fits"]["signed_roles"]
    for split in ("test", "spring", "city"):
        if split == "city":
            e10.update_coast(net)
            coast = net.sites.index("coast")
            net.labels[coast, 10] = aligned_sum(net.data["rain"][:, coast], 5, 10)
        panel = (
            None
            if split == "test"
            else load_panel(split, CACHE / f"reference-{split}.npz")
        )
        if panel:
            expected = blend_predict(spec, panel)
            locations = indices(panel["rows"][:, :3])
        with np.load(CACHE / f"experts-{split}.npz") as expert:
            rows = expert["rows"]
            errors = []
            for lead in (15, 30, 60):
                eligible = np.flatnonzero(rows[:, 2] == lead)
                if panel:
                    eligible = [
                        i
                        for i in eligible
                        if tuple(rows[i, :3]) in locations
                        and panel["active"][locations[tuple(rows[i, :3])]]
                    ]
                take = rng.choice(eligible, 80, replace=False)
                for i, packet in zip(
                    take, packets(net, rows[take, 0], lead), strict=True
                ):
                    views = coast_blend.prepare_views(
                        anchor["fields"], packet["features"], lead, packet["subsets"]
                    )
                    p = coast_blend.expert_predictions(model, views)
                    errors.append(max(abs(v - expert[k][i]) for k, v in p.items()))
                    if panel:
                        j = locations[tuple(rows[i, :3])]
                        pred = coast_blend.predict(
                            model, anchor, lead, float(panel["base"][j]), True, **packet
                        )
                        np.testing.assert_allclose(
                            pred["wet_probability"], expected[j], rtol=0, atol=2e-7
                        )
            if max(errors) > 2e-6:
                raise ValueError((split, max(errors)))
            print(
                split,
                len(errors),
                "max expert probability error",
                max(errors),
                flush=True,
            )


if __name__ == "__main__":
    main()
