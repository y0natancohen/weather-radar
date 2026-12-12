"""Collect paired contrasts from the ten experiments without pooling unlike targets."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    experiments = {
        i: json.loads((HERE / f"e{i:02d}.json").read_text()) for i in range(1, 11)
    }
    contrasts = []

    def add(i, period, question, a, b):
        for pop in ("active", "all"):
            left, right = a[pop], b[pop]
            if (left["cases"], left["wet"]) != (right["cases"], right["wet"]):
                raise ValueError(f"Unpaired case counts for {i}: {question}")
            contrasts.append(
                {
                    "experiment": i,
                    "period": period,
                    "comparison": question,
                    "population": pop,
                    "forecasts": left["cases"],
                    "wet": left["wet"],
                    "reference": left["brier"],
                    "candidate": right["brier"],
                    "gain": left["brier"] - right["brier"],
                }
            )

    for period in ("test", "spring"):
        a = experiments[1]["evaluations"][period]
        add(
            1,
            period,
            "Training prevalence → radar using gauge labels",
            a["climate"],
            a["radar"],
        )
        a = experiments[2]["evaluations"][period]["full"]
        for arm in ("radar_local", "radar_neighbors", "radar_network"):
            add(2, period, "Radar → " + arm, a["radar"], a[arm])
        a = experiments[3]["periods"][period]["aggregate"]
        for cond, v in a.items():
            add(3, period, cond + ": radar → all sources", v["radar"], v["all_full"])
        add(
            3,
            period,
            "Known full → strict holdout, all sources",
            a["known_full"]["all_full"],
            a["strict_holdout"]["all_full"],
        )
        for target, source in (("coast", "kfar"), ("kfar", "coast")):
            a = experiments[4]["periods"][period][target]["matched"]["matched"]
            add(
                4,
                period,
                "Verify " + target + ": own → " + source + " training labels",
                a[target],
                a[source],
            )
            a = experiments[5]["directions"][source + "_to_" + target]["periods"][
                period
            ]["scores"]
            add(
                5,
                period,
                "Verify " + target + ": expose live " + source,
                a["no_gauges"],
                a["only_named_donor"],
            )
        for condition, v in experiments[6]["evaluations"][period].items():
            add(
                6,
                period,
                condition + ": unmasked → random-mask training",
                v["unmasked"],
                v["random_station_masks"],
            )
        a = experiments[7]["evaluations"][period]["full"]["all_issues"]
        add(
            7,
            period,
            "Hard rain labels → rain plus teacher targets",
            a["hard_matched"],
            a["distilled_matched"],
        )
        for setting in ("pooled/" + period + "/full", "strict/" + period + "/hidden"):
            a = experiments[8]["scores"][setting]
            add(
                8,
                period,
                setting + ": matched gauge-only → auxiliary radar labels",
                a["gauge_only_matched"],
                a["gauge_and_future_radar"],
            )
            add(
                8,
                period,
                setting + ": broader gauge-only → auxiliary radar labels",
                a["gauge_only_unrestricted"],
                a["gauge_and_future_radar"],
            )
    for arm, v in experiments[9]["scores"].items():
        add(
            9,
            "municipal",
            arm + ": expose municipal peers",
            {p: t["official_only"] for p, t in v.items()},
            {p: t["municipal_peers"] for p, t in v.items()},
        )
    for subset in ("all_verified", "personal_available"):
        a = experiments[10]["strict_equal_site_mean"]
        for k in ("labels_1_inputs_0", "labels_0_inputs_1", "labels_1_inputs_1"):
            add(
                10,
                "personal",
                subset + ": official only → " + k,
                a["labels_0_inputs_0"][subset],
                a[k][subset],
            )
    (HERE / "comparisons.json").write_text(
        json.dumps(contrasts, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
