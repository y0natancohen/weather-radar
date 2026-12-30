"""Summarize aggregate results without redistributing the private panels."""

import csv
import json
import math
import sys
from itertools import permutations, product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PANELS = ("benchmark", "cutoff_fit")
METRICS = ("rps", "slices.burst", "slices.heavy", "slices.burst15", "brier.heavy_plus")
AXES = [("all", "center"), ("mean", "peak"), ("short", "through", "full", "taper", "half")]
FACTORS = ("eligibility", "target", "schedule")
BASES = ("v7", "radar", "midpoint", "pr68", "all_mean_taper", "center_peak_through")


def contrast(rows, metric):
    def score(name):
        value = rows[name]
        for field in metric.split("."):
            value = value[field]
        return value

    def improvement(a, b):
        return 100 * (score(a) - score(b)) / score("v7")

    matched = {}
    for i, axis in enumerate(AXES):
        for start, end in (
            ((axis[0], axis[1]),)
            if i != 2
            else (("taper", "through"), ("short", "through"), ("through", "full"), ("taper", "half"))
        ):
            pairs = {}
            for cell in product(*AXES):
                if cell[i] == start:
                    a = "_".join(cell)
                    b = "_".join(cell[:i] + (end,) + cell[i + 1 :])
                    pairs[a + " to " + b] = improvement(a, b)
            matched[start + " to " + end] = dict(average=mean(pairs.values()), pairs=pairs)
    interaction = {}
    for schedule in AXES[2]:

        def effect(pool, schedule=schedule):
            return improvement(pool + "_mean_" + schedule, pool + "_peak_" + schedule)

        interaction[schedule] = effect("center") - effect("all")

    start, end = BASES[-2:]
    effects = {k: [] for k in FACTORS}
    for order in permutations(range(3)):
        current = start.split("_")
        for i in order:
            before = "_".join(current)
            current[i] = end.split("_")[i]
            effects[FACTORS[i]].append(improvement(before, "_".join(current)))
    attribution = {k: mean(v) for k, v in effects.items()}
    total = improvement(start, end)
    if not math.isclose(sum(attribution.values()), total, abs_tol=1e-10):
        raise ArithmeticError("Incomplete attribution")
    return dict(matched=matched, interaction=interaction, attribution=attribution, total=total)


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, prefix + k + "_")
    elif isinstance(obj, list):
        for k, v in enumerate(obj):
            yield from flatten(v, prefix + str(k) + "_")
    else:
        yield prefix[:-1], obj


def export(folder, out):
    data = json.loads((folder / "results.json").read_text())
    contrasts, scores, bins = {}, [], []
    for panel in PANELS:
        entry = data[panel]
        rows = entry["rows"]
        contrasts[panel] = {m: contrast(rows, m) for m in METRICS}
        for rank, name in enumerate(entry["ranked"], 1):
            model = dict(panel=panel, model=name)
            row = rows[name].copy()
            for key, leads in (("leads", [0, 15, 30, 60]), ("mid_rps", [5, 10, 20, 25, 35, 40, 45, 50, 55])):
                row[key] = {str(h): v for h, v in zip(leads, row[key], strict=True)}
            record = dict(
                model,
                panel_rank=rank,
                core=name in data["core"],
                baseline=name in BASES,
                benchmark_review=data["review"][name],
                **dict(flatten(row)),
            )
            for base in BASES:
                pair = entry["uncertainty"]["comparisons"][base]
                record["gain_pct_vs_" + base] = 100 * (1 - row["rps"] / rows[base]["rps"])
                record["delta_vs_" + base] = row["rps"] - rows[base]["rps"]
                for kind in ("interval", "omit"):
                    for suffix, v in zip(("low", "high"), pair[kind][name], strict=True):
                        record[kind + "_" + suffix + "_vs_" + base] = v
            scores.append(record)
            detail = json.loads((folder / panel / (name + ".metrics.json")).read_text())
            for lead, item in detail["by_lead"].items():
                for boundary, values in item["reliability"].items():
                    bins.extend(dict(model, lead=lead, boundary=boundary, **v) for v in values)
    write_csv(out / "scores.csv", scores)
    write_csv(out / "reliability.csv", bins)
    for key, obj in (("results", data), ("contrasts", contrasts)):
        (out / (key + ".json")).write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
