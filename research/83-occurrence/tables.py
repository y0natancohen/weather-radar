"""Generate aggregate comparison tables and private case notes from the scored rows."""

import csv
import sys
from pathlib import Path


def report(out):
    def rows(name):
        with (out / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    scores = {(r["role"], r["model"], r["lead"]): r for r in rows("scores")}
    calls = {(r["role"], r["model"], r["lead"], r["rule"]): r for r in rows("calls")}
    pairs = {(r["role"], r["model"], r["metric"]): r for r in rows("paired")}

    def fmt(v, d=6):
        return f"{float(v):.{d}f}" if v != "" else "—"

    md = [
        "# Phase 83 comparison tables",
        "",
        "One Coast dataset has 1,217 matched issues. Only the 561 benchmark rows rank models. The 656 cutoff fit rows give diagnostic results. The last nine fits used benchmark labels and have diagnostic scores only. Now stays unchanged. The [study](README.md) defines each row. Native variants recompute the hour intensity mixture. Other contrasts preserve the original conditional anchor shares.",
        "",
    ]
    for role in ["Benchmark", "Cutoff fit"]:
        names = [k for a, k, l in scores if a == role and l == "all"]
        md.extend(
            [
                f"## {role}",
                "",
                "RPS columns cover the four anchors, three future anchors, +60 alone and nine intermediate leads. Brier and F1 pool future rain. H+ reports original Heavy+ misses recovered and hits lost. ΔFP counts net extra dry calls. Burst misses use the official burst slice. All decisions use the released cutoffs.",
                "",
                "| Model | RPS | Future | +60 | Middle | Brier | F1 | H+ gain / loss | ΔFP | Burst misses |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k in names:
            v = [fmt(scores[role, k, l]["rps"], 8) for l in ["all", "future", "60", "middle"]]
            m = calls[role, k, "future", "fixed"]
            v.extend(
                [
                    fmt(scores[role, k, "future"]["brier"]),
                    fmt(m["f1"], 4),
                    m["recovered"] + " / " + m["lost"],
                    m["fp_change"],
                    m["burst_miss"],
                ]
            )
            md.append("| " + k + " | " + " | ".join(v) + " |")
        md.extend(
            [
                "",
                "### Paired RPS sensitivity",
                "",
                "Candidate minus release. Percentile limits resample the original groups 10,000 times with replacement, preserving within-group pairing and issue counts. Omit range drops one group at a time. No adjustment for search or prior use of these observations.",
                "",
                "| Model | ΔRPS | Low 95% | High 95% | Omit min | Omit max |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for k in names:
            m = pairs[role, k, "rps"]
            md.append(
                "| "
                + k
                + " | "
                + " | ".join(fmt(m[key], 8) for key in ("delta", "low", "high", "omit_min", "omit_max"))
                + " |"
            )
        md.extend(
            [
                "",
                "### Released wet probabilities",
                "",
                "Median percentage for each actual class, brief bursts, and Heavy+ misses or hits. A dash means no observations.",
                "",
                "| Lead | Dry | Light | Moderate | Heavy | Violent | Burst | Miss | Hit |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        dist = {(r["lead"], r["category"]): r for r in rows("distributions") if r["role"] == role}
        for j in range(0, 61, 5):
            v = [
                fmt(float(dist[str(j), k]["median"]) * 100, 1) if (str(j), k) in dist else "—"
                for k in ("Dry", "Light", "Moderate", "Heavy", "Violent", "burst", "miss", "hit")
            ]
            md.append("| " + str(j) + " | " + " | ".join(v) + " |")
        md.extend(
            [
                "",
                "### Operating points at the hour",
                "",
                "Compare the released cutoff, an F1 cutoff fitted only on earlier issues when available, and an oracle at the role’s released dry false-alarm budget. The oracle takes the most permissive inclusive cutoff under that budget, respecting ties. It is an upper bound for that ordering. H+ shows misses. FP counts false alarms.",
                "",
                "| Model | Fixed H+ | Fixed FP | Earlier cutoff | Earlier H+ | Earlier FP | Earlier F1 | Oracle H+ | Oracle FP |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k in names:
            a = calls[role, k, "60", "fixed"]
            b = calls.get((role, k, "60", "earlier_F1"))
            c = calls[role, k, "60", "oracle_fp"]
            v = (
                [a["heavy_miss"], a["fp"]]
                + ([fmt(b["threshold"]), b["heavy_miss"], b["fp"], fmt(b["f1"], 4)] if b else ["—"] * 4)
                + [c["heavy_miss"], c["fp"]]
            )
            md.append("| " + k + " | " + " | ".join(v) + " |")
        md.append("")
    (out / "TABLES.md").write_text("\n".join(md))

    md = [
        "# All missed Heavy+ forecasts",
        "",
        "UTC. Each row is a separate forecast. S is the station after motion. R is the actual regional input, or the unused regional comparator at +15. Values are wet probabilities. Shortfall is in percentage points. The rate is the peak three-minute mean in mm/h. Signal changes use a common matched cutoff. Echo clues are diagnostics. See the viewer and windows.csv for context.",
        "",
    ]
    for role in ["Benchmark", "Cutoff fit"]:
        for lead in ("15", "30", "60"):
            md.extend(
                [
                    f"## {role} +{lead}",
                    "",
                    "| Issue | Target | Storm / episode | Five depths (mm) | Rate | S | R | Final | Shortfall | Evidence |",
                    "|---|---|---|---|---:|---:|---:|---:|---:|---|",
                ]
            )
            for r in rows("misses"):
                if r["role"] != role or r["lead"] != lead:
                    continue

                def above(k, r=r):
                    return float(r[k]) >= float(r["threshold"])

                note = []
                if float(r["p"]) < 0.10:
                    note.append("Below 10%")
                if float(r["shortfall"]) <= 0.05:
                    note.append("Within 5 pp")
                if above("phase51") and not above("station"):
                    note.append("Motion removed crossing")
                if lead == "15":
                    note.append("Station only")
                elif above("station"):
                    note.append("Station crossed alone")
                elif above("regional"):
                    note.append("Radar crossed alone")
                else:
                    note.append("Both below")
                if float(r["point"]) >= 0.5:
                    note.append("Point echo")
                else:
                    if float(r["nearby"]) >= 0.5:
                        note.append("Off-center ≤3.1 km")
                    if float(r["timing"]) >= 0.5:
                        note.append("Shifted ≤10 min")
                    if max(float(r["nearby"]), float(r["timing"])) < 0.5:
                        note.append("No close projection")
                if float(r["obs_rank"]) == 0:
                    note.append("Target pixel clear")
                if r["development"] == "1.0":
                    note.append("Emergence proxy")
                if not r["development"]:
                    note.append("Incomplete backtrack")
                v = [
                    r["issue"][5:16],
                    r["target"][5:16],
                    r["storm"] + " / " + r["episode"],
                    r["sequence_mm"],
                    r["peak_mmh"],
                    *[fmt(r[k], 4) for k in ("station", "regional", "p")],
                    fmt(100 * float(r["shortfall"]), 2),
                    ". ".join(note),
                ]
                md.append("| " + " | ".join(v) + " |")
            md.append("")
    (out / "cases.md").write_text("\n".join(md))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
