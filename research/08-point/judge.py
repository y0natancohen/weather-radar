"""Score the selection-locked point probability on calendar and enriched designs independently."""

import argparse
from collections import defaultdict
import csv
from datetime import UTC, datetime, timedelta
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import curves
import mixtures
from judge_point import gain_intervals

HERE = Path(__file__).resolve().parent
DATES = {
    "spring": ("2026-03-16", "2026-04-13"),
    "autumn": ("2026-10-12", "2026-11-23"),
    "march_2025": ("2025-03-01", "2025-03-29"),
    "spring_2026": ("2026-04-13", "2026-05-11"),
}


def load_csv(path):
    with gzip.open(path, "rt") as f:
        out = []
        for r in csv.DictReader(f):
            out.append(
                r
                | {
                    "y": int(r["y"]),
                    "w": float(r["w"]),
                    "horizon": int(r["horizon"]),
                    **{k: float(r[k]) for k in curves.RADAR},
                }
            )
        return out


def summarize(rows):
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows])
    values = {
        name: np.array([r[name] for r in rows])
        for name in ("p_growth", "p_live", "p_finalist")
    }
    dates = [
        datetime.fromisoformat(r["target_utc"]).astimezone(mixtures.TZ).date()
        if r.get("target_utc")
        else (
            datetime.strptime(r["scan"], "%Y%m%d%H%M")
            + timedelta(minutes=10 + r["horizon"])
        ).date()
        for r in rows
    ]
    wetdays = sorted({d.isoformat() for d, b in zip(dates, y) if b})
    losses = {name: (p - y) ** 2 for name, p in values.items()}
    out = {
        "n": len(rows),
        "wet": int(y.sum()),
        "wet_dates": len(wetdays),
        "wet_date_list": wetdays,
        "weighted_prevalence": float(w @ y / w.sum()),
        "models": {},
        "comparisons": {},
    }
    for name, p in values.items():
        loss = losses[name]
        out["models"][name[2:]] = dict(
            brier=float(w @ loss / w.sum()),
            nll=float(-np.average(np.log(np.where(y == 1, p, 1 - p)), weights=w)),
            wet_loss=float(np.average(loss[y == 1], weights=w[y == 1]))
            if y.any()
            else None,
            dry_loss=float(np.average(loss[y == 0], weights=w[y == 0]))
            if (y == 0).any()
            else None,
        )
    bins = np.digitize(values["p_finalist"], [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8])
    out["reliability"] = []
    for k in np.unique(bins):
        ix = bins == k
        out["reliability"].append(
            dict(
                bin=int(k),
                n=int(ix.sum()),
                rainy_dates=len({d for j, d in enumerate(dates) if ix[j] and y[j]}),
                mean_p=float(np.average(values["p_finalist"][ix], weights=w[ix])),
                observed=float(np.average(y[ix], weights=w[ix])),
            )
        )
    delta = losses["p_growth"] - losses["p_finalist"]
    for ref in ("growth", "live"):
        blocks = {}
        for split in {r["split"] for r in rows}:
            a, b = map(datetime.fromisoformat, DATES[split])
            blocks[split] = np.zeros((((b - a).days + 1) // 2, 4))
        for i, r in enumerate(rows):
            block = (
                dates[i] - datetime.fromisoformat(DATES[r["split"]][0]).date()
            ).days // 2
            loss = losses["p_" + ref][i]
            blocks[r["split"]][block] += w[i] * np.array(
                [1, loss, loss, losses["p_finalist"][i]]
            )
        out["comparisons"][ref] = gain_intervals([blocks[k] for k in sorted(blocks)])[
            "reference"
        ]
    out["echo_errors"] = {}
    g = np.array([r["growth"] for r in rows])
    for k, ix in (("weak", g < 0.35), ("strong", g >= 0.35)):
        for observed in (0, 1):
            mask = ix & (y == observed)
            if not mask.any():
                continue
            ranked = np.flatnonzero(mask)[np.argsort((w * delta)[mask])]

            def sample(j):
                return dict(
                    scan=rows[j]["scan"],
                    weight=w[j],
                    raw_growth=g[j],
                    baseline=values["p_growth"][j],
                    finalist=values["p_finalist"][j],
                )

            out["echo_errors"][k + ("_wet" if observed else "_dry")] = dict(
                n=int(mask.sum()),
                contribution=float(w[mask] @ delta[mask] / w.sum()),
                worst=sample(ranked[0]),
                best=sample(ranked[-1]),
            )
    return out


def freeze():
    path = HERE / "finalist-lock.json"
    names = (
        "curves-lock.json",
        "mixture-lock.json",
        "../07-point/lock.json",
        "REGISTER.md",
    )
    c, m, g = (json.loads((HERE / k).read_text()) for k in names[:3])
    best = min(c["rounds"], key=lambda r: r["selection"]["15"]["brier"])
    if best["variant"] != c["model"]["strategy"]:
        raise ValueError("Branch winner mismatch")
    values = {
        "growth": g["scores"]["growth"]["15"]["brier"],
        "mixture": m["selection"]["15"]["brier"],
        "curve": best["selection"]["15"]["brier"],
    }
    frozen = dict(
        winner=min(values, key=values.get),
        selection_brier=values,
        curve=best["variant"]["name"],
        mixture=m["winner"],
        source_hashes={
            k: hashlib.sha256((HERE / k).read_bytes()).hexdigest() for k in names
        },
    )
    if path.exists():
        old = json.loads(path.read_text())
        if any(old[k] != v for k, v in frozen.items()):
            raise ValueError("Existing frozen decision conflicts with selection")
    else:
        with path.open("x") as output:
            json.dump(frozen | {"utc": datetime.now(UTC).isoformat()}, output, indent=2)


def main():
    locked = json.loads((HERE / "finalist-lock.json").read_text())
    for name, sha in locked["source_hashes"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    groups = defaultdict(list)
    paths = [
        HERE / "panel.csv.gz",
        HERE / "cache/half-hour-panel.csv.gz",
        HERE / "new-epoch.csv.gz",
    ]
    if (
        hashlib.sha256(paths[-1].read_bytes()).hexdigest()
        != json.loads((HERE / "new-epoch-summary.json").read_text())["csv_sha256"]
    ):
        raise ValueError("External epoch checksum mismatch")
    keys = set()
    for path in paths:
        rows = load_csv(path)
        growth = mixtures.base(rows, "finalist")
        live = mixtures.base(rows, "reference")
        if locked["winner"] == "curve":
            final = curves.predict(
                rows, json.loads((HERE / "curves-lock.json").read_text())
            )
        elif locked["winner"] == "mixture":
            final = mixtures.predict(
                rows, json.loads((HERE / "mixture-lock.json").read_text())["model"]
            )
        else:
            final = growth
        for r, pg, pl, pf in zip(rows, growth, live, final, strict=True):
            s = r["sampling"]
            split = r["split"]
            h = r["horizon"]
            key = s, split, h, r["scan"]
            if key in keys:
                raise ValueError(f"Duplicate {key}")
            keys.add(key)
            r.update(p_growth=pg, p_live=pl, p_finalist=pf)
            groups[(s + "/" + split, h)].append(r)
            if s != "point_stratified":
                groups[(s + "/pooled", h)].append(r)
            if s in ("calendar", "calendar_halfhours"):
                for region in (split, "pooled"):
                    groups[("calendar_combined/" + region, h)].append(r)
    panels = {}
    for (group, h), rows in sorted(groups.items()):
        if len({r["scan"] for r in rows}) != len(rows):
            raise ValueError(group)
        panels.setdefault(group, {})[str(h)] = summarize(rows)
    at = lambda group: panels[group]["15"]["comparisons"]["growth"]
    checks = {
        "positive_selection": locked["selection_brier"][locked["winner"]]
        < locked["selection_brier"]["growth"],
        "positive_march_2025": at("point_stratified/march_2025")["brier_gain"] > 0,
        "positive_spring_2026": at("point_stratified/spring_2026")["brier_gain"] > 0,
        "positive_forward_enriched": at("enriched/pooled")["brier_gain"] > 0,
        "positive_forward_enriched_lower_bound": at("enriched/pooled")["ci"][0] > 0,
        "five_forward_rainy_dates": len(
            set(panels["enriched/pooled"]["15"]["wet_date_list"])
            | set(panels["point_stratified/spring_2026"]["15"]["wet_date_list"])
        )
        >= 5,
        "no_clear_scheduled_loss": at("calendar/pooled")["ci"][1] >= 0,
    }
    decision = dict(
        verdict="PROMOTE" if all(checks.values()) else "HOLD", checks=checks
    )
    (HERE / "results.json").write_text(
        json.dumps(dict(decision=decision, panels=panels), indent=1, allow_nan=False)
    )
    lines = [
        "# Frozen point-time calibration comparison",
        "",
        "Each target is the one-minute coastal gauge reading ending at the requested time. Skill is the percentage reduction in Brier error versus calibrated growth. Two-day paired intervals resample calendar blocks within each period, conditional on the drawn dry cases. Calendar and enriched samples from overlapping dates are evaluated separately.",
        "",
        f"Registered decision: **{decision['verdict']}**. Selection chose {locked['winner']} ({locked['curve']}).",
        "",
        "| Panel | Lead | Wet / scored | Wet dates | Growth Brier | Finalist Brier | Skill | 95% skill interval | Skill vs calibrated live |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, p in panels.items():
        for h, a in p.items():
            v = a["comparisons"]["growth"]
            b = a["models"]
            lines.append(
                f"| {label} | +{h} | {a['wet']} / {a['n']} | {a['wet_dates']} | {b['growth']['brier']:.6f} | {b['finalist']['brier']:.6f} | {v['brier_skill']:+.2%} | {v['skill_ci'][0]:+.2%} to {v['skill_ci'][1]:+.2%} | {a['comparisons']['live']['brier_skill']:+.2%} |"
            )
    lines += [
        "",
        "The original calendar uses fixed three- or six-hour scans. Half-hour companions use their own preceding four scheduled inputs. The combined calendar combines disjoint clock times. Enriched designs use the original inclusion weights. March 2025 predates the later training period; April–May 2026 follows training. Release-gate tests appear in [the full results](results.json), together with NLL, wet/dry error, reliability and weak/strong-echo cases (raw growth-score split at 0.35).",
    ]
    (HERE / "per-panel.md").write_text("\n".join(lines) + "\n")
    print(decision)
    print(
        [
            (
                k,
                v["15"]["comparisons"]["growth"]["brier_skill"],
                v["15"]["comparisons"]["growth"]["skill_ci"],
            )
            for k, v in panels.items()
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    if parser.parse_args().freeze:
        freeze()
    else:
        main()
