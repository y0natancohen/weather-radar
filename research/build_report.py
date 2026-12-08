# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3", "plotly>=6,<8"]
# ///
"""Bank the closed experiment and render a standalone report. Use --rebuild to reuse its snapshot."""

import argparse
import json
import re
from datetime import datetime, timedelta
from html import escape
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "01-results"
INC = "lk:nearest:0.50"
LEADS = (5, 10, 15, 30, 60)
PHASES = (
    "01-development-motion",
    "02-development-footprint",
    "03-selection",
    "04-blind-test",
)
NAMES = ("Motion comparison", "Interpolation and smoothing", "Selection", "Blind test")
ZONES = ("central", "outer", "home")


def read(path):
    return json.loads(path.read_text())


def display(value, digits=3, sign=False):
    if value is None:
        return "—"
    return format(value, f"{'+' if sign else ''}.{digits}f")


def arm_name(config):
    family, mode, cutoff = config.split(":")
    family_label = {
        "lk": "Lucas–Kanade",
        "four": "Four-frame Lucas–Kanade",
        "ranks": "Intensity-rank Lucas–Kanade",
        "shift": "Single translation",
        "reverse_lk": "Reversed Lucas–Kanade",
        "stationary": "Stationary",
    }[family]
    if mode == "nearest":
        return family_label
    mode_label = {
        "linear": "bilinear",
        "1": "1-pixel smoothing",
        "2": "2-pixel smoothing",
        "blend": "motion blend",
    }[mode]
    return f"{family_label} · {mode_label} ≥ {cutoff}"


def summarize_episodes(records):
    """Count hours from first through last wet observation, bridging at most five dry hours."""
    events, active, pending = [], [], []
    previous = None
    for record in records:
        t = datetime.fromisoformat(record["t"])
        if previous is not None and t <= previous:
            raise ValueError(
                "Episode records must have strictly increasing hourly origin times"
            )
        if previous is not None and t - previous != timedelta(hours=1):
            if active:
                events.append(active)
            active, pending = [], []
        if record["wet"]:
            active.extend(pending)
            active.append(record)
            pending = []
        elif active:
            pending.append(record)
            if len(pending) == 6:
                events.append(active)
                active, pending = [], []
        previous = t
    if active:
        events.append(active)

    out = []
    for event in events:
        counts = np.sum([h["counts"] for h in event], axis=0)
        scores = []
        for arm in counts:
            if np.any(arm[:2, 1] == 0):
                scores.append(None)
            else:
                scores.append(float(np.dot([0.6, 0.4], arm[:2, 0] / arm[:2, 1])))
        change = None if None in scores else scores[1] - scores[0]
        out.append(
            {
                "start": event[0]["t"],
                "end": event[-1]["t"],
                "hours": len(event),
                "wet_hours": sum(h["wet"] for h in event),
                "incumbent": scores[0],
                "candidate": scores[1],
                "change": change,
            }
        )
    return out


def live_scan_age(path):
    pattern = re.compile(
        r"^(\d{4}-[\d-]+ [\d:]+) (I[DS]T) \| IMS scan (\d{4}-[\d-]+ [\d:]+) (I[DS]T) \|"
    )
    seen = {}
    dated_polls = 0
    for line in path.read_text().splitlines():
        m = pattern.search(line)
        if m:
            check, tz, scan, scan_tz = m.groups()
            # Local scan strings contain offsets implicitly, including across DST boundaries.
            offsets = {"IST": 2, "IDT": 3}
            check_utc = datetime.fromisoformat(check) - timedelta(hours=offsets[tz])
            scan_utc = datetime.fromisoformat(scan) - timedelta(hours=offsets[scan_tz])
            dated_polls += 1
            delta = (check_utc - scan_utc).total_seconds() / 60
            key = (scan, scan_tz)
            if key not in seen or delta < seen[key]:
                seen[key] = delta
    ages = list(seen.values())
    return {
        "scans": len(ages),
        "polls": dated_polls,
        "first": min(seen)[0] if ages else None,
        "last": max(seen)[0] if ages else None,
        "median": float(np.median(ages)) if ages else None,
        "p95": float(np.quantile(ages, 0.95)) if ages else None,
    }


def bank():
    locked = read(OUT / "locked-finalist.json")
    verdict = read(OUT / "verdict.json")
    phases = []
    history = [
        json.loads(line)
        for line in (ROOT / "runs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    for name in PHASES:
        stage = read(OUT / f"{name}.json")
        meta = stage["meta"]
        runs = [
            r
            for r in history
            if r["phase"] == name
            and r["status"] == "completed"
            and r["dataset_fingerprint"] == meta["fingerprint"]
            and r["code_fingerprint"] == meta["code_hash"]
        ]
        arm_data = {}
        for arm, entry in stage["arms"].items():
            matches = [r for r in runs if r["config_delta"] == arm]
            if len(matches) != 1 or matches[0]["metrics_val"] != entry["metrics"]:
                raise ValueError(f"Evidence mismatch for {name} / {arm}")
            arm_data[arm] = {
                "metrics": entry["metrics"],
                "run_id": matches[0]["run_id"],
            }
        first_day = datetime.fromisoformat(runs[0]["split_params"][0]).date()
        days = np.asarray(stage["arms"][INC]["days"])
        # Each home pixel contributes one case per forecast, regardless of echo state.
        day_rows = [
            {
                "date": (first_day + timedelta(days=i)).isoformat(),
                "cases": int(d[2, 2, 4]),
                "central_wet": int(d[2, 0, 2]),
                "central_total": int(d[2, 0, 4]),
                "outer_wet": int(d[2, 1, 2]),
                "outer_total": int(d[2, 1, 4]),
                "home_wet": int(d[2, 2, 2]),
            }
            for i, d in enumerate(days)
        ]
        if sum(r["cases"] for r in day_rows) != meta["valid"]:
            raise ValueError(f"Case count mismatch for {name}")
        phases.append({"meta": meta, "arms": arm_data, "daily": day_rows})
    records = read(OUT / "blind-hourly.json")
    if len(records) != phases[-1]["meta"]["valid"]:
        raise ValueError("Hourly storm evidence differs from pooled blind test")
    if list(phases[-1]["arms"]) != [INC, locked["finalist"]]:
        raise ValueError("Unexpected forecast order in blind hourly records")
    issues = [
        {
            "phase": r["phase"],
            "arm": r["config_delta"],
            "status": r["status"],
            "error": r["error"],
        }
        for r in history
        if r["status"] != "completed"
    ]
    return {
        "phases": phases,
        "locked": locked,
        "verdict": verdict,
        "episodes": summarize_episodes(records),
        "lag": live_scan_age(ROOT.parent / "rain.log"),
        "failed_runs": issues,
    }


def table(headers, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{escape(str(v))}</th>" for v in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def chart(fig, label, include_js=False):
    fig.update_layout(
        template="plotly_white",
        height=330,
        margin={"l": 55, "r": 16, "t": 16, "b": 56},
        font={"family": "Arial, sans-serif", "color": "#1a3342", "size": 13},
        legend={"orientation": "h", "y": -0.25},
        paper_bgcolor="#ffffff",
    )
    return (
        '<div aria-label="'
        + escape(label)
        + '">'
        + fig.to_html(
            full_html=False,
            include_plotlyjs=include_js,
            config={"responsive": True, "displaylogo": False},
        )
        + "</div>"
    )


def build(d):
    phases, locked, v = d["phases"], d["locked"], d["verdict"]
    finalist = locked["finalist"]
    blind = phases[-1]["arms"]
    caption = (
        "Recommend champion promotion"
        if v["verdict"] == "PROMOTE"
        else "Retain the incumbent"
    )
    o = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Tel Aviv radar forecast study</title><style>',
        "body{margin:0;background:#f5f6f4;color:#172d36;font:16px/1.55 system-ui,sans-serif}main{max-width:1060px;margin:auto;padding:32px 24px 64px}header,section{background:white;padding:24px 28px;margin:0 0 18px;border:1px solid #d9e1df;border-radius:8px}h1,h2,h3{line-height:1.2}h1{font-size:clamp(2.0rem,5vw,3.4rem);margin:.3em 0}h2{font-size:1.5rem;margin-top:.1em}h3{font-size:1.05rem}a{color:#005d74}strong{color:#084f5a}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:12px 0 20px}th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #e1e6e5;white-space:nowrap;font-size:.88rem}th{color:#35515e}th:first-child,td:first-child{text-align:left}summary{cursor:pointer;font-weight:650;margin:12px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.82rem}.note{color:#53646a}@media(max-width:650px){main{padding:10px}header,section{padding:15px}}@media print{main{max-width:none;padding:0}section{break-inside:avoid}}",
        "</style><main><header><h1>Tel Aviv radar forecast study</h1><p>24 November 2025–15 February 2026 · Israel Meteorological Service radar · Jerusalem local time</p>",
        f"<h2>{caption}</h2><p>The locked challenger, <strong>{escape(arm_name(finalist))}</strong>, changed the blind 15-minute score by <strong>{display(v['test']['gain15'], sign=True)}</strong>. The paired 95% interval was {display(v['paired_interval'][0], sign=True)} to {display(v['paired_interval'][1], sign=True)}. The promotion threshold was +0.010.</p></header>",
        "<section><h2>1. What the forecast predicts</h2><p>At each hourly start, predict an IMS radar echo at each pixel 5, 10, 15, 30 and 60 minutes later. A correct wet prediction adds a hit. The critical success index (CSI) divides hits by the union of predicted and observed echoes. A score of 1 means perfect overlap. The selection score gives 60% weight to CSI in the central 16 × 16 pixels (about 10 km across) and 40% to the rest of the 66 × 66 pixel Tel Aviv domain. The home pixel is scored separately.</p></section>",
        "<section><h2>2. Blind test by forecast horizon</h2>",
    ]
    fig = go.Figure()
    for arm, color in [(INC, "#647680"), (finalist, "#008078")]:
        fig.add_scatter(
            x=LEADS,
            y=blind[arm]["metrics"]["weighted"],
            mode="lines+markers",
            name=arm_name(arm),
            line={"color": color, "width": 3},
        )
    fig.update_xaxes(title="Minutes after radar scan", tickvals=LEADS)
    fig.update_yaxes(title="Weighted CSI", rangemode="tozero")
    o += [chart(fig, "Weighted CSI for finalist and incumbent by lead time", True)]
    for zone in ("weighted", *ZONES, "brier"):
        o += [
            table(
                [
                    {
                        "weighted": "Weighted CSI",
                        "central": "Central Tel Aviv CSI",
                        "outer": "Outer area CSI",
                        "home": "Home pixel CSI",
                        "brier": "Weighted Brier score",
                    }[zone],
                    *[f"+{i} min" for i in LEADS],
                ],
                [
                    [arm_name(a), *[display(x) for x in blind[a]["metrics"][zone]]]
                    for a in (INC, finalist)
                ],
            )
        ]
    o += [
        '<p class="note">Brier score is mean squared error of the fractional echo prediction before applying the decision threshold. Lower is better. The score evaluates an echo at one exact lead time. Estimating the chance of rain reaching the ground at home at any point within an hour requires a separate target and calibration check.</p></section>',
        "<section><h2>3. Promotion decision</h2>",
    ]
    selection, test = v["selection"], v["test"]
    o += [
        table(
            ["Criterion", "Required", "Selection", "Blind test"],
            [
                [
                    label,
                    threshold,
                    display(selection[key], sign=True),
                    display(test[key], sign=True),
                ]
                for key, label, threshold in [
                    ("gain15", "Weighted 15-minute gain", "≥ +0.010"),
                    ("central15", "Central 15-minute gain", "≥ 0"),
                    ("gain30", "Weighted 30-minute change", "≥ −0.010"),
                    ("gain60", "Weighted 60-minute change", "≥ −0.010"),
                ]
            ],
        )
    ]
    uncertainty = go.Figure()
    lo, hi = v["paired_interval"]
    if lo is not None and hi is not None:
        uncertainty.add_scatter(
            x=[lo, hi],
            y=["Blind test", "Blind test"],
            mode="lines",
            line={"width": 5, "color": "#97cbc7"},
            name="Paired 95% interval",
        )
    uncertainty.add_scatter(
        x=[selection["gain15"], test["gain15"]],
        y=["Selection", "Blind test"],
        mode="markers",
        marker={"size": 12, "color": "#005d65"},
        name="Observed gain",
    )
    uncertainty.add_vline(x=0, line_color="#7d8388", line_dash="dot")
    uncertainty.add_vline(
        x=0.01,
        line_color="#b24e1f",
        line_dash="dash",
        annotation_text="Promotion threshold",
        annotation_position="top right",
    )
    uncertainty.update_xaxes(title="Challenger minus incumbent, weighted 15-minute CSI")
    o.append(
        chart(uncertainty, "Paired 95% blind test interval and required improvement")
    )
    o += [
        f"<p>Paired two-day-block bootstrap over the blind test, seed 42. {v['valid_draws']:,} of 2,000 draws yielded finite gains; at least 1,900 and a positive lower 95% bound were required. Coverage gate: {'passed' if v['coverage_passed'] else 'failed'}. Mechanical verdict: <strong>{escape(v['verdict'])}</strong>. A promotion requires owner review.</p></section>",
        "<section><h2>4. Which rainy episodes improved?</h2>",
    ]
    ep = d["episodes"]
    valid = [x for x in ep if x["change"] is not None]
    wins = sum(x["change"] > 1e-12 for x in valid)
    losses = sum(x["change"] < -1e-12 for x in valid)
    o += [
        f"<p>The challenger improved in <strong>{wins} of {len(valid)}</strong> scorable wet episodes, declined in {losses}, and tied in {len(valid) - wins - losses}. {len(ep) - len(valid)} had an undefined zone CSI. These are radar-defined episodes, which may split or combine meteorological storms.</p>",
        "<p>Each episode runs from its first through last hourly central echo and includes intervening dry gaps up to five hours. Six consecutive dry hours or a gap in the available origin times starts a new episode. Each within-episode score pools +15-minute hits and unions in the two zones before taking the registered weighted average. The main study score also includes dry hours outside these episodes.</p>",
        "<details><summary>Episode-level scores</summary>",
        table(
            [
                "First wet scan",
                "Last wet scan",
                "Wet hours",
                "Incumbent",
                "Challenger",
                "Change",
            ],
            [
                [
                    r["start"].replace("T", " ")[:16],
                    r["end"].replace("T", " ")[:16],
                    r["wet_hours"],
                    display(r["incumbent"]),
                    display(r["candidate"]),
                    display(r["change"], sign=True),
                ]
                for r in ep
            ],
        ),
        "</details></section>",
        "<section><h2>5. Dataset coverage and delivery lag</h2><p>Each of three consecutive four-week periods schedules 670 hourly starts. The first and last hours are excluded so all inputs and targets stay inside one split. Four past scans and all five target scans must exist for each retained forecast. Each split requires at least 80% complete starts and four days with a central echo at +15 minutes.</p>",
    ]
    unique = [phases[i] for i in (0, 2, 3)]
    rows = []
    daily = []
    for label, p in zip(("Development", "Selection", "Blind test"), unique):
        m = p["meta"]
        ds = p["daily"]
        wet = sum(day["central_wet"] for day in ds)
        total = sum(day["central_total"] for day in ds)
        rows.append(
            [
                label,
                ds[0]["date"],
                ds[-1]["date"],
                f"{m['valid']}/{m['scheduled']}",
                f"{100 * m['valid'] / m['scheduled']:.1f}%",
                m["wet_days"],
                f"{100 * wet / total:.2f}%",
            ]
        )
        daily.extend(
            [
                [
                    day["date"],
                    day["cases"],
                    day["central_wet"],
                    day["outer_wet"],
                    day["home_wet"],
                ]
                for day in ds
            ]
        )
    lag = d["lag"]
    o += [
        table(
            [
                "Split",
                "First date",
                "Last date",
                "Complete starts",
                "Coverage",
                "Wet days",
                "Central echo frequency",
            ],
            rows,
        ),
        "<details><summary>Daily coverage and observed echoes at +15 minutes</summary>",
        table(
            [
                "Date",
                "Complete starts",
                "Central wet pixel-scans",
                "Outer wet pixel-scans",
                "Wet home scans",
            ],
            daily,
        ),
        "</details>",
    ]
    if lag["scans"]:
        o += [
            f"<p>The separate live logger saw {lag['scans']} unique dated scans from {escape(lag['first'])} to {escape(lag['last'])} in {lag['polls']} dated checks. At the first logged check for each scan, its median age was {display(lag['median'], 1)} minutes and its 95th percentile was {display(lag['p95'], 1)} minutes. This is a local polling measurement taken later. Historical delivery times and warning actually delivered during the blind test are unknown.</p>"
        ]
    else:
        o += ["<p>The local log contained no dated scans to estimate delivery age.</p>"]
    o += [
        "</section><section><h2>6. Every experiment</h2><p>The first development round selected a tracker. The second round varied how its moved rain field was interpolated, smoothed, blended and thresholded. Selection tested the two shortlisted challengers on fresh weeks. Only the locked finalist and incumbent entered the final test.</p>"
    ]
    for index, p in enumerate(phases):
        rows = []
        ref = p["arms"][INC]["metrics"]
        for arm, values in p["arms"].items():
            metrics = values["metrics"]
            gain = metrics["weighted"][2] - ref["weighted"][2]
            if arm == INC:
                decision = "Reference"
            elif arm in ("stationary:nearest:0.50", "reverse_lk:nearest:0.50"):
                decision = "Control"
            elif index < 2:
                decision = (
                    "Shortlisted" if arm in locked["shortlist"] else "Did not advance"
                )
            elif index == 2:
                decision = "Locked finalist" if arm == finalist else "Did not advance"
            else:
                decision = v["verdict"]
            rows.append(
                [
                    arm_name(arm),
                    *[display(x) for x in metrics["weighted"]],
                    display(gain, sign=True),
                    decision,
                ]
            )
        o += [
            f"<h3>{NAMES[index]}</h3>",
            table(
                [
                    "Configuration",
                    "+5",
                    "+10",
                    "+15",
                    "+30",
                    "+60",
                    "15-min change",
                    "Decision",
                ],
                rows,
            ),
            "<details><summary>All area, home and probability scores</summary>",
            table(
                ["Configuration", "Metric", *[f"+{i} min" for i in LEADS]],
                [
                    [arm_name(a), label, *[display(x) for x in e["metrics"][metric]]]
                    for a, e in p["arms"].items()
                    for metric, label in (
                        ("central", "Central CSI"),
                        ("outer", "Outer CSI"),
                        ("home", "Home CSI"),
                        ("brier", "Weighted Brier"),
                    )
                ],
            ),
            "</details>",
        ]
    o += [
        "</section><section><h2>7. Interpretation and reproducibility</h2><p>Winter radar performance can differ across seasons. Sparse-index colors encode an approximate ordering of echo intensities. The common target across all models is an echo on the displayed IMS radar image. Hourly origins sample a range of times of day, but the archive cannot verify whether rain fell at the doorstep or whether an alert arrived before a shower.</p>",
        '<p>The motion experiments draw on <a href="https://gmd.copernicus.org/articles/12/1387/2019/">Ayzel, Heistermann &amp; Winterrath (2019)</a>. The scale-filtering experiments draw on <a href="https://gmd.copernicus.org/articles/12/4185/2019/">Pulkkinen et al. (2019)</a>. The local-fraction experiments follow the intuition behind the <a href="https://pysteps.readthedocs.io/en/stable/auto_examples/probability_forecast.html">pySTEPS neighborhood probability example</a>. Source images come from the <a href="https://ims.gov.il/he/RadarSatellite">Israel Meteorological Service</a>.</p>',
        "<details><summary>Evidence fingerprints and mechanical judgement</summary>",
        table(
            ["Phase", "Code fingerprint", "Dataset fingerprint"],
            [
                [NAMES[i], p["meta"]["code_hash"], p["meta"]["fingerprint"]]
                for i, p in enumerate(phases)
            ],
        ),
        "<pre>" + escape(json.dumps(v, indent=2)) + "</pre></details>",
    ]
    if d["failed_runs"]:
        o += [
            "<details><summary>Unsuccessful executions</summary>",
            table(
                ["Phase", "Configuration", "Status", "Error"],
                [
                    [r["phase"], r["arm"], r["status"], r["error"]]
                    for r in d["failed_runs"]
                ],
            ),
            "</details>",
        ]
    return "".join([*o, "</section></main></html>"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Render the report from the existing frozen snapshot.",
    )
    args = parser.parse_args()
    snapshot = OUT / "report-data.json"
    if not args.rebuild:
        d = bank()
        snapshot.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    (OUT / "report.html").write_text(build(read(snapshot)))
    print(OUT / "report.html")


if __name__ == "__main__":
    main()
