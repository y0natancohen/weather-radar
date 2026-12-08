"""Append evidence to an experiment journal and render its two comparable score views."""

import argparse
from datetime import datetime
import fcntl
import html
import json
import math
import os
import sys
from pathlib import Path
import shutil
import subprocess
import tempfile
from zoneinfo import ZoneInfo

from plotly import graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments_log/overnight"
ZONE = ZoneInfo("Asia/Jerusalem")
SELECTION = "coast_20251222_20260118_point15_age10_ipw"
POINT = ROOT / "research/07-point"
FUSION = ROOT / "research/08-point"
TAGS = ("selection", "confirmation", "note")


def read(p):
    return json.loads(p.read_text())


def stamp(p, iso=None):
    t = (
        datetime.fromisoformat(iso)
        if iso
        else datetime.fromtimestamp(p.stat().st_mtime, ZONE)
    )
    return t.astimezone(ZONE).isoformat(timespec="seconds")


def event(
    key,
    path,
    when,
    kind,
    model,
    panel,
    hypothesis,
    finding,
    decision,
    brier=None,
    reference=None,
    ref_brier=None,
    gain_ci=None,
    n=None,
):
    return dict(
        id=key,
        time=when,
        stage=kind,
        model=model,
        panel=panel,
        hypothesis=hypothesis,
        finding=finding,
        decision=decision,
        brier=brier,
        reference=reference,
        reference_brier=ref_brier,
        gain_ci=gain_ci,
        n=n,
        source=str(path.relative_to(ROOT)),
    )


def history():
    p = POINT / "lock.json"
    a = read(p)
    base = a["scores"]["calibrated_live"]["15"]["brier"]
    for row in read(POINT / "development.json"):
        k = row["spec"]["name"]
        v = a["scores"][k]["15"]
        name = k.replace("_", " ")
        yield event(
            "07/selection/" + k,
            p,
            stamp(p, a["frozen_at"]),
            "selection",
            name,
            SELECTION,
            f"Fit {name} for a one-minute gauge outcome at the target time.",
            f"Weighted wet and dry contributions {v['wet_error']:.6f} and {v['dry_error']:.6f}.",
            "Advanced"
            if a["winner"] == k
            else "Reference"
            if k == "calibrated_live"
            else "Did not advance",
            v["brier"],
            "calibrated live radar",
            base,
            n=788,
        )
    for file in ("curves-lock.json", "mixture-lock.json"):
        p = FUSION / file
        a = read(p)
        for i, r in enumerate(a["rounds"], 1):
            curves = file.startswith("curves")
            arm = r["variant"] if curves else r["model"]["arm"]
            name = arm["name"]
            v = r["selection"]["15"]
            winner = a["model"]["strategy"]["name"] if curves else a["winner"]
            finding = (
                f"Wet- and dry-conditional Brier {v['wet_loss']:.6f} and {v['dry_loss']:.6f}."
                if curves
                else f"Wet and dry contributions {v['wet']:.6f} and {v['dry']:.6f}."
            )
            hypothesis = (
                "Recalibrate with "
                + arm["kind"]
                + " using "
                + ", ".join(arm["mix"])
                + "."
                if curves
                else (
                    "Apply a fitted blend between growth and live forecasts when the "
                    + str(arm["gate"])
                    + " gate activates."
                    if arm["mode"] == "mix" and arm["gate"]
                    else "Fit a global blend of live radar and growth."
                    if arm["mode"] == "mix"
                    else "Correct the probability using " + ", ".join(arm["cols"]) + "."
                )
            )
            yield event(
                f"08/{file}/{i}",
                p,
                stamp(p, a["utc"] if curves else None),
                "selection",
                name,
                SELECTION,
                hypothesis,
                finding,
                "Family winner" if name == winner else "Did not lead family",
                v["brier"],
                "calibrated growth",
                base_growth(),
                n=788,
            )
    p = POINT / "results.json"
    a = read(p)
    v = a["scores"]["pooled"]["10"]["15"]
    yield confirm(
        "07/registered",
        p,
        "growth",
        "Registered · coast",
        "calibrated live radar",
        v["models"]["finalist"]["brier"],
        v["models"]["reference"]["brier"],
        v["gains"]["reference"]["ci"],
        v["n"],
        a["decision"]["verdict"],
    )
    p = POINT / "calendar-audit.json"
    a = read(p)
    u = a["scores"]["pooled"]["15"]
    v = u["summary"]
    yield confirm(
        "07/hourly",
        p,
        "growth",
        "Hourly · coast",
        "calibrated live radar",
        v["models"]["finalist"]["brier"],
        v["models"]["reference"]["brier"],
        u["gains"]["reference"]["ci"],
        v["n"],
        "Inconclusive",
    )
    p = POINT / "second-station.json"
    v = read(p)["results"]["both"]["10/15"]
    yield confirm(
        "07/inland",
        p,
        "growth",
        "Transfer · inland",
        "calibrated live radar",
        v["brier_finalist"],
        v["brier_reference"],
        v["gain_interval"],
        v["n"],
        "Positive transfer",
    )
    p = POINT / "phase-model-results.json"
    v = read(p)["pooled"]
    yield confirm(
        "07/phase",
        p,
        "phase radar",
        "Minute phases · reused storms",
        "interpolated growth",
        v["overall"]["brier"],
        v["overall"]["baseline"],
        v["interval"]["ci"],
        v["overall"]["n"],
        "Secondary",
    )
    p = POINT / "phase-replication.json"
    v = read(p)["results"]["pooled"]["all"]
    yield confirm(
        "07/replication",
        p,
        "phase radar",
        "Minute phases · separate dates",
        "interpolated growth",
        v["brier"]["phase_radar"],
        v["brier"]["growth"],
        v["phase_vs"]["growth"]["ci"],
        v["rows"],
        "Inconclusive",
    )
    p = FUSION / "results.json"
    if p.exists():
        a = read(p)
        for key, leads in a["panels"].items():
            if "15" not in leads:
                continue
            v = leads["15"]
            c = v["comparisons"]["growth"]
            yield confirm(
                "08/confirm/" + key,
                p,
                "beta blend",
                key,
                "calibrated growth",
                v["models"]["finalist"]["brier"],
                v["models"]["growth"]["brier"],
                c["ci"],
                v["n"],
                a["decision"]["verdict"] + " · program decision",
            )


def base_growth():
    return read(POINT / "lock.json")["scores"]["growth"]["15"]["brier"]


def confirm(key, path, model, panel, reference, brier, ref, ci, n, verdict):
    return event(
        key,
        path,
        stamp(path),
        "confirmation",
        model,
        panel,
        f"Check transfer of {model} on {panel}.",
        f"Mean Brier {brier:.6f}; reference {ref:.6f}; {n} paired timestamp queries.",
        verdict,
        brier,
        reference,
        ref,
        ci,
        n,
    )


def validate(e):
    for k in (
        "id",
        "time",
        "stage",
        "model",
        "panel",
        "hypothesis",
        "finding",
        "decision",
        "source",
    ):
        if not isinstance(e[k], str) or not e[k].strip():
            raise ValueError(k)
    if e["stage"] not in TAGS or datetime.fromisoformat(e["time"]).tzinfo is None:
        raise ValueError(e["id"])
    if e["stage"] != "note":
        for k in ("brier", "reference_brier"):
            if (
                not isinstance(e[k], (float, int))
                or not math.isfinite(e[k])
                or not 0 <= e[k] <= 1
            ):
                raise ValueError(k)
        if e["stage"] == "confirmation" and e["reference_brier"] <= 0:
            raise ValueError("Positive reference Brier required")
        ci = e.get("gain_ci")
        if ci is not None and (
            len(ci) != 2 or not all(math.isfinite(i) for i in ci) or ci[0] > ci[1]
        ):
            raise ValueError("gain_ci")


def plot(events, verification_limit=None):
    f = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.20,
        subplot_titles=(
            "Selection · weighted Brier error on the same 788 forecasts (lower is better)",
            (f"Latest {verification_limit} verification results" if verification_limit else "Verification")
            + " · Brier error reduction versus the panel’s reference (higher is better)",
        ),
    )
    trials = sorted(
        (e for e in events if e["stage"] == "selection" and e["panel"] == SELECTION),
        key=lambda e: e["time"],
    )
    batches = {}
    for e in trials:
        batches.setdefault(e["time"], []).append(e["brier"])
    times = list(batches)
    running = []
    best = float("inf")
    for t in times:
        best = min(best, min(batches[t]))
        running.append(best)
    clock = lambda t: datetime.fromisoformat(t).astimezone(ZONE).replace(tzinfo=None)
    f.add_trace(
        go.Scatter(
            x=list(map(clock, times)),
            y=running,
            mode="lines",
            line=dict(shape="hv", width=3, color="#167260"),
            name="Best selection Brier",
        ),
        row=1,
        col=1,
    )
    for prefix, label, color in [
        ("07/", "Original point models", "#6386a3"),
        ("08/curves", "Calibration curves", "#ac651c"),
        ("08/mixture", "Forecast mixtures", "#725388"),
        ("", "Later rounds", "#246c71"),
    ]:
        group = [
            e
            for e in trials
            if (
                e["id"].startswith(prefix)
                if prefix
                else not e["id"].startswith(("07/", "08/curves", "08/mixture"))
            )
        ]
        if not group:
            continue
        f.add_trace(
            go.Scatter(
                x=[clock(e["time"]) for e in group],
                y=[e["brier"] for e in group],
                mode="markers",
                marker=dict(size=8, color=color, opacity=0.8),
                name=label,
                customdata=[
                    [html.escape(e["model"]), html.escape(e["decision"])] for e in group
                ],
                hovertemplate="%{customdata[0]} · %{customdata[1]}<br>%{x|%d %b %H:%M:%S} · Brier %{y:.6f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    seen = [e for e in events if e["stage"] == "confirmation"]
    # Keep subordinate checks in the ledger, with pooled panels and dedicated trials in the figure.
    compact = [
        e
        for e in seen
        if not e["id"].startswith("08/confirm/")
        or e["id"].endswith("/pooled")
        or "point_stratified/" in e["id"]
    ]
    if verification_limit:
        compact = compact[-verification_limit:]
    for e in compact:
        score = 100 * (1 - e["brier"] / e["reference_brier"])
        lowhigh = e.get("gain_ci")
        # Intervals for percentage skill must use resampled denominators. Show absolute intervals in hover.
        verdict = e["decision"]
        color = (
            "#237766"
            if lowhigh and lowhigh[0] > 0
            else "#ac503b"
            if lowhigh and lowhigh[1] < 0
            else "#84929b"
        )
        custom = f"{e['model']} vs {e['reference']}<br>{html.escape(verdict)}<br>n = {e['n']}; Brier {e['brier']:.6f}"
        if lowhigh:
            custom += f"<br>95% range, absolute Brier gain [{lowhigh[0]:+.6f}, {lowhigh[1]:+.6f}]"
        label = (
            e["panel"]
            .replace("point_stratified/", "New dates · ")
            .replace("calendar_combined/pooled", "Combined clock schedule")
            .replace("calendar_halfhours/pooled", "Additional half-hours")
            .replace("calendar/pooled", "Scheduled · transfer")
            .replace("enriched/pooled", "Enriched · transfer")
        )
        f.add_trace(
            go.Bar(
                x=[label],
                y=[score],
                name=e["model"],
                showlegend=False,
                marker_color=color,
                text=[f"{score:+.1f}%"],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=custom + "<br>%{y:+.2f}%<extra></extra>",
            ),
            row=2,
            col=1,
        )
    f.add_hline(y=0, line_color="#92979c", line_width=1, row=2, col=1)
    f.update_yaxes(title_text="15-minute Brier", tickformat=".4f", row=1, col=1)
    f.update_xaxes(
        title_text="Result recorded · Tel Aviv local time",
        tickformat="%d %b<br>%H:%M",
        row=1,
        col=1,
    )
    f.update_yaxes(title_text="Error reduction", ticksuffix="%", row=2, col=1)
    f.update_xaxes(tickangle=-19, automargin=True, row=2, col=1)
    winners = [e for e in seen if e["decision"] == "CONFIRMED"]
    champion = html.escape(winners[-1]["model"]) if winners else "Pending confirmation"
    recorded = max(datetime.fromisoformat(e["time"]) for e in events).astimezone(ZONE)
    f.update_layout(
        template="plotly_white",
        height=820,
        width=1200,
        margin=dict(t=105, b=115, l=90, r=45),
        title=dict(
            text="<b>Rain at a specified minute · model research history</b><br><sup>Confirmed champion: "
            + champion
            + " · Evidence through "
            + recorded.strftime("%d %b %H:%M")
            + " local · Gray bars have intervals spanning zero.</sup>"
        ),
        legend=dict(orientation="h", y=-0.17),
        font=dict(family="Arial", size=14, color="#233e4b"),
    )
    return f


def render(events):
    out = OUT / "progress.html"
    png = OUT / "progress.png"
    chrome = (
        shutil.which("chromium")
        or shutil.which("google-chrome")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        tmp = Path(folder)
        page = tmp / "chart.html"
        pic = tmp / "chart.png"
        plot(events).write_html(
            page,
            include_plotlyjs=True,
            config={"displaylogo": False, "displayModeBar": False},
        )
        preview = tmp / "preview.html"
        plot(events, verification_limit=8).write_html(
            preview, include_plotlyjs=True, config={"displayModeBar": False}
        )
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--hide-scrollbars",
                "--window-size=1216,836",
                "--virtual-time-budget=3500",
                "--user-data-dir=" + str(tmp / "profile"),
                "--screenshot=" + str(pic),
                preview.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if pic.stat().st_size < 3000:
            raise ValueError("Empty chart screenshot")
        page.replace(out)
        pic.replace(png)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--append", type=Path, help="Path to one new journal event in JSON format"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "rounds.jsonl").open("a+", encoding="utf8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        events = [json.loads(line) for line in f if line.strip()]
        by_id = {e["id"]: e for e in events}
        new = list(history())
        if args.append:
            new.append(
                json.load(sys.stdin) if str(args.append) == "-" else read(args.append)
            )
        for e in new:
            validate(e)
            if e["id"] in by_id:
                if args.append and e is new[-1] and e != by_id[e["id"]]:
                    raise ValueError("Changed content for existing event")
                continue
            f.write(json.dumps(e, allow_nan=False) + "\n")
            events.append(e)
            by_id[e["id"]] = e
        f.flush()
        os.fsync(f.fileno())
        render(events)
    print(f"{len(events)} events; {OUT / 'progress.png'}")


if __name__ == "__main__":
    main()
