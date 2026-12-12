"""Interactive experiment history and independent point-time skill by lead."""

import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent


def main():
    rounds = json.loads((HERE / "development.json").read_text())
    lock = json.loads((HERE / "lock.json").read_text())
    scores = json.loads((HERE / "results.json").read_text())["scores"]
    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.18,
        subplot_titles=(
            "Development and selection · 15 minutes after checking",
            "Independent tests · finalist versus calibrated radar",
        ),
    )
    names = [r["spec"]["name"] for r in rounds]
    for label, score, color in (
        ("Development", [r["development"]["15"]["brier"] for r in rounds], "#27796a"),
        ("Selection", [lock["scores"][k]["15"]["brier"] for k in names], "#476797"),
    ):
        points = [100 * (1 - s / score[0]) for s in score]
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(rounds) + 1)),
                y=points,
                name=label,
                mode="lines+markers",
                line=dict(color=color),
                text=[k.replace("_", " ") for k in names],
                hovertemplate="Round %{x} · %{text}<br>%{y:.2f}% Brier error reduction<extra></extra>",
            ),
            row=1,
            col=1,
        )
    leads = [5, 10, 15, 30, 60]
    for panel, label, color in (
        ("february", "February", "#7f56a5"),
        ("november", "Nov–Dec", "#c27836"),
        ("pooled", "Both periods", "#23747e"),
    ):
        rows = [scores[panel]["10"][str(h)]["gains"]["reference"] for h in leads]
        y = [100 * r["brier_skill"] for r in rows]
        fig.add_trace(
            go.Scatter(
                x=leads,
                y=y,
                name=label,
                mode="markers+lines",
                line=dict(color=color),
                customdata=[
                    [100 * r["skill_ci"][0], 100 * r["skill_ci"][1]] for r in rows
                ],
                hovertemplate="+%{x} min · %{y:.2f}%<br>95% interval %{customdata[0]:.1f}% to %{customdata[1]:.1f}%<extra></extra>",
            ),
            row=2,
            col=1,
        )
    hourly = json.loads((HERE / "calendar-audit.json").read_text())["scores"]["pooled"]
    rows = [hourly[str(h)]["gains"]["reference"] for h in leads]
    fig.add_trace(
        go.Scatter(
            x=leads,
            y=[100 * r["brier_skill"] for r in rows],
            name="Hourly schedule · both periods",
            mode="lines+markers",
            line=dict(color="#5c5a61", dash="dot"),
            customdata=[[100 * r["skill_ci"][0], 100 * r["skill_ci"][1]] for r in rows],
            hovertemplate="+%{x} min · %{y:.2f}%<br>95% interval %{customdata[0]:.1f}% to %{customdata[1]:.1f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line_color="#89949e", line_dash="dot", row="all", col=1)
    fig.update_xaxes(title="Development round", dtick=1, row=1, col=1)
    fig.update_xaxes(title="Minutes from forecast issue", tickvals=leads, row=2, col=1)
    fig.update_yaxes(title="Brier error reduction", ticksuffix="%")
    fig.update_layout(
        template="plotly_white",
        height=780,
        title="Rain at the requested minute · Tel Aviv Coast",
        legend=dict(orientation="h", y=-0.12),
        margin=dict(t=100, b=100),
    )
    fig.write_html(
        HERE / "rounds.html", include_plotlyjs=True, config={"displaylogo": False}
    )


if __name__ == "__main__":
    main()
