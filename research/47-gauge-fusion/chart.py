"""Render the pooled full-input verification with standalone Plotly assets."""

import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sources import CACHE

HERE = Path(__file__).resolve().parent


def main():
    records = json.loads((HERE / "scores.json").read_text())
    names = {
        "radar": "Radar",
        "radar_local": "Radar + local gauge",
        "radar_neighbors": "Radar + neighboring gauges",
        "radar_network": "Radar + all gauges",
        "all_full": "All sources, no training masks",
        "all_masked": "All sources, training masks",
        "all_deep": "All sources, deeper trees",
    }
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.60, 0.40],
        horizontal_spacing=0.16,
        subplot_titles=["Change from radar alone", "Tel Aviv Coast and Kfar Yarok"],
    )
    for split, label, color in (
        ("test", "Nov–Dec", "#25518a"),
        ("spring", "March", "#b05b23"),
        ("city", "Municipal", "#308579"),
    ):
        a = records[split + "-10-full-0"]["arms"]
        fig.add_trace(
            go.Bar(
                name=label,
                y=list(names.values()),
                x=[a["radar"] - a[k] for k in names],
                customdata=[a[k] for k in names],
                orientation="h",
                marker_color=color,
                hovertemplate="%{y}<br>Brier gain %{x:.5f}<br>Model score %{customdata:.5f}<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=1,
        )
    pair = json.loads((HERE / "paired-gauges.json").read_text())
    for split, label, color in (
        ("test", "Nov–Dec", "#25518a"),
        ("spring", "March", "#b05b23"),
    ):
        vals = [
            pair[f"{d}-to-{s}-{split}"]
            for d, s in (("kfar", "coast"), ("coast", "kfar"))
        ]
        fig.add_trace(
            go.Scatter(
                name=label,
                showlegend=False,
                mode="markers",
                marker={"size": 11, "color": color},
                x=[v["gain"] for v in vals],
                y=["Kfar Yarok → Coast", "Coast → Kfar Yarok"],
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [v["ci"][1] - v["gain"] for v in vals],
                    "arrayminus": [v["gain"] - v["ci"][0] for v in vals],
                },
                hovertemplate="%{y}<br>Brier gain %{x:.5f}<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(
        title="Brier gain · positive favors added sources",
        zeroline=True,
        zerolinecolor="#333",
    )
    fig.update_yaxes(automargin=True)
    fig.update_layout(
        title="Gauge information across seasons and locations",
        template="plotly_white",
        barmode="group",
        height=560,
        width=1260,
        legend={"orientation": "h", "y": -0.20},
        margin={"l": 20, "r": 30, "t": 100, "b": 100},
    )
    fig.write_html(CACHE / "gauge-fusion.html", include_plotlyjs=True)


if __name__ == "__main__":
    main()
