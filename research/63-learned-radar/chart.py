"""Render a local, self-contained comparison from aggregate scorecards."""

import json
from pathlib import Path

import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
LEADS = ["15", "30", "60"]
X = ["+15 min", "+30 min", "+60 min"]
COLORS = ["#0c8173", "#3859b3", "#a85d16", "#72698c"]


def read(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def chart(fig, groups, n, embed):
    buttons = []
    for i, title in enumerate(groups):
        buttons.append(
            {
                "label": title,
                "method": "update",
                "args": [{"visible": [j // n == i for j in range(len(fig.data))]}],
            }
        )
    fig.update_layout(
        template="plotly_white",
        font={"family": "Arial", "size": 14, "color": "#182f43"},
        margin={"l": 60, "r": 24, "t": 76, "b": 90},
        height=425,
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.15},
        updatemenus=[
            {"x": 0, "y": 1.24, "xanchor": "left", "yanchor": "top", "buttons": buttons}
        ],
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=embed,
        config={"displayModeBar": False, "responsive": True},
    )


def radar():
    fig = go.Figure()
    groups = {
        "March replay": "confirmation",
        "December receipts": "receipts",
        "January–February selection": "selection",
    }
    for i, block in enumerate(groups.values()):
        scores = read(block)["scores"]
        for j, (name, key) in enumerate(
            [
                ("Dual network", "dual"),
                ("Rank LK", "rank"),
                ("Combined", "combined"),
                ("Persistence", "still"),
            ]
        ):
            row = scores[key]
            fig.add_bar(
                x=[*X, "Mean FSS"],
                y=[*[row["leads"][h]["fss"] for h in LEADS], row["mean_fss"]],
                name=name,
                marker_color=COLORS[j],
                visible=i == 0,
                hovertemplate="%{y:.4f}",
            )
    fig.update_yaxes(range=[0, 1], title="FSS · higher is better")
    return chart(fig, groups, 4, True)


def rain():
    fig = go.Figure()
    groups = {
        "Regional · pooled": ("regional", "pooled"),
        "Station · benchmark": ("coast", "benchmark"),
        "Regional · receipts": ("regional", "receipt"),
        "Station · receipts": ("coast", "receipt"),
    }
    summary = read("rain")
    for i, (product, panel) in enumerate(groups.values()):
        for j, key in enumerate(
            ["rank", "combined", "refit", "motion" if product == "coast" else "grid"]
        ):
            title = ["Rank LK", "Combined", "Refit alone", "Current model"][j]
            values = [
                summary[product][h][panel]["scores"][key]["winner_minus_model"]
                for h in LEADS
            ]
            fig.add_scatter(
                x=[k + 0.065 * (j - 1.5) for k in range(3)],
                y=[v[0] for v in values],
                mode="markers",
                customdata=X,
                hovertemplate="%{customdata} · %{y:+.6f}",
                name=title,
                visible=i == 0,
                marker={"size": 10, "color": COLORS[j]},
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [b - v for v, a, b in values],
                    "arrayminus": [v - a for v, a, b in values],
                },
            )
    fig.update_xaxes(tickvals=[0, 1, 2], ticktext=X, range=[-0.4, 2.4])
    fig.update_yaxes(
        zerolinecolor="#344454",
        zerolinewidth=2,
        title="Brier difference · lower is better",
    )
    return chart(fig, groups, 4, False)


def main():
    html = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Radar and rain • Phase 63</title><style>
body{max-width:900px;margin:3rem auto;padding:0 1rem;font:17px/1.5 system-ui;color:#182f43}
h1,h2{line-height:1.15}small{color:#0c8173;font-weight:bold;letter-spacing:.08em}
section{border-top:1px solid #c5d6dd;margin:2rem 0}</style>
<small>PHASE 63 &nbsp; / &nbsp; OFFLINE REPLAY</small>
<h1>Does learning improve radar tracking?</h1>
<p>Choose a time period in each chart. The network combines two motion estimates. Rank LK follows radar intensity. Combined tracks echo masks with smoothing and growth.</p>
<section><h2>1 &nbsp; Where did echoes appear?</h2>
<p>January and February selected the network. March has only two fully supported storms. December uses scans that arrived by the issue time. None of these periods qualifies for promotion.</p>"""
    html += (
        radar()
        + """</section><section><h2>2 &nbsp; Did rain probabilities improve?</h2>
<p>Each point shows the dual network’s Brier score minus the named comparison. Below zero favors the network. Bars show paired 95% intervals. Both products use the same gauge for verification.</p>"""
    )
    html += (
        rain()
        + """<p>The refit comparison isolates the addition of projected features. Rank LK and Combined use the same fitting budget. The station model gives the radar refit a 25% weight.</p></section></html>"""
    )
    (HERE.parents[1] / ".radar-week/63/comparison.html").write_text(html)


if __name__ == "__main__":
    main()
