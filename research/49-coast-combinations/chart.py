"""Build an offline comparison of active Coast Brier scores."""

import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent
PERIODS = ["spring", "test", "city"]
METHODS = {
    "equal_roles": "Fixed 25% blend",
    "best_single": "Single expert",
    "convex": "Nonnegative blend",
    "convex_by_lead": "Nonnegative by lead",
    "recalibrate": "Calibration only",
    "signed_roles": "Learned eight-group correction",
}


def main():
    sel = json.loads((HERE / "selection.json").read_text())["oof"]
    scored = json.loads((HERE / "scores.json").read_text())["periods"]
    periods = [sel] + [
        {k: v["active"]["brier"] for k, v in scored[s]["scores"].items()}
        for s in PERIODS
    ]
    relative = [
        [(1 - period[k] / period["champion"]) * 100 for period in periods]
        for k in METHODS
    ]
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.60, 0.40],
        horizontal_spacing=0.12,
        subplot_titles=[
            "Against the serving champion",
            "Both donor networks on December 7–8",
        ],
    )
    fig.add_trace(
        go.Heatmap(
            x=["February<br>selection", "March", "Nov 23–<br>Dec 6", "Dec 7–8"],
            y=list(METHODS.values()),
            z=relative,
            zmin=-12,
            zmax=12,
            colorscale=[[0, "#c46451"], [0.5, "#faf6ee"], [1, "#309386"]],
            showscale=False,
            texttemplate="%{z:+.1f}%",
            customdata=[[v[k] for v in periods] for k in METHODS],
            hovertemplate="%{y}<br>%{x}<br>Brier %{customdata:.6f}<br>%{z:+.2f}% improvement<extra></extra>",
        ),
        row=1,
        col=1,
    )
    parts = ["champion", "recalibrate", "signed_roles", "equal_roles"]
    labels = ["Champion", "Calibration", "Learned", "Fixed"]
    sources = scored["city"]["source_tests"]["overlays"]
    for name, color, vals in (
        ("Base forecast", "#334963", [periods[-1][k] for k in parts]),
        (
            "With both donor networks",
            "#cc7853",
            [sources[k + "+joint_sources"]["active"]["brier"] for k in parts],
        ),
    ):
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=vals,
                mode="markers",
                name=name,
                marker={"color": color, "size": 12},
                hovertemplate="%{x}: %{y:.6f}<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=2,
        )
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(title_text="Active Brier · lower is better", row=1, col=2)
    fig.update_layout(
        title="Tel Aviv Coast · rain forecast combinations",
        height=490,
        width=1140,
        template="plotly_white",
        margin={"l": 205, "r": 35, "b": 100, "t": 110},
        legend={"orientation": "h", "x": 0.62, "y": -0.23},
        font={"family": "Arial", "size": 13},
    )
    output = HERE.parents[1] / ".radar-week/49/combinations.html"
    fig.write_html(output, include_plotlyjs=True, div_id="coast-combinations")
    print(output)


if __name__ == "__main__":
    main()
