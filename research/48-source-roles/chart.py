"""Plot matched Brier differences; positive values favor the named change."""

import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent


def main():
    families = json.loads((HERE / "source-families.json").read_text())
    masks = json.loads((HERE / "e06.json").read_text())["evaluations"]
    labels = json.loads((HERE / "station-labels.json").read_text())
    names = {
        "radar": "Radar",
        "surface_weather": "Surface weather",
        "local_gauge": "Local rain history",
        "neighbor_gauges": "Neighbor rain history",
        "airport": "Airport reports",
        "infrared": "Satellite IR",
        "upper_air": "Upper air",
        "day_ahead_forecast": "Day-ahead GFS",
    }
    settings = {
        "all_available": "All feeds",
        "temporarily_hidden": "Temporary station outage",
        "permanently_held_out": "Unseen station",
    }
    fig = make_subplots(
        rows=1,
        cols=3,
        column_widths=[0.39, 0.32, 0.29],
        horizontal_spacing=0.12,
        subplot_titles=[
            "Include source at fit and inference",
            "Train with random station masks",
            "Include target station’s past labels",
        ],
    )
    for pop in ("active", "all"):
        for panel, label, color in (
            ("test", "Nov–Dec", "#2c5a86"),
            ("spring", "March", "#d17a28"),
        ):

            def score(v, pop=pop):
                return v[pop]["brier"]

            d = families[panel]

            def bars(col, names, values, label=label, color=color, pop=pop):
                fig.add_trace(
                    go.Bar(
                        name=label,
                        legendgroup=label,
                        showlegend=col == 1,
                        visible=pop == "active",
                        orientation="h",
                        marker_color=color,
                        x=values,
                        y=names,
                        hovertemplate="%{y}<br>Brier gain %{x:.5f}<extra>%{fullData.name}</extra>",
                    ),
                    row=1,
                    col=col,
                )

            bars(
                1,
                list(names.values()),
                [
                    score(d[k]["withheld_at_fit_and_inference"])
                    - score(d["all_sources"])
                    for k in names
                ],
            )
            bars(
                2,
                list(settings.values()),
                [
                    score(masks[panel][k]["unmasked"])
                    - score(masks[panel][k]["random_station_masks"])
                    for k in settings
                ],
            )
            modes = ["full", "hidden"]
            paired = [labels[panel + "/" + m]["aggregate"] for m in modes]
            bars(
                3,
                ["Local feed present", "Local feed hidden"],
                [
                    score(v["target_labels_removed"]) - score(v["all_training_labels"])
                    for v in paired
                ],
            )
    fig.update_yaxes(automargin=True, autorange="reversed")
    fig.update_xaxes(zeroline=True, zerolinecolor="#222", title="Brier gain")
    fig.update_layout(
        title="Which inputs improve local rain forecasts?",
        template="plotly_white",
        height=560,
        width=1380,
        barmode="group",
        margin={"l": 30, "r": 25, "b": 80, "t": 135},
        legend={"orientation": "h", "y": -0.2},
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "x": 0.02,
                "y": 1.22,
                "buttons": [
                    {
                        "label": name,
                        "method": "update",
                        "args": [{"visible": [(i // 6) == j for i in range(12)]}],
                    }
                    for j, name in enumerate(("Active weather", "All verified issues"))
                ],
            }
        ],
    )
    out = HERE.parents[1] / ".radar-week/48/source-roles.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out, include_plotlyjs=True)


if __name__ == "__main__":
    main()
