"""Build a self-contained interactive view from the aggregate research results."""

import argparse
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

HERE = Path(__file__).resolve().parent
LEADS = ["15", "30", "60"]
NAMES = {
    "mixture": "Selected forecast",
    "nn_dual": "Dual-flow neural",
    "conditional": "Start / continue",
    "joint": "Joint transitions",
    "binary": "Direct logistic",
    "boost": "Boosted trees",
    "nn_binary": "Neural binary",
    "nn_joint": "Neural joint",
    "nn_context": "Neural context",
    "context_binary": "Context binary",
    "context_conditional": "Context conditional",
    "context_joint": "Context joint",
    "evolution": "Selected tracker",
    "area": "Area only",
    "rank_detail": "Area + rank detail",
}


def chart(rows, names):
    plots = []
    for key, sign in (("brier", -1), ("f1", 1), ("precision", 1), ("recall", 1)):
        custom = []
        delta = []
        for name in names:
            pairs = [
                [rows[h]["scores"][m][key] for m in ("current", name)] for h in LEADS
            ]
            custom.append(
                [pair + [rows[h]["n"]] for h, pair in zip(LEADS, pairs, strict=True)]
            )
            delta.append([sign * (b - a) for a, b in pairs])
        plots.append(
            go.Heatmap(
                x=["+15 min", "+30 min", "+60 min"],
                y=list(names.values()),
                z=delta,
                customdata=custom,
                text=[[f"{v:+.5f}" for v in row] for row in delta],
                texttemplate="%{text}",
                hovertemplate="%{y} · %{x}<br>Current %{customdata[0]:.5f}<br>Candidate %{customdata[1]:.5f}<br>%{customdata[2]} issues<extra></extra>",
                zmid=0,
                colorscale=[[0, "#efa083"], [0.5, "#f4f6f8"], [1, "#62c7ad"]],
                xgap=3,
                ygap=3,
                showscale=False,
                visible=key == "brier",
            )
        )
    fig = go.Figure(plots)
    fig.update_layout(
        height=115 + 35 * len(names),
        margin={"l": 10, "r": 10, "t": 70, "b": 10},
        font={"family": "Arial", "color": "#173242"},
        xaxis={"side": "top", "fixedrange": True},
        yaxis={"autorange": "reversed", "fixedrange": True, "automargin": True},
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "x": 0,
                "xanchor": "left",
                "y": 1,
                "yanchor": "bottom",
                "pad": {"b": 26},
                "buttons": [
                    {
                        "label": k,
                        "method": "update",
                        "args": [{"visible": [i == j for j in range(4)]}],
                    }
                    for i, k in enumerate(("Brier", "F1", "Precision", "Recall"))
                ],
            }
        ],
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"displayModeBar": False, "responsive": True},
    )


def build(path):
    results = json.loads((HERE / "results.json").read_bytes())
    delay = json.loads((HERE / "delayed.json").read_bytes())
    radar = json.loads((HERE.parent / "66-evolution/results.json").read_bytes())
    headers = [
        (
            "Pooled regional",
            "pooled",
            "Weighted replay of 3,465 issues per lead at the Coast gauge. The first row was fixed on validation. Other rows are diagnostics.",
        ),
        (
            "Actual radar receipts",
            "receipt",
            "Subset of the pooled issues with confirmed receipt by forecast time. Only two or three wet storms per lead.",
        ),
        (
            "Regional fallback at Coast",
            "fallback",
            "561 benchmark issues per lead, including 244 shared with the pooled replay. Matched Coast predictions remain unchanged.",
        ),
    ]
    sections = []
    for title, key, note in headers:
        html = chart({h: results["leads"][h][key] for h in LEADS}, NAMES)
        sections.append(f"<section><h2>{title}</h2><p>{note}</p>{html}</section>")
    for key, title in [("strict", "On-time scans"), ("delayed", "Late scans")]:
        html = chart(
            delay["cohorts"][key],
            {k: NAMES[k] for k in ("mixture", "nn_dual", "conditional", "evolution")},
        )
        sections.append(
            f"<section><h2>{title} · December 15–17</h2><p>Exploratory comparison at equal scan age. Both forecasts project through the full delay. These dates overlap the receipt replay.</p>{html}</section>"
        )
    rows = []
    for key, name in (
        ("combined", "Combined reference"),
        ("rank", "Rank LK"),
        ("dual", "Dual-flow neural"),
        ("rank_detail", "Area + rank detail"),
        ("selected", "Selected by lead"),
    ):
        cells = "".join(
            f"<td>{radar[split]['scores'][key]['mean_fss']:.5f}</td>"
            for split in ("selection", "confirmation", "receipts")
        )
        rows.append(f"<tr><th>{name}</th>{cells}</tr>")
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Regional rain experiments</title><style>
body{{background:#edf2f4;color:#173242;font:16px/1.45 system-ui;margin:2rem auto;max-width:850px;padding:0 10px}}
h1,h2{{line-height:1.15;margin:.4em 0}}p{{margin:.6em 0}}section{{padding:18px;background:white;border-radius:14px;margin:19px 0;overflow:auto}}
small{{text-transform:uppercase;letter-spacing:1.2px;color:#346459}}td,th{{padding:8px;border-bottom:1px solid #dde5e8;text-align:right}}
th:first-child{{text-align:left}}table{{width:100%;border-collapse:collapse}}.plotly-graph-div{{min-width:480px}}
</style><script>{get_plotlyjs()}</script>
<small>Tel Aviv · Research 65–68 · 17 December 2026</small>
<h1>Where did the rain forecast improve?</h1>
<p>The selected model improved pooled Brier at 15 and 30 minutes. On confirmed radar receipts, it improved only at 60 minutes.</p>
<p><b style="color:#00634d">Green and positive means better.</b> Brier shows current minus candidate. All alert metrics show candidate minus current at thresholds fitted on January–June. Hover over a cell for the two scores and sample size.</p>
{"".join(sections)}
<section><h2>Standalone radar tracking</h2><p>Mean fractions skill score measures spatial overlap. Higher is better. March had only two fully supported storms.</p>
<table><tr><th>Projection</th><th>Jan–Feb selection</th><th>March</th><th>December</th></tr>{"".join(rows)}</table></section></html>""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
