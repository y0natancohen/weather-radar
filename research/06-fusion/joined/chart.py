import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

BASE = Path(__file__).resolve().parent
PANELS = {"fresh": "Autumn 2025 + spring 2026", "second_core": "Autumn 2026"}
COLORS = ["#526c80", "#d17713", "#008369"]
METHODS = {"live": "Live model", "previous": "Radar only", "candidate": "Fusion"}


def read(file):
    return json.loads((BASE / file).read_text())


def interval(values, digits=3):
    return " to ".join(f"{value:+.{digits}f}" for value in values)


def chart(fig, axis):
    fig.update_layout(template="plotly_white", height=285, margin=dict(l=64, r=18, t=13, b=24),
                      font=dict(family="Arial, sans-serif", color="#203741"),
                      hovermode="closest", legend=dict(orientation="h", y=-.18, x=0),
                      yaxis_title=axis, bargap=.22)
    fig.update_yaxes(gridcolor="#e0e9e9", rangemode="tozero")
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"responsive": True, "displayModeBar": False})


def card(title, description, plot, foot):
    return f"<article><h2>{title}</h2><p>{description}</p>{plot}<footer>{foot}</footer></article>"


def radar_cards():
    assessment = read("final-assessment.json")
    output = []
    for panel, title in PANELS.items():
        data = read(f"{panel}-eval.json")
        stats = assessment[panel]
        indices = [data["minutes"].index(h) for h in [15, 30, 60]]
        fig = go.Figure()
        foot = []
        for method, color in zip(METHODS, COLORS):
            scores = [data["scores"][method]["weighted"][i] for i in indices]
            fig.add_scatter(name=METHODS[method], x=[15, 30, 60], y=scores,
                            mode="lines+markers", line=dict(color=color, width=3),
                            marker=dict(size=9), hovertemplate="%{x} min · %{y:.4f} CSI<extra>%{fullData.name}</extra>")
            if method != "candidate":
                paired = stats["comparisons"][method]
                bounds = [f"{data['minutes'][i]}m {interval(paired['interval'][i])}" for i in indices]
                foot.append(f"<b>Fusion gain vs {METHODS[method].lower()}</b> · " + " / ".join(bounds))
        fig.update_xaxes(tickvals=[15, 30, 60], ticksuffix=" min", range=[11, 64])
        fig.update_yaxes(range=[0, .85])
        output.append(card(title, f"{stats['case_count']} of {stats['scheduled']} scheduled radar starts had matched scans.",
                           chart(fig, "Weighted CSI ↑"), "<br>".join(foot)))
    return output


def windows():
    result = read("../onset/results.json")
    fig = go.Figure()
    for i, (name, color) in enumerate(zip(["15-minute endpoint", "Any alert in window", "Peak probability"], COLORS)):
        fig.add_bar(name=name, marker_color=color, x=list(PANELS.values()),
                    y=[result[p]["weighted"][i] for p in PANELS],
                    hovertemplate="%{y:.4f} CSI<extra>%{fullData.name}</extra>")
    fig.update_yaxes(range=[0, .85])
    foot = "<br>".join(f"<b>{title}</b> · {interval(result[p]['interval'])}" for p, title in PANELS.items())
    return card("Radar echo within 15 minutes", "For pixels dry at issue time, did an echo appear at +5, +10 or +15 minutes?",
                chart(fig, "Weighted CSI ↑"), "Paired 95% interval for peak probability gain over any alert<br>" + foot)


def gauge():
    first = read("../surface/enriched-results.json")["arms"]
    second = read("../surface/onset/calibration-confirmation.json")
    fig = go.Figure()
    for name, color, old, new in zip(["Point", "Pooled", "Recalibrated pool"], COLORS,
                                      ["fixed_point_035", "log_spacetime", None], ["raw", "pooled", "recalibrated"]):
        fig.add_bar(name=name, marker_color=color, x=list(PANELS.values()),
                    y=[first[old]["weighted"]["brier"] if old else None, second[new]["brier"]],
                    hovertemplate="%{y:.5f} Brier<extra>%{fullData.name}</extra>")
    gain = second["recalibrated"]["paired_gains_vs_pooled"]["brier_ci"]
    foot = (f"<b>First panel</b> · pooled improvement over point {interval(first['log_spacetime']['paired_brier_gain'], 5)}."
            f"<br><b>Autumn 2026</b> · recalibration improvement over pooled {interval(gain, 5)}."
            "<br>Intervals measure reductions in Brier. Recalibration was fitted on the first panel.")
    return card("Measured rain at Tel Aviv Coast", "Rain in the five minutes ending at +15. Dry bins carry inverse sampling weights. Matched wet/dry counts were 279/398 and 73/327.",
                chart(fig, "Brier score ↓"), foot)


def main():
    cards = "".join([*radar_cards(), windows(), gauge()])
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tel Aviv rain forecast evaluation</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#eff4f3;color:#1e363a;font:15px/1.5 Arial,sans-serif}}main{{max-width:1280px;margin:auto;padding:32px}}h1{{font-size:clamp(26px,4vw,42px);margin:0}}h2{{font-size:22px;margin:0}}p{{margin:5px 0 12px}}header p{{max-width:100ch}}section{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:20px 0}}article{{background:white;border:1px solid #d1dedd;border-radius:12px;padding:18px;min-width:0}}article p{{min-height:45px;color:#476263}}footer{{border-top:1px solid #e0e9e9;padding-top:8px;font-size:13px}}a{{color:#006654}}@media(max-width:760px){{main{{padding:14px}}section{{grid-template-columns:minmax(0,1fr)}}article{{padding:12px}}}}
</style><script>{get_plotlyjs()}</script><main><header><h1>Tel Aviv rain forecast evaluation</h1>
<p>The top charts score radar echoes at each forecast time. CSI is the fraction of all observed or predicted wet pixels correctly predicted wet. Central Tel Aviv receives 60% of the score. Higher CSI and lower Brier scores are better.</p>
<p>The first panel combines 27 Oct–23 Nov 2025 and 16 Mar–12 Apr 2026. The second covers 12 Oct–22 Nov 2026. Both fell below the 80% radar coverage threshold. Intervals show paired 95% uncertainty in score differences.</p></header><section>{cards}</section>
<footer>Source results · <a href="final-assessment.json">Radar comparisons</a> · <a href="../onset/results.json">Dry-pixel window</a> · <a href="../surface/enriched-results.json">First gauge panel</a> · <a href="../surface/onset/calibration-confirmation.json">Autumn gauge panel</a></footer></main></html>'''
    (BASE / "comparison.html").write_text(html)


if __name__ == "__main__":
    main()
