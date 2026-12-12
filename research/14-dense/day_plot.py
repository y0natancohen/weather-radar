"""Plot each exact target minute on the diagnostic day and expose the original sample."""
import json
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent


def main():
    rows = json.loads((HERE/"dense.json").read_text())["rows"]
    times = [datetime.fromisoformat(r["target"]).replace(tzinfo=None) for r in rows]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.72,.28],
                        vertical_spacing=.10,
                        subplot_titles=["Forecast for the specified gauge minute", "Gauge reading at target time"])
    for key, label, color in [("p_growth","Calibrated growth","#355d80"),
                              ("p_challenger","Trend + delayed gauge","#ac6035")]:
        fig.add_trace(go.Scatter(x=times,y=[r[key] for r in rows],name=label,mode="lines",
                                 line=dict(color=color),hovertemplate="%{y:.1%}<extra></extra>"),row=1,col=1)
    sampled = [(t,r) for t,r in zip(times,rows) if r["original_weight"] is not None and r["supported"] and r["y"]==0]
    fig.add_trace(go.Scatter(x=[t for t,r in sampled],y=[r["p_challenger"] for t,r in sampled],
                             customdata=[r["original_weight"] for t,r in sampled],name="Dry minutes in original sample",
                             mode="markers",marker=dict(symbol="circle-open",size=10,color="#763b55"),
                             hovertemplate="%{x|%H:%M} · weight %{customdata}<extra></extra>"),row=1,col=1)
    fig.add_trace(go.Scatter(x=times,y=[r["y"] for r in rows],mode="markers",marker=dict(size=5,color="#16675f"),
                             name="Gauge minute",showlegend=False),row=2,col=1)
    fig.update_yaxes(tickformat=".0%",rangemode="tozero",row=1,col=1)
    fig.update_yaxes(tickvals=[0,1],ticktext=["Dry","Wet"],range=[-.3,1.3],row=2,col=1)
    fig.update_xaxes(tickformat="%H:%M",title_text="12 February 2025 · Tel Aviv local time",row=2,col=1)
    fig.update_layout(template="plotly_white",title="Five-minute forecast replay · Tel Aviv Coast",height=590,
                      hovermode="x unified",legend=dict(orientation="h",y=-.17))
    fig.write_html(HERE/"february-12.html",include_plotlyjs=True,config={"displaylogo":False})


if __name__ == "__main__":
    main()
