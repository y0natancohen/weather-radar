"""Interactive percentage RPS improvements, with absolute scores on hover."""
import json
from pathlib import Path
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent


def build(destination):
    data = [json.loads((HERE/f"results-{s}.json").read_text()) for s in ("selection","confirmation")]
    kind = data[0]["kind"]
    names = {"Local gauge transitions":"1_transition","Upstream rain + surface wind":"2_wind",
             "Radar path + wind disagreement":"3_wind_path","Satellite along radar path":"4_moving",
             "Humidity + pressure":"5_surface","All sources ("+kind+")":"6_all_"+kind}
    fig = make_subplots(rows=1,cols=2,shared_yaxes=True,horizontal_spacing=.06,
                        subplot_titles=("February selection","Later confirmation"))
    for i,run in enumerate(data):
        cells = [[run["results"][key]["leads"][str(h)] for h in (15,30,60)] for key in names.values()]
        vals = [[100*(1-c["active_rps"]/c["ref_rps"]) for c in row] for row in cells]
        details = np.array([[[c["active_rps"],c["ref_rps"],c["matched"],c["active"]] for c in row] for row in cells])
        fig.add_trace(go.Heatmap(z=vals, x=["+15 min","+30 min","+60 min"], y=list(names),
                  coloraxis="coloraxis",text=[[f"{v:+.1f}%" for v in row] for row in vals],texttemplate="%{text}",
                  customdata=details,hovertemplate="%{y}, %{x}<br>RPS improvement %{text}<br>"
                  "Candidate %{customdata[0]:.6f} · finalist %{customdata[1]:.6f}<br>"
                  "Inputs available %{customdata[2]:.0f} / %{customdata[3]:.0f} active cases<extra></extra>"),1,i+1)
    fig.update_layout(title="Change in active-weather RPS relative to the frozen Coast finalist",
                      template="plotly_white",height=465,margin=dict(l=200,r=28,t=100,b=70),
                      coloraxis=dict(colorscale="RdBu",cmid=0,showscale=False))
    fig.update_yaxes(autorange="reversed")
    fig.add_annotation(text="Positive values mean lower RPS. Missing required sources use the finalist forecast.",
                       xref="paper",yref="paper",x=0,y=-.18,showarrow=False,xanchor="left")
    fig.write_html(destination,include_plotlyjs=True)


if __name__=="__main__":
    build(Path(sys.argv[1]))
