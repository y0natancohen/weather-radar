"""Show how the estimated five-minute Brier gain compares with the supported census each week."""
import csv
from datetime import date, datetime, timedelta
import gzip
import json
from pathlib import Path

import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
START = date(2025,1,5)


def main():
    with gzip.open(HERE/"predictions.csv.gz","rt") as stream:
        rows = [r for r in csv.DictReader(stream) if r["supported"]=="1" and r["y"]!=""]
    weekly = []
    for week in range(8):
        left = START + timedelta(weeks=week)
        right = left + timedelta(weeks=1)
        block = [r for r in rows if left <= datetime.fromisoformat(r["target"]).date() < right]
        item = dict(start=left.isoformat(), end=(right-timedelta(days=1)).isoformat())
        for name in ["census","sample"]:
            sample = block if name == "census" else [r for r in block if r["weighted"]=="1"]
            weights = [1 if name=="census" else float(r["weight"]) for r in sample]
            loss = {k:sum(w*(float(r[k])-int(r["y"]))**2 for r,w in zip(sample,weights)) for k in ("p_growth","p_challenger")}
            item[name] = dict(n=len(sample), wet=sum(int(r["y"]) for r in sample),
                              gain=(loss["p_growth"]-loss["p_challenger"])/sum(weights),
                              skill=1-loss["p_challenger"]/loss["p_growth"])
        weekly.append(item)
    fig = go.Figure()
    for key,label,color in [("census","All supported targets","#197365"),("sample","Original weighted sample","#a46d3a")]:
        fig.add_bar(x=[w["start"] for w in weekly], y=[w[key]["gain"] for w in weekly],
                    name=label,marker_color=color,customdata=[[w[key]["n"],w[key]["wet"],w[key]["skill"]] for w in weekly],
                    hovertemplate="Week starting %{x}<br>Mean Brier gain %{y:.6f}<br>%{customdata[0]} targets, %{customdata[1]} wet<br>%{customdata[2]:.1%} skill<extra></extra>")
    fig.add_hline(y=0,line_color="#65717b",line_width=1)
    fig.update_layout(template="plotly_white",title="Five-minute forecasts · sample and census by winter week",
                      barmode="group",xaxis_title="Week starting · Tel Aviv local time",
                      yaxis_title="Brier gain over growth (positive favors challenger)",
                      legend=dict(orientation="h",y=-.22))
    fig.write_html(HERE/"winter-weeks.html",include_plotlyjs=True,config={"displaylogo":False})
    (HERE/"weeks.json").write_text(json.dumps(weekly,indent=2)+"\n")


if __name__ == "__main__":
    main()
