"""Compare immutable prospective forecasts at a common target against received station minutes."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import math
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE=Path(__file__).resolve().parent
FIELD=HERE.parent/"16-forward"
LOCAL=ZoneInfo("Asia/Jerusalem")


def read():
    forecasts=defaultdict(list)
    truth={}
    trace={}
    issues=0
    for path in sorted((FIELD/"shadow").glob("*.json")):
        r=json.loads(path.read_text())
        issues+=1
        if r["status"]!="recorded before issue":
            continue
        issue=datetime.fromisoformat(r["issue"])
        if datetime.fromisoformat(r["recorded_at"])>=issue:
            raise ValueError(f"Late issue {path}")
        raw=FIELD/"cache/shadow"/path.stem/"gauge.json"
        gauge=r["receipts"].get("gauge")
        if gauge and gauge["ok"] and raw.is_file():
            body=raw.read_bytes()
            if sha256(body).hexdigest()!=gauge["sha256"]:
                raise ValueError(f"Gauge trace receipt mismatch {path}")
            for row in json.loads(body)["data"]["records"]:
                if row["sid"]!="299":
                    raise ValueError(f"Wrong station in {raw}")
                t=datetime.fromisoformat(row["orig_winter_date"]).replace(tzinfo=timezone(timedelta(hours=2))).astimezone(LOCAL)
                mm=row["Rain_1_min"]
                if mm is None:
                    continue
                if not isinstance(mm,(int,float)) or not math.isfinite(mm) or mm<0 or t in trace and trace[t]!=mm:
                    raise ValueError(f"Invalid or conflicting gauge trace at {t}")
                trace[t]=mm
        verification=FIELD/"shadow-verification"/path.name
        verified=json.loads(verification.read_text())["labels"] if verification.exists() else {}
        for h,p in r["predictions"].items():
            t=datetime.fromisoformat(p["target"])
            if (t-issue).total_seconds()!=60*int(h):
                raise ValueError(f"Forecast horizon mismatch {path} {h}")
            measured=h in verified
            forecasts[issue].append(dict(target=t,h=int(h),p=p["growth"],verified=measured))
            if measured:
                label=verified[h]
                if label["target"]!=p["target"] or t in truth and truth[t]!=label["mm"]:
                    raise ValueError(f"Target observation mismatch {path} {h}")
                truth[t]=label["mm"]
    if any(t in trace and trace[t]!=mm for t,mm in truth.items()):
        raise ValueError("Verification and gauge trace differ")
    return issues,forecasts,truth,trace


def build(output_dir=HERE):
    issues,forecasts,truth,trace=read()
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.12,row_heights=[.72,.28],
                      subplot_titles=("Issued growth probabilities","Verified coastal station readings"))
    repeated=defaultdict(list)
    n=paired=0
    for issue,items in forecasts.items():
        items.sort(key=lambda r:r["h"])
        n+=len(items)
        paired+=sum(r["verified"] for r in items)
        for r in items:
            repeated[r["target"]].append(dict(issue=issue.isoformat(),h=r["h"],p=r["p"]))
        fig.add_trace(go.Scatter(x=[r["target"].isoformat()[:16] for r in items],y=[r["p"] for r in items],mode="lines+markers",
                    name=f"Issue {issue:%H:%M}",customdata=[r["h"] for r in items],
                    hovertemplate="Target %{x}<br>+%{customdata} min · %{y:.1%}<extra>%{fullData.name}</extra>"),row=1,col=1)
    first=min(r["target"] for items in forecasts.values() for r in items)
    station_times=sorted(t for t in trace if t>=first)
    fig.add_trace(go.Bar(x=[t.isoformat()[:16] for t in station_times],y=[trace[t] for t in station_times],
                  marker_color="#4982a5",name="Observed minute",hovertemplate="%{x}<br>%{y:.1f} mm<extra></extra>"),row=2,col=1)
    dates=sorted(truth)
    fig.add_trace(go.Scatter(x=[t.isoformat()[:16] for t in dates],y=[truth[t] for t in dates],mode="markers",
                  marker=dict(size=8,color="#202020",symbol="diamond"),name="Verified forecast target",
                  hovertemplate="Target %{x}<br>%{y:.1f} mm<extra></extra>"),row=2,col=1)
    fig.update_yaxes(tickformat=".0%",range=[-.02,1],row=1,col=1)
    fig.update_yaxes(title_text="mm in one minute",rangemode="tozero",row=2,col=1)
    fig.update_xaxes(type="date",tickformat="%H:%M",title_text="Target time in Jerusalem",row=2,col=1)
    fig.update_layout(template="plotly_white",height=560,title="Tel Aviv Coast · prospective forecasts",
                      legend=dict(orientation="h",y=-.2),margin=dict(b=95))
    fig.write_html(output_dir/"field.html",include_plotlyjs=True)
    summary=dict(trace_latest=max(trace).isoformat() if trace else None,as_of=datetime.now(LOCAL).isoformat(),attempted_issues=issues,issued=len(forecasts),forecasts=n,
                 verified_forecasts=paired,distinct_verified_targets=len(dates),distinct_wet_targets=sum(truth[t]>0 for t in dates),
                 repeats=[dict(target=t.isoformat(),versions=versions,mm=truth.get(t)) for t,versions in sorted(repeated.items()) if len(versions)>1])
    (output_dir/"field.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(summary)

if __name__=="__main__":
    build()
