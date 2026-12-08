"""Describe the frozen models' largest changes at the exact target minute."""
import csv
import gzip
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image

from observations import load_minutes
from predictors import PX, PY

HERE = Path(__file__).resolve().parent
ZONE = ZoneInfo("Asia/Jerusalem")
MIN = timedelta(minutes=1)


def history(observations, when, offsets):
    return "".join("?" if when+i*MIN not in observations else
                   str(int(observations[when+i*MIN]>0)) for i in offsets)


@lru_cache(maxsize=128)
def echo(stamp):
    path = HERE / "cache/radar" / (stamp+".png")
    if not path.is_file():
        return "?"
    with Image.open(path) as im:
        if im.size != (940,940) or im.mode != "P" or im.info.get("transparency") != 0:
            return "?"
        return str(int(im.getpixel((PX,PY)) != 0))


def load_rows(split, readings, pairs):
    with gzip.open(HERE/(split+"-features.csv.gz"),"rt") as f:
        features = {r["scan"]:r for r in csv.DictReader(f) if r["scan_lead"]=="25"}
    result = []
    panel = pairs[split]
    if set(panel) != set(features):
        raise ValueError(f"Expected complete paired radar and probability features for {split}")
    for scan in sorted(panel):
        probs = panel[scan]
        if set(probs) != {"finalist","reference"}:
            raise ValueError((scan,probs))
        t = datetime.strptime(scan,"%Y%m%d%H%M").replace(tzinfo=ZONE).astimezone(timezone.utc)
        target = t + 25*MIN
        y = int(readings[target]>0)
        p, w, actual = probs["finalist"]
        q, rw, ra = probs["reference"]
        if y != ra or y != actual or rw != w:
            raise ValueError(f"Truth or weight mismatch for {scan}")
        radar = "".join(echo((t+i*MIN).astimezone(ZONE).strftime("%Y%m%d%H%M")) for i in (-15,-10,-5,0))
        adj = history(readings,target,range(-2,3))
        previous = history(readings,t,range(-59,-29))
        result.append(dict(y=y, w=w, p=p, q=q, gain=(q-y)**2-(p-y)**2, target=target.astimezone(ZONE),
                           scan=scan, radar=radar, adj=adj, past=previous, growth=float(features[scan]["growth"])))
    return result


def unique_days(rows):
    return len({r["target"].date() for r in rows})


def pct(value):
    return f"{value*100:.1f}%"


def generate():
    pairs=defaultdict(lambda:defaultdict(dict))
    with gzip.open(HERE/"predictions.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            if r["split"] in ("february","november") and (r["horizon"],r["age"]) == ("15","10") and r["model"] in ("reference","finalist"):
                models=pairs[r["split"]][r["scan"]]
                if r["model"] in models: raise ValueError(f"Duplicate prediction {r}")
                models[r["model"]] = float(r["p"]),float(r["w"]),int(r["y"])
    obs=load_minutes(HERE/"cache/gauge")
    out=["# Where exact-minute probabilities changed",
         "",
         "This audit compares the frozen finalist and calibrated radar reference on matched +15-minute forecasts from a simulated request 10 minutes after the latest scan. The target is the one-minute gauge increment ending at the printed time. Neighboring minutes supply context only. Comparisons use unrounded probabilities. Counts below refer to actual sampled records. Means and Brier changes restore inverse-sampling weights.",
         ""]
    for split,label in (("february","February 2026"),("november","23 November–6 December 2026")):
        rows=load_rows(split,obs,pairs)
        denom=sum(r["w"] for r in rows)
        out += [f"## {label}","",
                "| Gauge outcome | Sampled minutes | Dates | Better / worse / tied | Mean reference / finalist probability | Contribution to Brier gain |",
                "|---|---:|---:|---:|---:|---:|"]
        for y in (0,1):
            rs=[r for r in rows if r["y"]==y]
            if not rs:continue
            w=sum(r["w"] for r in rs)
            avg=lambda k:sum(r[k]*r["w"] for r in rs)/w
            better=sum(r["gain"]>1e-12 for r in rs);worse=sum(r["gain"]< -1e-12 for r in rs)
            out.append(f"| {('Dry','Wet')[y]} | {len(rs)} | {unique_days(rs)} | {better} / {worse} / {len(rs)-better-worse} | {pct(avg('q'))} / {pct(avg('p'))} | {avg('gain')*w/denom:+.6f} |")
        out += ["","A positive contribution means lower Brier error for the finalist. The two contributions sum to the panel's overall improvement.",""]
        for y,desc in ((1,"Wet minutes assigned a lower probability"),(0,"Dry minutes assigned a higher probability")):
            rs=[r for r in rows if r["y"]==y and r["gain"]< -1e-12]
            if not rs:out.append(f"- {desc}: none.");continue
            near=sum("1" in r["adj"][:2]+r["adj"][3:] for r in rs)
            local=sum(r["radar"][-1]=="1" for r in rs)
            weak=sum(r["growth"]<.1 for r in rs)
            recent=sum("1" in r["past"] for r in rs)
            out.append(f"- {desc}: {len(rs)} on {unique_days(rs)} dates. {near} had a wet gauge minute within two minutes either side, {local} had a radar echo at the gauge in the last input, and {weak} had a raw growth-model score below 0.10. {recent} had at least one wet gauge reading in the 30-minute history ending 30 minutes before the scan.")
        out += ["","| Finalist risk band | Sampled minutes | Wet minutes | Distinct dates / rainy dates |",
                "|---|---:|---:|---:|"]
        for lo,hi,title in ((0,.05,"<5%"),(.05,.2,"5–20%"),(.2,.5,"20–50%"),(.5,1.00001,"≥50%")):
            rs=[r for r in rows if lo<=r["p"]<hi]; wet=[r for r in rs if r["y"]]
            out.append(f"| {title} | {len(rs)} | {len(wet)} | {unique_days(rs)} / {unique_days(wet)} |")
        out += ["","Largest weighted changes within each observed outcome and direction. Dates and times are local. Gauge sequences run from target−2 through target+2 minutes, with the target in the middle. Radar sequences cover the four input times (scan−15, −10, −5, scan) at the gauge pixel. A 1 indicates rain or an echo, a 0 indicates dry, and ? indicates missing. The raw growth score is an uncalibrated radar value.","",
                "| Outcome and change | Target | Reference → finalist | Gauge sequence | Radar sequence | Raw growth | Sampling weight |",
                "|---|---|---:|---|---|---:|---:|"]
        for y in (1,0):
            for sign,label2 in ((-1,"worse"),(1,"better")):
                choices=[r for r in rows if r["y"]==y and r["gain"]*sign>1e-12]
                if not choices:continue
                r=max(choices,key=lambda r:sign*r["gain"]*r["w"])
                out.append(f"| {('Dry','Wet')[y]}, {label2} | {r['target']:%d %b %H:%M} | {pct(r['q'])} → {pct(r['p'])} | {r['adj']} | {r['radar']} | {r['growth']:.3f} | {r['w']:g} |")
        out.append("")
    (HERE/"error_cases.md").write_text("\n".join(out)+"\n")


if __name__=="__main__":
    generate()
