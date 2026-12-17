"""Standalone Plotly radar scorecard and paired case browser for private review."""

import csv
import json
from datetime import datetime

import numpy as np
from inventory import minute
from radar_run import OUT, RESULTS, locked_selection
from replay import NAMES, quartet, read
from transport import flows, forecast


def pick(block):
    groups = json.loads((OUT / "splits.json").read_text())[block]
    cases = []
    for path in sorted((OUT / block).glob("*.npz")):
        with np.load(path) as z:
            data = z["stats"][:, [NAMES.index("combined"), NAMES.index("spread")], 13]
            keys = z["keys"].tolist()
        counts = data[:, :, :18].reshape(len(data), 2, 2, 9)
        supported = (counts[:, :, :, 6] > 0).all(axis=(1, 2)) & (
            counts[:, 0, 0, [0, 2]].sum(axis=1) >= 16
        )
        for i in np.where(supported)[0]:
            score = 1 - counts[i, :, :, 5] / counts[i, :, :, 6]
            base, path = score @ [0.6, 0.4]
            cases.append((path - base, keys[i], base, path))
    cases.sort()
    chosen = []
    used = set()
    for label, items in [
        ("Gain", cases[::-1]),
        ("Loss", cases),
        ("Sample", np.random.default_rng(62).permutation(len(cases))),
    ]:
        events = set()
        for row in items:
            diff, key, base, path = cases[row] if label == "Sample" else row
            group = groups[key]
            if key in used or group in events or not group.startswith("storm"):
                continue
            if (label == "Gain" and diff <= 0) or (label == "Loss" and diff >= 0):
                continue
            chosen.append((label, key, base, path))
            used.add(key)
            events.add(group)
            if len(events) == 5:
                break
    return chosen


def render(block, row):
    label, key, base, path = row
    t = minute(key)
    history = quartet(t)
    flow = flows(history, ["lk"])["lk"]
    ref, multi = [
        forecast(history, flow, [14], name)[0][0, 8:-8, 8:-8]
        for name in ("combined", "spread")
    ]
    truth = read(t + 70)[0][131:197, 131:197]
    earlier, now = [history[i][1][131:197, 131:197] for i in (0, 3)]
    maps = [earlier, now, truth, ref, multi, multi - truth]
    arrows = []
    for y in range(5, 66, 10):
        for x in range(5, 66, 10):
            u, v = flow[:, y + 131, x + 131]
            if 0 <= x + u < 66 and 0 <= y + v < 66 and np.hypot(u, v) > 0.5:
                arrows.append([x, y, float(x + u), float(y + v)])
    time = datetime.strptime(key, "%Y%m%d%H%M").strftime("%d %b %Y  ·  %H:%M")
    return {
        "label": f"{block.title()}  /  {label}  /  {time}",
        "base": base,
        "path": path,
        "arrows": arrows,
        "maps": [np.round(a.astype(float), 2).tolist() for a in maps],
    }


def scores(block):
    vectors = json.loads((RESULTS / "vectors.json").read_text())
    key = block + "-dense"
    if key not in vectors:
        key = block
    with (RESULTS / f"{block}.csv").open() as file:
        rows = list(csv.DictReader(file))
    return {
        "rows": rows,
        "tracks": vectors[key]["by_scan_minute"],
        "dense": key != block,
    }


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Where did the echoes go?</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:3% 4%;max-width:1250px;background:#f3f6f4;color:#152e37;
font:16px/1.45 -apple-system,BlinkMacSystemFont,sans-serif}h1,h2{letter-spacing:-.035em;line-height:1.1;margin:12px 0}
h1{font-size:clamp(32px,5vw,58px)}h2{font-size:28px}b{color:#00675f}p{max-width:840px;margin:8px 0 18px}
small{font-size:12px;font-weight:700;letter-spacing:.12em;color:#0b7067}main{display:grid;grid-template-columns:1fr 1fr;gap:12px}
article,section{min-width:0;background:white;border:1px solid #dce7e6;border-radius:14px;padding:16px;margin:12px 0}
select{border:1px solid #b9d0ce;background:white;border-radius:8px;padding:10px 14px;font:inherit;max-width:100%;color:#143d49}
.chart{height:360px}#maps{height:min(73vw,780px)}header{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
@media(max-width:800px){main{grid-template-columns:1fr}article{margin:0}main{margin:12px 0}body{padding:4% 2%}
#maps{height:140vw}section{padding:7px}}
</style>
<small>TEL AVIV &nbsp; / &nbsp; RADAR REPLAY &nbsp; / &nbsp; PHASE 62</small>
<h1>Where did the echoes go?</h1>
<p>The clock starts at the last radar scan. When the scan is ten minutes old, the app's +15, +30 and +60 forecasts correspond to 25, 40 and 70 minutes here. These scores concern radar echoes only.</p>
<header><select id="split"><option>confirmation</option><option>selection</option><option>development</option></select>
<select id="metric"><option value="fss">Neighborhood overlap ↑</option><option value="brier">Radar Brier ↓</option>
<option value="csi">Pixel CSI ↑</option><option value="core_csi">Strong core CSI ↑</option></select></header>
<main><article><b>All eligible maps</b><div class="chart" id="scores"></div></article>
<article><b>Direction on surviving moving cores</b><div class="chart" id="direction"></div></article></main>
<p id="note"></p>
<section><small>CASE REVIEW &nbsp; / &nbsp; ISSUE +60</small>
<h2>One field or five possible paths?</h2>
<p>Choose a case to compare the growth projection with a five-path average. Times are local scan times. Arrows show five minutes of estimated motion. North is up. Each square spans 66 radar pixels.</p>
<select id="case"></select><p id="stats"></p>
<div id="maps"></div>
<p>The first two maps show relative echo strength. The next three use white for zero coverage and dark teal for full coverage. The last map shows <strong style="color:#be4021">excess forecast echo</strong> and <strong style="color:#3145a1">missed echo</strong>. Cases require at least 16 observed echo pixels in the inner square at verification. Gains and losses each take up to one extreme per storm. The sample uses seed 62. These examples illustrate errors and do not estimate their frequency.</p></section>
<script>__PLOTLY__</script><script>
const data=__DATA__, $=id=>document.getElementById(id), config={responsive:true,displayModeBar:false};
const names={still:'Last scan',lk:'Mask LK',rank:'Rank LK',combined:'Growth',spread:'Five paths',adaptive:'Wider blur'};
const colors=['#999999','#55599a','#bc4d6a','#00746e','#e27a17','#498bcd'];
const layout={margin:{l:55,r:16,t:16,b:90},font:{family:'Arial',color:'#213e48',size:12},hovermode:'x unified',
legend:{orientation:'h',y:-.24,font:{size:11}},xaxis:{title:{text:'Minutes after scan'},gridcolor:'#eaf0f0'},
yaxis:{rangemode:'tozero',gridcolor:'#eaf0f0'}};
function refresh(){
const block=$('split').value, d=data.scores[block], metric=$('metric').value;
const line=(k,i,x,y,extra={})=>({x,y,name:names[k],mode:'lines+markers',marker:{size:5},line:{color:colors[i]},...extra});
const curves=Object.keys(names).map((k,i)=>{let a=d.rows.filter(r=>r.method===k);
return line(k,i,a.map(r=>+r.minutes),a.map(r=>r[metric]?+r[metric]:null))});
Plotly.react('scores',curves,layout,config);
const tracks=['lk','rank'].map((k,i)=>{let x=Object.keys(d.tracks).map(Number).filter(n=>n<=70).sort((a,b)=>a-b);
let y=x.map(n=>d.tracks[n][k]);return line(k,i+1,x,y.map(r=>r.within30==null?null:r.within30*100),
{customdata:y.map(r=>[r.n,r.events]),hovertemplate:'%{y:.1f}% · %{customdata[0]} cores · %{customdata[1]} events<extra></extra>'})});
Plotly.react('direction',tracks,{...layout,yaxis:{title:{text:'Within 30° (%)'},range:[0,105]}},config);
$('note').textContent='Direction uses '+(d.dense?'the denser 15-minute sensitivity sample':'the seeded sample')+
'. Links end on ambiguity. Hover for support. The strict confirmation block has just three active storm groups. Sparse long paths make direction provisional.';
}
function example(){
const c=data.cases[+$('case').value], delta=c.path-c.base;
$('stats').textContent='Neighborhood overlap   ·   growth '+c.base.toFixed(3)+'   /   five paths '+c.path.toFixed(3)+'   /   change '+(delta>0?'+':'')+delta.toFixed(3);
const narrow=innerWidth<=800, cols=narrow?2:3, rows=6/cols, annotations=[];
let l={margin:{l:2,r:2,t:28,b:2},annotations,height:$('maps').clientHeight};
const titles=['15 min earlier','Latest + motion','Observed at +70','Growth','Five paths','Signed error'];
let traces=c.maps.map((z,i)=>{
let j=i?String(i+1):'', a=(i%cols)/cols, b=1-Math.floor(i/cols)/rows;
l['xaxis'+j]={domain:[a+.01,a+1/cols-.01],visible:false,range:[-.5,65.5],constrain:'domain',anchor:'y'+j};
l['yaxis'+j]={domain:[b-1/rows+.065,b],visible:false,range:[65.5,-.5],scaleanchor:'x'+j,constrain:'domain',anchor:'x'+j};
annotations.push({text:titles[i],x:a+.5/cols,y:b,xref:'paper',yref:'paper',xanchor:'center',yanchor:'bottom',showarrow:false,font:{size:narrow?11:14}});
return {type:'heatmap',z,xaxis:'x'+j,yaxis:'y'+j,zmin:i===5?-1:0,zmax:i<2?16:1,showscale:false,
colorscale:i===5?[[0,'#3145a1'],[.5,'#fafafa'],[1,'#be4021']]:i<2?[[0,'#f3f7fa'],[.08,'#74cccc'],[.35,'#0e735f'],[.65,'#fbba40'],[1,'#b11e44']]:[[0,'#f3f7fa'],[1,'#006d65']],
hovertemplate:'x %{x}, y %{y} · %{z:.2f}<extra></extra>'}});
for(let [ax,ay,x,y] of c.arrows)annotations.push({ax,ay,x,y,xref:'x2',yref:'y2',axref:'x2',ayref:'y2',text:'',arrowhead:2,arrowwidth:1.1,arrowcolor:'#182844'});
Plotly.react('maps',traces,l,config)}
$('case').replaceChildren(...data.cases.map((c,i)=>new Option(c.label,i)));
$('case').onchange=example;$('split').onchange=$('metric').onchange=refresh;
refresh();example();window.addEventListener('resize',example);
</script>"""

if __name__ == "__main__":
    from plotly.offline import get_plotlyjs

    locked_selection()
    blocks = ["confirmation", "selection", "development"]
    cases = [render(b, row) for b in blocks[:2] for row in pick(b)]
    data = {"scores": {b: scores(b) for b in blocks}, "cases": cases}
    (OUT / "atlas.html").write_text(
        PAGE.replace("__PLOTLY__", get_plotlyjs()).replace(
            "__DATA__", json.dumps(data, allow_nan=False)
        )
    )
