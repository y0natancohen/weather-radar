"""Build a self-contained, private rain diagnostic from the frozen transfer run."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:">
<title>Radar and rain at Coast</title>
<style>
*{box-sizing:border-box}
body{font:15px/1.5 system-ui,sans-serif;color:#112d39;background:#f1f5f7;margin:auto;max-width:1450px;padding:2vw}
h1,h2,p{margin:0}h1{font-size:clamp(1.6rem,4vw,2.3rem);letter-spacing:-.03em}h2{font-size:1.22rem}
header p,section p,footer{color:#4e606e}
label{display:grid;gap:4px;font-weight:600}
select{padding:.55rem .65rem;font:inherit;color:inherit;background:white;border:1px solid #afbfcd;border-radius:7px}
.controls{display:flex;flex-wrap:wrap;gap:20px;margin:18px 0 12px}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:15px 0}
section{background:white;border:1px solid #d7e2ea;padding:15px;border-radius:14px;min-width:0}
.plot{height:360px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid #e1e8ed;padding:6px 10px}
th:first-child,td:first-child{text-align:left}
tr[data-primary]{background:#e7f5f1}
tr:last-child td{border-bottom:0}
td span{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:7px}
td label{display:block;font-weight:500;cursor:pointer}
td input{accent-color:#145f60;margin-right:10px}
footer,section p{font-size:.9rem;margin:6px 0}
#status{color:#055855;font-weight:650}
@media(max-width:840px){.charts{grid-template-columns:1fr}.controls{gap:8px}.plot{height:305px}section{padding:10px}select{max-width:92vw}}
</style>
<script>__PLOTLY__</script></head>
<body>
<header>
<h1>Radar and rain at Coast</h1>
<p>Phase 62 · Offline comparison at one gauge · Five complete minutes centered on each target</p>
</header>
<div class="controls">
<label>Sample<select id="panel">
<option value="regional_pooled">Regional · Historical and December</option>
<option value="regional_historical">Regional · Historical</option>
<option value="regional_receipt">Regional · December replay</option>
<option value="coast_benchmark">Coast · Benchmark v2</option>
<option value="coast_receipt">Coast · All December issues</option>
<option value="coast_strict">Coast · Ten-minute scans</option>
</select></label>
<label>Forecast lead<select id="lead"><option value="15">+15 min</option><option value="30">+30 min</option>
<option value="60">+60 min</option></select></label>
<label>Alert cutoff<select id="rule"><option value="earlier">Fit on earlier forecasts</option>
<option value="half">Common 50%</option><option value="served">Current product cutoff</option></select></label>
</div>
<p id="status" aria-live="polite"></p>
<div class="charts">
<section><h2>Reliability</h2><p>Points above the diagonal show underprediction. Hover for bin counts.</p>
<div class="plot" id="calibration"></div></section>
<section><h2>Precision and recall</h2><p>Each diamond marks the selected alert cutoff where precision is defined.</p>
<div class="plot" id="precision"></div></section>
</div>
<section><h2>Matched forecasts</h2>
<p>Check rows to show curves. Lower Brier and ranked probability scores are better. The interval compares the frozen choice with each row.</p>
<div style="overflow-x:auto"><table><thead>
<tr><th>Model</th><th>Brier</th><th>RPS</th><th>95% interval for Δ Brier</th><th>Cutoff</th><th>Precision</th><th>Recall</th><th>F1</th><th>Wet below 1%</th></tr>
</thead><tbody id="rows"></tbody></table></div></section>
<footer id="note"></footer>
<footer>Regional history uses design weights. Event and bin counts show actual windows. Repeated forecasts share storms.
Intervals resample storm groups and other UTC dates. The serving cutoffs use later outcomes and provide a retrospective comparison.
A dash indicates an unavailable estimate. These results cannot establish performance at other locations.</footer>
<script>
const report=__REPORT__;
const curves=__CURVES__;
const el=id=>document.getElementById(id);
const models={
tracker:['Frozen radar choice','#006d5b'],grid:['Served grid','#ad4c00'],motion:['Served motion','#ac3c12'],
proposal:['Phase 61 proposal','#4657ab'],refit:['Same radar refit','#8e569f'],coverage:['Coverage refit','#876b13'],
combined:['LK with smoothing and growth','#6d8693'],pure:['Pure LK','#0081a9'],rank:['Rank LK','#b93374'],
spread:['Path spread','#336754'],adaptive:['Adaptive blur','#91511b'],consensus:['Radar ensemble','#374052'],
phase51:['Phase 51','#7b7d83'],phase43:['Phase 43','#a07b51']};
const pct=v=>v==null?'—':(100*v).toFixed(1)+'%';
function update(){
 const id=el('panel').value,h=el('lead').value;
 const [product,panel]=id.split('_');
 const r=report[product][h][panel], scores=r.scores, rule=el('rule');
 rule.options[0].disabled=panel==='benchmark';
 if(rule.selectedOptions[0].disabled)rule.value='half';
 const choice=h==='60'?'path spread':'LK with smoothing and growth';
 el('status').textContent=r.n+' windows · '+(r.n-r.classes[0])+' wet · '+r.storms+' wet storm groups · Frozen choice uses '+choice+'.';
 el('note').textContent=product==='regional'?
 'Regional fits used pre-2026 data. January through June set the alert cutoffs. Historical test dates and receipt replay overlap prior studies.':
 'Coast blends 25% of the radar model into the motion forecast. Benchmark v2 provides cutoffs only for receipt replay. When no ten-minute sequence qualifies, all new arms keep the motion forecast.';
 const names=Object.keys(models).filter(k=>scores[k]);
 el('rows').innerHTML=names.map(k=>{
  const [name,color]=models[k],s=scores[k],a=s.alerts[rule.value],b=s.calibration[0];
  const active=['tracker','motion','proposal','rank','consensus'].includes(k)||(product==='regional'&&k==='grid');
  return '<tr '+(k==='tracker'?'data-primary':'')+'><td><label><input type="checkbox" value="'+k+'" '+(active?'checked':'')+'><span style="background:'+color+'"></span>'+name+'</label></td>'+
  [s.brier.toFixed(5),s.rps.toFixed(5),r.tracker_minus[k].interval.map(v=>v.toFixed(5)).join(' to '),
  pct(a?.threshold),pct(a?.precision),pct(a?.recall),pct(a?.f1),b?b[1]+' / '+b[0]:'—'].map(v=>'<td>'+v+'</td>').join('')+'</tr>';
 }).join('');
 function draw(){
  const cal=[],pr=[],c=curves[id+'_'+h];
  for(const box of el('rows').querySelectorAll('input:checked')){
   const k=box.value,[name,color]=models[k],s=scores[k],a=s.alerts[rule.value];
   const bins=s.calibration.filter(Boolean),[cut,precision,recall]=c[k];
   const line={color,width:k==='tracker'?3:1.8};
   cal.push({name,line,mode:'lines+markers',type:'scatter',x:bins.map(v=>v[2]),y:bins.map(v=>v[3]),customdata:bins,
   hovertemplate:'%{x:.1%} predicted · %{y:.1%} wet<br>%{customdata[1]} wet of %{customdata[0]} cases<extra>'+name+'</extra>'});
   pr.push({name,line,mode:'lines',type:'scatter',x:recall,y:precision,customdata:cut,
   hovertemplate:'%{x:.1%} recall · %{y:.1%} precision<br>%{customdata:.2%} cutoff<extra>'+name+'</extra>'});
   if(a?.precision!=null&&a.recall!=null)pr.push({name,mode:'markers',type:'scatter',marker:{size:10,color,symbol:'diamond',line:{color:'white',width:1}},x:[a.recall],y:[a.precision],
   hovertemplate:'%{x:.1%} recall · %{y:.1%} precision<extra>'+name+'</extra>'});
  }
  const axis=title=>({title:{text:title},range:[-.02,1.02],tickformat:'.0%',dtick:.2,gridcolor:'#e5ebee',zeroline:false});
  const layout={showlegend:false,margin:{t:15,l:55,r:20,b:50},font:{family:'system-ui',size:12,color:'#3d5060'}};
  const opts={responsive:true,displayModeBar:false};
  Plotly.react('calibration',cal,{...layout,xaxis:axis('Mean forecast'),yaxis:axis('Observed frequency'),shapes:[{type:'line',x0:0,y0:0,x1:1,y1:1,layer:'below',line:{dash:'dot',color:'#9ca3af'}}]},opts);
  Plotly.react('precision',pr,{...layout,xaxis:axis('Recall'),yaxis:axis('Precision')},opts);
 }
 el('rows').onchange=draw;
 draw();
}
document.querySelectorAll('select').forEach(s=>s.onchange=update);
update();
</script></body></html>"""


def generate(folder, plotly_js):
    report = json.loads((folder / "transfer.json").read_bytes())
    compressed = (folder / "curves.json.gz").read_bytes()
    if hashlib.sha256(compressed).hexdigest() != report["curves"]:
        raise ValueError("Curves and reported metrics come from different runs")
    markup = HTML.replace("__REPORT__", json.dumps(report))
    markup = markup.replace("__CURVES__", gzip.decompress(compressed).decode())
    (folder / "rain.html").write_text(markup.replace("__PLOTLY__", plotly_js))


if __name__ == "__main__":
    from plotly.offline import get_plotlyjs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    generate(parser.parse_args().folder, get_plotlyjs())
