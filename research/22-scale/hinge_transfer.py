"""Apply the frozen upper-range correction to archived coastal and inland forecasts."""
from datetime import datetime
import json
import numpy as np
import hinge
from recalibrate import HERE,trajectory as path
from path_transfer import inland
G=path.g


def run():
    h=60
    peak=json.loads((path.HERE/"path-lock.json").read_text())["60"]
    lock=json.loads((HERE/"hinge-lock.json").read_text())
    coastal=G.load_minutes(path.POINT/"cache/gauge")
    obs=inland.inland_observations(inland.SPLITS)
    output={}
    for station in ("coast","inland"):
        out={}
        blocks=[]
        for split in (("selection",) if station=="coast" else ())+tuple(inland.SPLITS):
            if station=="coast":
                rows,features=path.load(split,h,coastal)
            else:
                w=json.loads((path.POINT/f"{split}-design.json").read_text())["weights"]
                raw=json.loads((inland.CACHE/f"{split}-radar.json").read_text())
                rows=[];shapes=[]
                for s,v in sorted(raw.items()):
                    target=G.issue_time(s)+60*G.MINUTE
                    if target not in obs or target not in coastal:continue
                    proj={k:(gr,lv) for k,(lv,gr) in zip(inland.LEADS,v,strict=True)}
                    gr,lv=proj[70]
                    rows.append(dict(scan=s,horizon=h,w=w[s],y=int(obs[target]>0),growth=gr,live=lv))
                    shapes.append(path.path_shape(proj,h))
                features=path.design(shapes)
            p=path.forecast(rows,h,features[peak["winner"]],peak["coef"])
            q=hinge.forecast(p,lock["family"],lock["coefficients"])
            live=G.base(rows,"reference")
            scores=G.evaluate(rows,dict(growth=G.base(rows,"finalist"),live=live,challenger=q),np.ones(len(p),bool),coastal if station=="coast" else obs)
            m=G.evaluate(rows,dict(growth=p,live=live,challenger=q),np.ones(len(p),bool),coastal if station=="coast" else obs)
            scores["gain_vs_path"]=m["gain_vs_growth"]
            out[split]=scores
            if split not in inland.SPLITS:continue
            start,end=map(datetime.fromisoformat,inland.PERIODS[split])
            b=np.zeros((((end-start).days+1)//2,4))
            y=np.array([r["y"] for r in rows]);w=np.array([r["w"] for r in rows])
            dates=[((G.issue_time(r["scan"])+60*G.MINUTE).astimezone(G.ZONE).date()-start.date()).days//2 for r in rows]
            np.add.at(b,dates,np.column_stack((w,w*(p-y)**2,w*(live-y)**2,w*(q-y)**2)))
            blocks.append(b)
        out["pooled"]=G.gain_intervals(blocks)
        output[station]=out
    (HERE/"hinge-transfer.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
