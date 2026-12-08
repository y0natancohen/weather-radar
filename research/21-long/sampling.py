"""Separate changes in +30 model ranking from sampling and inverse weights on February's clock."""
import csv
import gzip
import json
import numpy as np
import neighborhood as nb


def main():
    h=30
    model=json.loads((nb.HERE/"neighborhood-lock.json").read_text())[str(h)]
    with gzip.open(nb.HERE/"february-raw.csv.gz","rt") as f:
        rows=[dict(scan=r["scan"],horizon=h,w=1,y=int(r["y"]),**{k:float(r[k]) for k in ("live","growth","spatial","max5","lag5","lag5_spatial")})
              for r in csv.DictReader(f) if r["supported"]=="1" and int(r["horizon"])==h and r["y"]!=""]
    base,features=nb.inputs(rows)
    p=nb.pred(base,features[model["arm"]],model["coeff"])
    weights=json.loads((nb.POINT/"february-design.json").read_text())["weights"]
    earlier=set(json.loads((nb.POINT/"february-supported.json").read_text()))
    selected=np.array([r["scan"] in earlier for r in rows])
    y=np.array([r["y"] for r in rows])
    old=(base-y)**2; new=(p-y)**2
    out={}
    for name,idx,w in (("sample_weighted",selected,np.array([weights[r["scan"]] if r["scan"] in earlier else 0 for r in rows])),
                       ("sample_unweighted",selected,np.ones(len(y))),("additional",~selected,np.ones(len(y))),("all",np.ones(len(y),bool),np.ones(len(y)))):
        use=np.flatnonzero(idx); change=w*(old-new)
        gain=np.sum(change[idx]); order=use[np.argsort(change[idx])]
        def case(i):
            return dict(scan=rows[i]["scan"],target=(nb.g.issue_time(rows[i]["scan"])+h*nb.g.MINUTE).astimezone(nb.g.ZONE).isoformat(),
                  y=int(y[i]),growth=float(base[i]),p=float(p[i]),w=int(w[i]),contribution=float(change[i]/w[idx].sum()))
        out[name]=dict(n=len(use),wet=int(y[idx].sum()),skill=float(1-np.average(new[idx],weights=w[idx])/np.average(old[idx],weights=w[idx])),
            absolute_wet_gain=float(change[idx&(y==1)].sum()/w[idx].sum()),absolute_dry_gain=float(change[idx&(y==0)].sum()/w[idx].sum()),
            largest_loss=case(order[0]),largest_gain=case(order[-1]))
    (nb.HERE/"sampling.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)
if __name__=="__main__":
    main()
