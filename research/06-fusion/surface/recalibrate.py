"""Case-control weighted recalibration trained on the first enriched panel only."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from onset import load,OUT,save
from datetime import datetime
import json
def logits(p):
    p=np.clip(p,1e-4,1-1e-4);return np.log(p/(1-p))
def train(p,y,w,kind):
    if kind=="unchanged":return [0.,1.]
    z=logits(p)
    w=w.copy()
    # Keep the original effective number of observed cases, avoiding the artificial precision of weighted dry rows.
    w=w*len(w)/w.sum()
    def loss(b):
        a=b[0];s=b[1] if kind=="slope" else 1.
        x=a+s*z
        return np.sum(w*(np.logaddexp(0,x)-y*x))+4*(a*a+(s-1)**2)
    res=minimize(loss,[0.,1.] if kind=="slope" else [0.],method="BFGS")
    if not res.success and np.max(abs(res.jac))>.001:raise ValueError(res.message)
    return [float(res.x[0]),float(res.x[1] if kind=="slope" else 1.)]
def apply(b,p):
    if list(b)==[0.,1.]:return p.copy()
    return expit(b[0]+b[1]*logits(p))
def group(s):
    stamp=datetime.strptime(s,'%Y%m%d%H%M');start=datetime(2025,10,27) if stamp.year==2025 else datetime(2026,3,16)
    return (stamp-start).days//14+(2 if stamp.year==2026 else 0)
def metrics(q,a):
    w=a['w'];y=a['y'];brier=np.average((q-y)**2,weights=w)
    bins=[];errors=[]
    for lo,hi in zip((0,.05,.15,.30,.50,.75),(.05,.15,.30,.50,.75,1.000001)):
        ix=(q>=lo)&(q<hi)
        if ix.any():
            predicted=np.average(q[ix],weights=w[ix]);observed=np.average(y[ix],weights=w[ix])
            errors.append(w[ix].sum()*abs(predicted-observed))
        else:predicted=observed=None
        bins.append(dict(bounds=[lo,min(hi,1)],raw_n=int(ix.sum()),dates=len({s[:8] for s in a['ts'][ix]}),wet=int(y[ix].sum()),mean_forecast=predicted,observed=observed))
    return dict(brier=float(brier),binned_error=float(sum(errors)/w.sum()),bins=bins,
                first_wet_bin_mean_score=float(np.mean(q[a['first']])),ongoing_wet_mean_score=float(np.mean(q[y&~a['first']])))
def main():
    a=load("dev")
    folds=np.array([group(s) for s in a["ts"]]);oof={}
    for kind in ("unchanged","intercept","slope"):
        q=np.zeros(len(folds))
        for i in range(4):
            train_ix=folds!=i
            b=train(a["p"][train_ix],a["y"][train_ix],a["w"][train_ix],kind)
            q[~train_ix]=apply(b,a["p"][~train_ix])
        oof[kind]=metrics(q,a)
    k=min(oof,key=lambda k:oof[k]['brier'])
    beta=train(a["p"],a["y"],a["w"],k)
    save("calibration-lock",dict(method=k,beta=beta,OOF=oof))
    print("Frozen",k,beta,[(name,v['brier']) for name,v in oof.items()],flush=True)
    t=load("season");test={"raw":t["X"][:,0],"pooled":t["p"],"recalibrated":apply(beta,t["p"])}
    groups=np.array([(datetime.strptime(s,'%Y%m%d%H%M')-datetime(2026,10,12)).days//2 for s in t['ts']])
    report={name:metrics(q,t) for name,q in test.items()};rng=np.random.default_rng(42)
    for ref in ("raw","pooled"):
        diffs=[];ece=[]
        for i in range(2000):
            mult=np.bincount(rng.integers(0,21,21),minlength=21)[groups];w=t['w']*mult
            if not w.sum():continue
            diffs.append(np.average((test[ref]-t['y'])**2-(test['recalibrated']-t['y'])**2,weights=w))
            def err(q):
                bins=np.digitize(q,[.05,.15,.30,.50,.75]);return np.abs(np.bincount(bins,weights=w*(q-t['y']),minlength=6)).sum()/w.sum()
            ece.append(err(test[ref])-err(test['recalibrated']))
        report['recalibrated']['paired_gains_vs_'+ref]=dict(brier_ci=np.quantile(diffs,[.025,.975]).tolist(),binned_error_ci=np.quantile(ece,[.025,.975]).tolist())
    save("calibration-confirmation",report)
    print({n:(v['brier'],v['binned_error']) for n,v in report.items()},flush=True)
if __name__=='__main__':main()
