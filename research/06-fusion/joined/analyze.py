"""Summarize paired weather-block uncertainty, case classes, and influence of individual storms."""
import gzip,csv,json
from collections import Counter
import numpy as np
from bank import HERE
from judge import judge,compare
from study import clean

def block_summary(a,b):
    totals=np.stack([a,b])[:,:,:,:,:2]
    def calc(arr):
        h,u=arr[:,:,:2,0],arr[:,:,:2,1]
        cz=np.divide(h,u,out=np.full(h.shape,np.nan),where=u>0)
        return (cz[:,:,0]*.6+cz[:,:,1]*.4)
    diffs=[]
    npairs=a.shape[0]//2
    blocks=totals.reshape(2,npairs,2,*totals.shape[2:]).sum(2)
    for idx in np.random.default_rng(42).integers(0,npairs,size=(2000,npairs)):
        s=calc(blocks[:,idx].sum(1))
        diffs.append(s[0]-s[1])
    delta=calc(totals.sum(1))
    one=[]
    for j in range(npairs):
        x=calc(blocks[:,j])
        one.append(x[0]-x[1])
    one=np.array(one)
    return dict(delta=(delta[0]-delta[1]).tolist(),interval=np.nanquantile(diffs,[.025,.975],axis=0).T.tolist(),
                blocks_better=(one>1e-10).sum(0).tolist(),blocks_worse=(one< -1e-10).sum(0).tolist())
def main():
    sel=np.load(HERE/"selection-days.npz")["counts"]
    report={}
    for split,num,op20,op25 in (("fresh",222,"notice20","notice25"),("second_core",335,"second_notice20","second_notice25")):
        a=np.load(HERE/(split+"-days.npz"))["counts"]
        o=json.loads((HERE/(split+"-eval.json")).read_text());cov=o["cases"]/num
        wet=o["wet_days"]
        ablation={k:block_summary(a[2],a[i]) for i,k in enumerate(np.load(HERE/(split+"-days.npz"))["names"]) if i!=2}
        notices={}
        for key in (op20,op25):
            d=np.load(HERE/(key+"-days.npz"))["counts"]
            notices[key]=block_summary(d[2],d[1])
        prog=judge(compare(sel[2],sel[0]),a[[2,0]],cov>=.8 and wet>=4)
        rows=json.loads((HERE/(split+"-cases.json")).read_text())
        outcomes=Counter(); seq=Counter()
        for row in rows:
            for k,v in row["leads"]["15"].items():outcomes[k]+=v[1]
        with gzip.open(HERE/(split+"-changed-pixels.csv.gz"),"rt") as f:
            for row in csv.DictReader(f):
                if row["lead"]=="15" and 25<=int(row["row"])<41 and 25<=int(row["column"])<41:
                    bit=row["verification_sequence"]; seq[row["change"]+"; wet10="+bit[1]+" wet30="+bit[3]]+=1
        worst=sorted(rows,key=lambda r:sum(r["leads"]["15"][k][1] for k in ("new_miss","new_false_alarm")),reverse=True)
        report[split]=dict(case_count=o["cases"],scheduled=num,coverage=cov,wet_days=wet,vs_live=prog,comparisons=ablation,
                           notices=notices,central_changes=outcomes,context=seq,
                           worst_origins=[{"stamp":r["origin"],"errors":r["leads"]["15"]} for r in worst[:5]])
    (HERE/"final-assessment.json").write_text(json.dumps(clean(report),indent=1,allow_nan=False))
    print({k:(r["vs_live"]["verdict"],r["comparisons"]["previous"]["delta"]) for k,r in report.items()})
if __name__=="__main__":main()
