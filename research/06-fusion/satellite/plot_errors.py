"""Plot source brightness and radar sequences for four deterministic error classes."""
from collections import Counter
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from study import HERE,BANK,dataset
from fields import read,sample,LON,LAT,CENTRAL

def main():
    records=json.loads((HERE/"blind-trend-errors.json").read_text())
    pool={r["stamp"]:r for r in dataset("blind",15)}
    pairs=[(0,1),(1,0),(0,0),(1,1)]
    labels=["New false alarm","New miss","Removed false alarm","Recovered miss"]
    titles=["IR at −60","IR at −30","IR brightness change","Radar at issue","Radar at +10","Radar at +15","Radar at +30"]
    fig,axes=plt.subplots(4,7,figsize=(11.8,7.8),layout="constrained")
    used=set()
    for row_idx,(pair,label) in enumerate(zip(pairs,labels)):
        group=[r for r in records if (r["truth"],r["new"])==pair]
        times=Counter(r["stamp"] for r in group)
        # Prefer the largest affected origin not already illustrated in another category.
        stamp=next((t for t,n in times.most_common() if t not in used),times.most_common(1)[0][0])
        used.add(stamp)
        rec=next(r for r in group if r["stamp"]==stamp);y,x=rec["y"],rec["x"]
        row=pool[stamp];prior=sample(read(stamp,"ir60"),LON,LAT)
        with np.load(BANK/"blind"/(stamp+".npz")) as z:
            maps=[prior,row["local"],row["trend"],z["past"][-1],z["truth"][1],z["truth"][2],z["truth"][3]]
        for j,a in enumerate(maps):
            ax=axes[row_idx,j]
            if j==2:ax.imshow(a,cmap="RdBu_r",vmin=-.3,vmax=.3)
            elif j<=1:ax.imshow(a,cmap="gray",vmin=0,vmax=1)
            else:ax.imshow(a,cmap="Blues",vmin=0,vmax=1)
            ax.set_xticks([]);ax.set_yticks([]);ax.scatter([x],[y],marker="s",s=40,facecolor="none",edgecolor="#ed7d00",linewidth=1.6)
            if not row_idx:ax.set_title(titles[j],fontsize=10)
            if not j:
                ax.set_ylabel(label+"\n"+stamp[4:6]+"/"+stamp[6:8]+" "+stamp[8:10]+":00",fontsize=9)
    fig.suptitle("When delayed satellite brightness changed a rain decision\nTel Aviv  ·  dates in local time  ·  same marked pixel across every row",fontsize=15)
    fig.supxlabel("IR imagery © EUMETSAT via EUMETView. Radar echoes from IMS. Change = later minus earlier rendered brightness.",fontsize=9)
    fig.savefig(HERE/"error-atlas.png",dpi=150)
if __name__=="__main__":main()
