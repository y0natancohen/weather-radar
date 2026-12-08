"""Produce a retrospective error atlas from the fixed development cases."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from combined_growth import fields
from models import CENTRAL, GX, GY, cv2, image_fields
from prepare import DATA, stamps

OUT = Path(__file__).resolve().parent / "atlas"
ARM = json.loads((ROOT/"04-combination/freeze.json").read_text())["finalist"]
OFFSETS = (-15,-10,-5,0,5,10,15,30)
COLORS = ListedColormap(["#e7ecf1","#167b91"])


def sequence(stamp):
    t = datetime.fromisoformat(stamp)
    images = [image_fields(DATA/i.strftime("%Y%m%d%H%M.png")) for i in stamps(t)[:8]]
    _,_,score,pred = next(r for r in fields(images[:4],[ARM]) if r[1]==2)
    masks = np.array([i[0][GY,GX] for i in images],dtype=np.uint8)
    return masks,score,pred


def sample(stamp):
    cv2.setNumThreads(1)
    masks,score,pred = sequence(stamp)
    final = masks[6]
    iy,ix = np.where(CENTRAL & (pred != final))
    if not iy.size:
        return []
    local = cv2.blur(masks[3].astype(np.float32),(5,5))
    rows = []
    for y,x in zip(iy,ix):
        bit = masks[:,y,x].tolist()
        rows.append(dict(stamp=stamp,y=int(y),x=int(x),error="FN" if final[y,x] else "FP",
                         before=bit[5],after=bit[7],bits=bit,score=float(score[y,x]),local=float(local[y,x])))
    return rows


def select(rows):
    grouped = {}
    for row in rows:
        key = row["error"],row["before"],row["after"]
        grouped.setdefault(key,[]).append(row)
    chosen, used = {},set()
    for key,pool in sorted(grouped.items(),key=lambda kv:len(kv[1])):
        def features(r):
            return [r["score"],r["local"],*r["bits"][:5]]
        arr = np.array([features(r) for r in pool])
        median = np.median(arr,axis=0)
        ranks = np.argsort(np.square(arr-median).sum(axis=1),kind="stable")
        row = next(pool[i] for i in ranks if pool[i]["stamp"][:10] not in used)
        used.add(row["stamp"][:10])
        chosen[key] = row
    return grouped,chosen


def plot(chosen,grouped):
    keys = sorted(chosen, key=lambda k:(k[0]=="FN",k[1],k[2]))
    fig, axs = plt.subplots(len(keys),9,figsize=(12.2,9.3))
    fig.subplots_adjust(left=.185, right=.985, top=.89,bottom=.07,hspace=.18,wspace=.04)
    for rowno,key in enumerate(keys):
        row = chosen[key]
        masks,_,pred = sequence(row["stamp"])
        timeline = [*masks[:6],pred,masks[6],masks[7]]
        for col,(ax,img) in enumerate(zip(axs[rowno],timeline)):
            y,x=row["y"],row["x"]
            patch=img[y-7:y+8,x-7:x+8]
            ax.imshow(patch, cmap=COLORS,vmin=0,vmax=1,interpolation="nearest")
            ax.add_patch(Rectangle((6.5,6.5),1,1,fill=False,linewidth=1,edgecolor="#e54f15"))
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#206b8f" if col==6 else "#b2bfc9")
                spine.set_linewidth(1.6 if col==6 else .5)
            if rowno==0:
                ax.set_title(["−15","−10","−5","Issue","+5","+10","Forecast\n+15","+15","+30"][col],fontsize=10,fontweight="bold" if col in (6,7) else "normal")
            if col==0:
                mark="False alarm" if key[0]=="FP" else "Miss"
                desc=("wet" if key[1] else "dry")+" → "+("wet" if key[2] else "dry")
                dt=datetime.fromisoformat(row["stamp"])
                ax.text(-.12,.68,f"{mark} · {desc}",ha="right",va="center",weight="bold",transform=ax.transAxes,fontsize=9)
                ax.text(-.12,.34,dt.strftime("%d %b · %H:%M IST"),ha="right",va="center",transform=ax.transAxes,fontsize=8)
    fig.text(.045,.966,"Where did the rain forecast miss?",weight="bold",fontsize=20,color="#183344")
    fig.text(.045,.938,"Central Tel Aviv · 15-minute development forecasts · each row follows the same marked pixel on a different day",fontsize=10.5,color="#345165")
    fig.text(.045,.032,"Teal = radar echo (or forecast echo in the outlined column). Orange square = error pixel. Row labels show observed +10 → +30 min states.",fontsize=9)
    fig.savefig(OUT/"error-atlas.png",dpi=145,facecolor="white")
    plt.close(fig)


def main():
    source=json.loads((ROOT/"02-results/01-footprint.json").read_text())
    with ProcessPoolExecutor(3) as pool:
        rows=[r for seq in pool.map(sample,source["meta"]["accepted"],chunksize=8) for r in seq]
    grouped,chosen=select(rows)
    plot(chosen,grouped)
    aggregate=[]
    for key,items in sorted(grouped.items()):
        aggregate.append(dict(error=key[0],at10=key[1],at30=key[2],count=len(items),days=len({r["stamp"][:10] for r in items}),
                              case=chosen[key],median_score=float(np.median([r["score"] for r in items]))))
    diagnostic={}
    for mode in ("FP","FN"):
        subset=[r for r in rows if r["error"]==mode]
        diagnostic[mode]=dict(n=len(subset),wet_issue=sum(r["bits"][3] for r in subset),
                              entire_neighborhood_dry=sum(r["local"]==0 for r in subset),
                              last_four_dry=sum(not any(r["bits"][:4]) for r in subset),
                              wet_at_plus30=sum(r["after"] for r in subset))
    (OUT/"cases.json").write_text(json.dumps({"offset_minutes":OFFSETS,"counts":diagnostic,"subclasses":aggregate},indent=2))
    print(diagnostic)
    print([(tuple(i[k] for k in ("error","at10","at30")),i["count"]) for i in aggregate])


if __name__=="__main__":
    main()
