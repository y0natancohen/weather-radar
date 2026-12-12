"""Prepare the fixed radar crops without comparing forecast outcomes."""
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,json,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"05-sequence"))
from features import build_origin,LEADS

def main():
    folder_root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE
    core=json.loads((folder_root/"manifest.json").read_text())
    extra=json.loads((folder_root/"supplement.json").read_text())
    folder=folder_root/"cache"
    for label,leads in (("core",LEADS),("notice20",(4,)),("notice25",(5,)),("only15",(3,)),("only60",(12,))):
        dest=folder/label
        dest.mkdir(exist_ok=True)
        if (dest/"index.json").exists():continue
        keys=[]
        for s,fs in core["origins"].items():
            if label=="core":
                if s not in core["usable"]: continue
                pairs=[(f,core) for f in fs]
            elif label.startswith("only"):
                sc=fs[4+LEADS.index(leads[0])]
                pairs=[(f,core) for f in [*fs[:4],sc]]
                if any(m["frames"][f]["status"]!="ok" for f,m in pairs):continue
            else:
                tgt=extra["origins"][s][leads[0]-4]
                pairs=[(f,core) for f in fs[:4]]+[(tgt,extra)]
                if any(m["frames"][f]["status"]!="ok" for f,m in pairs):continue
            for f,m in pairs:
                p=folder/(f+".png")
                if hashlib.sha256(p.read_bytes()).hexdigest()!=m["frames"][f]["sha256"]:raise ValueError(f)
            keys.append(s)
        with ProcessPoolExecutor(4) as pool:
            out=list(pool.map(build_origin,[(datetime.strptime(s,"%Y%m%d%H%M"),folder,dest,leads,i%31==0) for i,s in enumerate(keys)],chunksize=3))
        (dest/"index.json").write_text(json.dumps(out))
        print(label,len(out),flush=True)
if __name__=="__main__":main()
