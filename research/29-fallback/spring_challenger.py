"""Secondary transfer of the unchanged phase-14 weather-block correction to the spring sample."""
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys
import subprocess

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/"spring"),str(HERE.parent/"14-dense")]
if sys.argv[1:]==["--fields"]:
    import spring_transfer as study
    ds=json.loads((HERE/"spring/scores.json").read_bytes())
    vals={r["scan"]:study.winter.point(tuple(HERE/"spring/cache/radar"/(k+".png") for k in r["frames"])) for r in ds["cases"] if r["status"]=="ok"}
    (HERE/"spring-fields.json").write_text(json.dumps(vals)+"\n")
    sys.exit(0)
import storm

def main():
    dataset=json.loads((HERE/"spring/scores.json").read_bytes())
    subprocess.run([sys.executable,__file__,"--fields"],check=True)
    fields=json.loads((HERE/"spring-fields.json").read_bytes())
    known=set()
    for file in (HERE.parent/"08-point/panel.csv.gz",HERE.parent/"08-point/cache/half-hour-panel.csv.gz"):
        with gzip.open(file,"rt") as f:
            for r in csv.DictReader(f):
                if r["split"]=="spring" and r["horizon"]=="15":
                    known.add(datetime.fromisoformat(r["target_utc"]))
    prior_dates=set(dataset["previous_wet_dates"])
    groups=dict(all=[],new_targets=[],outside_old_wet_dates=[])
    for r in dataset["cases"]:
        if r["status"]!="ok":continue
        v=fields[r["scan"]]
        entry=dict(scan=r["scan"],horizon=15,w=r["w"],y=r["y"],growth=v[4],live=v[3],lag5=v[5])
        groups["all"].append(entry)
        if datetime.fromisoformat(r["target"]) not in known:groups["new_targets"].append(entry)
        if r["day"] not in prior_dates:groups["outside_old_wet_dates"].append(entry)
    obs=storm.g.load_minutes(cache=HERE/"spring/cache/gauge")
    lock=json.loads((HERE.parent/"14-dense/lock.json").read_bytes())
    out={k:storm.evaluate(rows,obs,lock,("2026-03-16","2026-04-13")) for k,rows in groups.items()}
    if abs(out["all"]["scores"]["growth"]["brier"]-dataset["all"]["scores"]["growth"]["brier"])>1e-12:
        raise ValueError("Frozen reference parity failed")
    (HERE/"spring-challenger.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for k,v in out.items():print(k,v["n"],v["wet"],v["gain_vs_growth"])
if __name__=="__main__":main()
