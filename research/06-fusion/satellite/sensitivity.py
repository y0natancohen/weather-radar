"""Compare 30- and 60-minute acquisition delays with the same frozen local-IR coefficient."""
import json
from study import dataset,evaluate,HERE
from fields import sample,read,LON,LAT
from study import summarize

def main():
    fit=json.loads((HERE/"freeze.json").read_text())["fit"]["15"]["local"]
    rows=dataset("selection",15)
    output={}
    for age in [30,60]:
        for row in rows:row["local"]=sample(read(row["stamp"],f"ir{age}"),LON,LAT)
        days,_,errors=evaluate(rows,"local",fit["weights"])
        output[age]=dict(metrics=summarize(days,"selection"),changed=len(errors))
    (HERE/"lag-sensitivity.json").write_text(json.dumps(output,indent=2))
    print({k:v["metrics"]["weighted"] for k,v in output.items()})
if __name__=="__main__":main()
