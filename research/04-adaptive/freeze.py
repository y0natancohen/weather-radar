"""Freeze the completed selection evidence before the independent comparison."""
from pathlib import Path
import hashlib
import json

here = Path(__file__).resolve().parent
selection = json.loads((here/"selection.json").read_text())
eligible = [arm for arm,r in selection.items() if arm!="narrow" and r["delta"]["central15"]>=0 and min(r["delta"][k] for k in ("gain30","gain60"))>=-.01]
arm = max(eligible,key=lambda a:selection[a]["delta"]["gain15"])
ids = [here/"REGISTRATION.md",here.parent/"adaptive_regime.py",here/"shortlist.json",here/"selection.json",here/"development.json"]
packet = dict(incumbent="narrow",finalist=arm,selection=selection[arm]["delta"],inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ids})
frozen = here/"locked.json"
if frozen.exists():
    assert json.loads(frozen.read_text()) == packet
else:
    with frozen.open("x") as f:
        json.dump(packet,f,indent=2)
print(json.dumps(packet))
