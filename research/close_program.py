"""Apply the registered judge to banked evidence, including a failed coverage gate."""
import json
from judge import judge
from study import INC, OUT, dump

def close():
    locked=json.loads((OUT/'locked-finalist.json').read_text())
    stages=[json.loads(p.read_text()) for p in sorted(OUT.glob('0[1-4]-*.json'))]
    if len(stages)!=4: raise RuntimeError('Incomplete program')
    final=stages[-1]
    paired=[final['arms'][c]['days'] for c in (locked['finalist'],INC)]
    coverage=all(s['meta']['valid']/s['meta']['scheduled']>=.8 and s['meta']['wet_days']>=4 for s in stages)
    args=dict(selection=locked['selection'],test=paired,coverage=coverage)
    dump(OUT/'judge-input.json',args)
    dump(OUT/'verdict.json',judge(**args))
if __name__=='__main__':close()
