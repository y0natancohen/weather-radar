"""Run the two registered development stages, selection, and a locked comparison."""
import json
import subprocess
import sys
from pathlib import Path

from judge import compare, judge
from round2_decide import INC, rank, schedule

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "02-results"
BLIND = ROOT / "cache/round2-blind"


def stage(name, split, configs, extra=()):
    args = [sys.executable, str(ROOT / "round2_runner.py"), name, "--split", str(split)]
    for config in configs:
        args.extend(["--config", config])
    subprocess.run([*args, *extra], check=True)
    if "--freeze" not in extra:
        return json.loads((OUT / (name + ".json")).read_text())


def explore():
    grid = [f"lk:{s}:{p}" for s in ("1", "1.5", "2") for p in ("0.30", "0.35", "0.40", "0.45")]
    first = stage("01-footprint", 0, grid)
    parent = schedule(first["arms"])
    suffix = parent.partition(":")[2]
    trials = [parent, *[f"{variant}:{suffix}" for variant in ("lk_slow", "lk_fast", "lk_res25", "lk_res50")]]
    second = stage("02-motion-growth", 0, trials)
    if not all(r["meta"]["coverage_passed"] for r in (first, second)):
        raise ValueError("Development coverage gate failed")
    challengers = rank(second["arms"])[:2]
    if not challengers:
        raise ValueError("HOLD: no feasible development challenger")
    selection = stage("03-selection", 1, challengers)
    options = rank(selection["arms"])
    if not options or not selection["meta"]["coverage_passed"]:
        raise ValueError("HOLD: no feasible selection finalist")
    stage("04-blind", 2, options[:1], ["--freeze"])


def verify():
    frozen = json.loads((OUT / "locked-finalist.json").read_text())
    finalist = frozen["configs"][1]
    manifest = json.loads((BLIND / "manifest.json").read_text())
    test = stage("04-blind", 2, [finalist], ["--data", str(BLIND)])
    if test["meta"]["valid"] != len(manifest["usable"]):
        raise ValueError("Accepted origins differ from frozen archive")
    selection = json.loads((OUT / "03-selection.json").read_text())
    to_pair = lambda record: [record["arms"][name]["days"] for name in (finalist, INC)]
    verdict = judge(compare(*to_pair(selection)), to_pair(test), test["meta"]["coverage_passed"])
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2, allow_nan=False) + "\n")
    print(verdict)


if __name__ == "__main__":
    {"explore": explore, "verify": verify}[sys.argv[1]]()
