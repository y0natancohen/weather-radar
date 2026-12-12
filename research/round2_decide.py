"""Apply the registered adaptive selection rules to already-scored paired arms."""
import json
import sys
from pathlib import Path

from judge import compare, safe

INC = "lk:2:0.35"


def schedule(arms):
    chosen = []
    for i in range(5):
        center = arms[INC]["metrics"]["central"][i]
        eligible = [name for name, arm in arms.items() if arm["metrics"]["central"][i] >= center]
        chosen.append(max(eligible, key=lambda name: (arms[name]["metrics"]["weighted"][i], name == INC)))
    params = [name.split(":")[1:] for name in chosen]
    return "lk:" + ":".join(",".join(values) for values in zip(*params))


def rank(arms):
    reference = arms[INC]["days"]
    deltas = {name: compare(record["days"], reference) for name, record in arms.items() if name != INC}
    return sorted((name for name, gain in deltas.items() if safe(gain)), key=lambda name: (-deltas[name]["gain15"], name.split(":")[0] != "lk", name))


if __name__ == "__main__":
    operation, infile = sys.argv[1:]
    arms = json.loads(Path(infile).read_text())["arms"]
    if operation == "schedule":
        print(schedule(arms))
    elif operation == "rank":
        print(*rank(arms), sep="\n")
    else:
        raise ValueError(operation)
