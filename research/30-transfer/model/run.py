from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
sys.path.insert(0, str(R / "14-dense"))
import storm

g = storm.g
lock = json.loads((R / "14-dense/lock.json").read_text())
rules = ["unchanged", "discordant_half", "discordant_zero", "all_half", "all_zero"]


def panel(split):
    rows = [r for r in g.load(split) if r["horizon"] == 15]
    field = {}
    with gzip.open(R / f"07-point/{split}-features.csv.gz", "rt") as source:
        for r in csv.DictReader(source):
            field.setdefault(r["scan"], {})[int(r["scan_lead"])] = float(r["growth"])
    agreement = [field[r["scan"]][15] < field[r["scan"]][20] < field[r["scan"]][25] for r in rows]
    return rows, np.array(agreement)


def apply(rule, growth, weather, agreement):
    if rule == "unchanged":
        return weather
    gate = weather > growth
    if rule.startswith("discordant"):
        gate &= ~agreement
    return np.where(gate, growth + (weather-growth)*(0.5 if rule.endswith("half") else 0), weather)


def choose(obs):
    rows, agreement = panel("train")
    old = g.load("train_old")
    features, _ = storm.dep.matrix(old, obs, 20)
    params = storm.dep.fit_all(features, old, storm.bounded.FAMILY)
    x, _ = storm.dep.matrix(rows, obs, 20)
    growth = g.base(rows, "finalist")
    raw = storm.dep.forecast(x, rows, params, storm.bounded.FAMILY)
    early = np.array([r["scan"][:8] < "20251208" for r in rows])
    first = [r for r, ok in zip(rows, early) if ok]
    late = [r for r, ok in zip(rows, early) if not ok]
    beta = storm.coefficients("signed_trend", growth[early], raw[early], first)
    weather = storm.predict("signed_trend", beta, growth, raw)
    losses = {rule: g.brier(late, apply(rule, growth, weather, agreement)[~early]) for rule in rules}
    gated = apply("discordant_half", growth, weather, agreement)[~early]
    unmodified = weather[~early]
    affected = np.flatnonzero(gated != unmodified)
    diff = [(unmodified[i]-late[i]["y"])**2-(gated[i]-late[i]["y"])**2 for i in affected]
    cases = []
    for i in (affected[np.argmax(diff)], affected[np.argmin(diff)]):
        target = g.issue_time(late[i]["scan"]) + 15*g.MINUTE
        cases.append(dict(target=target.astimezone(g.ZONE).isoformat(), y=late[i]["y"],
                          weather=unmodified[i], gated=gated[i],
                          gauge_trace=[obs.get(target+j*g.MINUTE) for j in range(-5,6)]))
    diagnostics = dict(changed=len(affected), wet=sum(late[i]["y"] for i in affected), cases=cases)
    (HERE/"development-cases.json").write_text(json.dumps(diagnostics, indent=2)+"\n")
    return dict(rule=min(losses, key=losses.get), losses=losses)


def score(rows, agreement, obs, rule):
    x, supported = storm.dep.matrix(rows, obs, 20)
    growth = g.base(rows, "finalist")
    raw = storm.dep.forecast(x, rows, lock["raw_params"], storm.bounded.FAMILY)
    weather = storm.predict(lock["winner"], lock["beta"]["15"], growth, raw)
    predicted = apply(rule, growth, weather, agreement)
    report = g.evaluate(rows, dict(growth=growth, live=weather, challenger=predicted), supported, obs)
    report["gain_vs_weather"] = report.pop("gain_vs_live")
    report["scores"]["weather"] = report["scores"].pop("live")
    changed = predicted != weather
    report["changed"] = int(changed.sum())
    report["changed_wet"] = sum(int(r["y"]) for r,c in zip(rows,changed) if c)
    if changed.any():
        indices = np.flatnonzero(changed)
        loss_delta = [(weather[i]-rows[i]["y"])**2-(predicted[i]-rows[i]["y"])**2 for i in indices]
        report["cases_vs_weather"] = [dict(scan=rows[i]["scan"], y=rows[i]["y"], growth=growth[i], weather=weather[i], candidate=predicted[i]) for i in (indices[np.argmin(loss_delta)],indices[np.argmax(loss_delta)])]
    return report


def main():
    obs = g.load_minutes(R / "07-point/cache/gauge")
    choice = choose(obs)
    path = HERE / "choice.json"
    if path.exists() and json.loads(path.read_text()) != choice:
        raise ValueError("Development choice changed")
    path.write_text(json.dumps(choice, indent=2)+"\n")
    fixed = score(*panel("selection"), obs, choice["rule"])
    archive = R / "29-fallback"
    fields = json.loads((archive / "spring-fields.json").read_text())
    rows = []
    agreement = []
    for r in json.loads((archive / "spring/scores.json").read_text())["cases"]:
        if r["status"] == "ok":
            v = fields[r["scan"]]
            rows.append(dict(scan=r["scan"], horizon=15, w=r["w"], y=r["y"], growth=v[4], live=v[3], lag5=v[5]))
            agreement.append(v[2] < v[5] < v[4])
    spring = score(rows, np.array(agreement), g.load_minutes(archive / "spring/cache/gauge"), choice["rule"])
    (HERE / "scores.json").write_text(json.dumps(dict(fixed=fixed, spring=spring), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
