"""Freeze, issue and verify prospective municipal-gauge experiments."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from functools import lru_cache
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "serving"), str(ROOT / "research")]
from source_store import SourceStore
from rain_target import TARGET, observed

PROTOCOL = 1
DAY = 86400
SLOT = 300
LEADS = (15, 30, 60)
OFFICIAL = {"178": (32.058, 34.7588), "275": (32.13, 34.8324),
            "54": (32.007, 34.814), "124": (31.8342, 34.6374), "46": (32.473, 34.882)}
COAST = "178"
CADENCE = {COAST: 60, "275": 300}
MIN_WET_DAYS = 3
MIN_CLASS_ISSUES = 20
SHRINKAGE = 24


@lru_cache(maxsize=1)
def geography():
    coords = dict(OFFICIAL)
    with gzip.open(ROOT / "research/47-gauge-fusion/municipal.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            station = row["map_station_id"]
            if station not in {"82", "83"}:
                coords[station] = (float(row["latitude"]), float(row["longitude"]))
    if len(coords) != 17:
        raise ValueError("Municipal inventory must contain 12 independent gauges")
    order = {}
    for target, (lat, lon) in coords.items():
        xscale = math.cos(math.radians(lat))
        order[target] = sorted((s for s in coords if s != target), key=lambda s:
                               ((lat - coords[s][0]) ** 2 + (xscale * (lon - coords[s][1])) ** 2, s))
    return order


def rain_history(store, start, end, as_of):
    """One canonical instrument per physical site; never count a map alias as a donor."""
    history = defaultdict(dict)
    for src in ("coast_minute", "station", "municipal"):
        for row in store.rows(src, start, end, as_of):
            if src == "station":
                if row.key == COAST or row.key not in OFFICIAL:
                    continue
                value = row.value.get("Rain")
                if value in (None, "", "-"):
                    continue
                site = row.key
            elif src == "coast_minute":
                if row.key != "299":
                    continue
                value, site = row.value, COAST
            else:
                if row.key in ("82", "83") or row.key not in geography() or row.key in OFFICIAL:
                    continue
                value, site = row.value, row.key
            amount = float(value)
            if not math.isfinite(amount) or not 0 <= amount <= 200:
                raise ValueError("Invalid rainfall for " + site)
            history[site][row.observed] = amount
    return history


def wet_window(history, site, end):
    step = CADENCE.get(site, 600)
    if end % step:
        return None
    values = history.get(site, {})
    times = range(end-600+step, end+1, step)
    if any(t not in values for t in times):
        return None
    return int(any(values[t] > 0 for t in times))


def signals(store, issue):
    cutoff = issue - 1800
    history = rain_history(store, cutoff-1200, cutoff, issue)
    values = {}
    for site in history:
        step = CADENCE.get(site, 600)
        wet = wet_window(history, site, cutoff - cutoff % step)
        if wet is not None:
            values[site] = wet
    return values


def feature_key(values, site, blocked, municipal):
    def visible(s):
        return s != blocked and (municipal or s in OFFICIAL)

    local = values[site] if visible(site) and site in values else 2
    categories = []
    for official in (True, False):
        peers = [values[s] for s in geography()[site]
                 if (s in OFFICIAL) == official and visible(s) and s in values]
        # Nearest and any-wet distinguish local showers from distant rain.
        categories.extend((peers[0], max(peers)) if peers else (2, 2))
    codes = (local, *categories)
    return None if all(c == 2 for c in codes) else "".join(str(c) for c in codes)


def label_freeze(end):
    return (end // DAY + 2) * DAY


class Labels:
    def __init__(self, store, as_of):
        self.store = store
        self.as_of = as_of
        self.by_day = {}

    def at(self, site, issue, lead):
        end = issue + (lead + (2 if site == COAST else 5)) * 60
        freeze = label_freeze(end)
        if freeze > self.as_of:
            return None
        day = end // DAY * DAY
        if day not in self.by_day:
            self.by_day = {d: h for d, h in self.by_day.items() if d >= day-DAY}
            self.by_day[day] = rain_history(self.store, day-600, day+DAY-1, freeze)
        if site == COAST:
            label = observed(self.by_day[day][site], issue + lead*60, unit=60)
            return None if label is None else int(label > 0)
        return wet_window(self.by_day[day], site, end)


def fit(store, start, end, now):
    if end > now or start >= end or start % SLOT or end % SLOT:
        raise ValueError("Training bounds must be past five-minute UTC boundaries")
    labels = Labels(store, end)
    counts = defaultdict(lambda: defaultdict(Counter))
    examples = defaultdict(lambda: [set(), set()])
    wet_days = defaultdict(set)
    sites = tuple(geography())
    for issue in range(start, end, SLOT):
        values = signals(store, issue)
        if not values:
            continue
        for target in sites:
            outcomes = [(lead, labels.at(target, issue, lead)) for lead in LEADS]
            outcomes = [(lead, y) for lead, y in outcomes if y is not None]
            if not outcomes:
                continue
            no_local = {s: value for s, value in values.items() if s != target}
            for excluded in ("network", *sites):
                if target == excluded:
                    continue
                keys = Counter(key for visible in (values, no_local) for municipal in (False, True)
                               if (key := feature_key(visible, target, excluded, municipal)) is not None)
                if not keys:
                    continue
                for lead, y in outcomes:
                    for flag in ((False, True) if target in OFFICIAL else (True,)):
                        group = model_key(flag, excluded, lead)
                        for key, frequency in keys.items():
                            counts[group][key][y] += frequency / 4
                        examples[group][y].add(issue)
                        if y:
                            wet_days[group].add(issue // DAY)
    models = {}
    for group, table in counts.items():
        dry, wet = map(len, examples[group])
        ready = min(dry, wet) >= MIN_CLASS_ISSUES and len(wet_days[group]) >= MIN_WET_DAYS
        models[group] = dict(dry_issues=dry, wet_issues=wet, wet_days=len(wet_days[group]), ready=ready)
        if ready:
            events = sum(c[1] for c in table.values())
            total = sum(sum(c.values()) for c in table.values())
            prior = (events + 1) / (total + 2)
            models[group].update(prior=prior, probabilities={
                key: (c[1] + SHRINKAGE * prior) / (sum(c.values()) + SHRINKAGE) for key, c in table.items()
            })
    return dict(protocol=PROTOCOL, training_start=start, training_end=end, fitted_at=int(now),
                models=models, ready_groups=sum(m["ready"] for m in models.values()))


def model_key(labels_on, excluded, lead):
    return f"{int(labels_on)}:{excluded}:{lead}"


def digest(model):
    return hashlib.sha256(json.dumps(model, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def shadow(store, model):
    now = time.time()
    issue = int(now) // SLOT * SLOT
    if (model["protocol"] != PROTOCOL or model["fitted_at"] > issue or model["training_end"] > issue
            or issue < model.get("evaluation_start", model["fitted_at"])):
        raise ValueError("The frozen model must predate the forecast issue")
    run = digest(model)
    product = "municipal-v1-" + run
    prior = store.get_issue(product, issue)
    if prior is not None:
        return prior
    values = signals(store, issue)
    rows = []
    for site in geography():
        for mode in ("all", "outage", "unseen"):
            excluded = site if mode == "unseen" else "network"
            hidden = None if mode == "all" else site
            for flag in (False, True):
                for donors in (False, True):
                    key = feature_key(values, site, hidden, donors)
                    for lead in LEADS:
                        group = model["models"].get(model_key(flag, excluded, lead))
                        available = group is not None and group["ready"]
                        probability = (group["probabilities"].get(key, group["prior"])
                                       if available and key is not None else None)
                        rows.append([site, mode, int(flag), int(donors), lead, probability])
    issued = int(time.time())
    if issued >= issue + SLOT:
        raise TimeoutError("Shadow issue expired before publication")
    return store.save_issue(product, issue, dict(issue_time=issue, published_at=issued, run=run,
                                                eligible_gauges=sorted(values), rows=rows))


def champion(store, issue):
    saved = store.get_issue("production_coast", issue)
    if saved is None:
        return {}
    if saved["issue_time"] != issue or saved["station"] != "coast" or saved["model"] != "coast_learned_eight_group_blend":
        raise ValueError("Unexpected archived Coast champion identity")
    received = saved["archived_at"]
    if type(received) not in (int, float) or not math.isfinite(received) or received < issue:
        raise ValueError("Invalid live forecast capture timestamp")
    return {r["lead_minutes"]: r["wet_probability"] for r in saved["leads"]
            if r["lead_minutes"] in LEADS and received < issue + (r["lead_minutes"]-5)*60}



def average(total, count):
    return total / count if count else None


def day_interval(blocks):
    if len(blocks) < 7 or sum(wet > 0 for _, _, wet in blocks.values()) < MIN_WET_DAYS:
        return None
    rng = random.Random(50)
    days = sorted(blocks)
    draws = []
    for _ in range(1000):
        sample = [blocks[rng.choice(days)] for _ in days]
        draws.append(sum(a for a, _, _ in sample) / sum(n for _, n, _ in sample))
    draws.sort()
    return [draws[24], draws[974]]


def score(store, model, start, end, now):
    first_slot = model.get("evaluation_start", model["fitted_at"])
    if start >= end or start % SLOT or end % SLOT or start < first_slot or end > now:
        raise ValueError("Scoring requires a completed post-fit UTC issue range")
    if model["protocol"] != PROTOCOL:
        raise ValueError("Unsupported protocol")
    run = digest(model)
    product = "municipal-v1-" + run
    labels = Labels(store, now)
    cells, days, bins = defaultdict(Counter), defaultdict(dict), defaultdict(lambda: defaultdict(Counter))
    comparisons = defaultdict(dict)
    slots = saved_slots = 0
    for issue in range(start, end, SLOT):
        slots += 1
        packet = store.get_issue(product, issue)
        if packet is not None and not (packet["issue_time"] == issue and packet["run"] == run and
                                       issue <= packet["published_at"] < issue + SLOT):
            raise ValueError("Invalid prospective prediction receipt")
        saved_slots += int(packet is not None)
        predictions = {} if packet is None else {tuple(row[:-1]): row[-1] for row in packet["rows"]}
        coast = champion(store, issue)
        for lead in LEADS:
            for site in geography():
                y = labels.at(site, issue, lead)
                for mode in ("all", "outage", "unseen"):
                    probs = {(f,d): predictions.get((site,mode,f,d,lead)) for f in (0,1) for d in (0,1)}
                    common = all(p is not None for p in probs.values())
                    if common and y is not None:
                        for role, other in (("inference", (0,1)), ("labels", (1,0)), ("both", (1,1))):
                            delta = (y - probs[0,0])**2 - (y - probs[other])**2
                            target_id = TARGET if site == COAST else "auxiliary_10m"
                            block = comparisons[(target_id, mode, role)].setdefault(issue//DAY, [0., 0, 0])
                            block[0] += delta
                            block[1] += 1
                            block[2] += y
                    for (flag, donors), p in probs.items():
                        name = f"{site}/{mode}/labels{flag}/inputs{donors}/{lead}"
                        cell = cells[name]
                        cell["predicted"] += int(p is not None)
                        if y is None:
                            continue
                        cell["labels"] += 1
                        base = coast.get(lead) if site == COAST and mode == "all" else None
                        if base is not None:
                            cell["champion_scored"] += 1
                            cell["champion_loss"] += (y-base)**2
                        served = p if p is not None else base
                        if served is not None:
                            cell["policy_scored"] += 1
                            cell["policy_loss"] += (y-served)**2
                        if p is None:
                            continue
                        loss = (y-p)**2
                        cell["scored"] += 1
                        cell["wet"] += y
                        cell["loss"] += loss
                        cell["wet_loss"] += y*loss
                        bucket = bins[name][min(int(p*5), 4)]
                        bucket["n"] += 1
                        bucket["p"] += p
                        bucket["y"] += y
                        if common:
                            cell["common"] += 1
                            cell["common_loss"] += loss
                        if base is not None:
                            delta = (y-base)**2 - loss
                            cell["paired"] += 1
                            cell["paired_gain"] += delta
                            day = days[name].setdefault(issue//DAY, [0., 0, 0])
                            day[0] += delta
                            day[1] += 1
                            day[2] += y
    report = {}
    for name, c in cells.items():
        report[name] = dict(
            scheduled=slots, predicted=c["predicted"], label_available=c["labels"], scored=c["scored"], wet=c["wet"],
            coverage=average(c["predicted"], slots), brier=average(c["loss"], c["scored"]),
            wet_brier=average(c["wet_loss"], c["wet"]), dry_brier=average(c["loss"]-c["wet_loss"], c["scored"]-c["wet"]),
            four_arm_common=c["common"], four_arm_common_brier=average(c["common_loss"], c["common"]),
            champion_scored=c["champion_scored"], champion_brier=average(c["champion_loss"], c["champion_scored"]),
            champion_paired=c["paired"], paired_brier_improvement=average(c["paired_gain"], c["paired"]),
            paired_improvement_95pct_utc_day_bootstrap=day_interval(days[name]),
            policy_scored=c["policy_scored"], policy_brier=average(c["policy_loss"], c["policy_scored"]),
            calibration=[dict(bin_low=b/5, n=v["n"], forecast=v["p"]/v["n"], observed=v["y"]/v["n"])
                         for b, v in sorted(bins[name].items())])
    paired = {}
    for (target_id, mode, role), blocks in comparisons.items():
        n = sum(day[1] for day in blocks.values())
        paired.setdefault(target_id, {})[mode + "/" + role] = dict(paired=n, wet=sum(day[2] for day in blocks.values()), days=len(blocks),
                                         pooled_improvement=sum(day[0] for day in blocks.values()) / n,
                                         improvement_95pct_utc_day_bootstrap=day_interval(blocks))
    return dict(coast_target_id=TARGET, protocol=PROTOCOL, run=run, start=start, end=end, as_of=int(now), common_case_role_gains=paired,
                scheduled_slots=slots, archived_shadow_slots=saved_slots, by_station_mode_roles_lead=report)


def stamp(value):
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            raise ValueError("UTC offset is required")
        return int(dt.timestamp())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use an ISO-8601 instant with timezone") from exc


def freeze_file(path, result):
    # A hard link publishes only a complete frozen artifact and refuses to replace a fitted run.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(result, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    for cmd in ("fit", "daily-fit", "shadow", "score"):
        sub = commands.add_parser(cmd)
        sub.add_argument("--model", type=Path, required=True)
        if cmd != "shadow":
            sub.add_argument("--start", type=stamp, required=True)
        if cmd in ("fit", "score"):
            sub.add_argument("--end", type=stamp, required=True)
    args = parser.parse_args()
    if not (args.root / "sources.sqlite3").is_file():
        parser.error("The source collector must initialize --root first")
    store = SourceStore(args.root)
    now = time.time()
    if args.command == "status":
        issue = int(now)//SLOT*SLOT
        result = dict(issue=issue, eligible_stations=sorted(signals(store, issue)), minimum_wet_days=MIN_WET_DAYS,
                      last_eligible_label_end_before=(int(now)//DAY - 1)*DAY)
    elif args.command in ("fit", "daily-fit"):
        daily = args.command == "daily-fit"
        if daily and args.model.exists():
            existing = json.loads(args.model.read_text())
            print(json.dumps(dict(status="already_frozen", run=digest(existing))))
            return
        end = args.start + 14*DAY if daily else args.end
        if daily and now < end:
            result = dict(status="collecting", training_end=end)
        else:
            model = fit(store, args.start, end, now)
            model["fitted_at"] = math.ceil(time.time())
            if daily:
                # Give the 02 UTC fit job a full day before a fixed confirmation calendar.
                model["evaluation_start"] = ((end + 2*DAY - 1) // DAY) * DAY
            freeze_file(args.model, model)
            result = dict(status="frozen", run=digest(model), training_end=end,
                          ready_groups=model["ready_groups"], eligible_groups=len(model["models"]))
            if daily:
                result["evaluation_start"] = model["evaluation_start"]
    else:
        model = json.loads(args.model.read_text())
        if args.command == "score":
            result = score(store, model, args.start, args.end, now)
        elif now//SLOT*SLOT < max(model["fitted_at"], model.get("evaluation_start", model["fitted_at"])):
            result = dict(status="awaiting_confirmation", run=digest(model))
        else:
            saved = shadow(store, model)
            result = dict(run=saved["run"], issue=saved["issue_time"], predictions=sum(r[-1] is not None for r in saved["rows"]))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
