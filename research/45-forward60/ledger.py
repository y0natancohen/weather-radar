"""Append-only prospective ledger. Times are Unix seconds, slots are on five-minute boundaries."""
from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import random
import sqlite3
import sys
import time
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rain_target import TARGET, observed

LEADS = (15, 30, 60)
ARMS = ("reference", "candidate")
ECHO_ARMS = ("repeat_last_echo", "full_advection")
GRID = {f"grid_{i}_{j}" for i in (-1, 0, 1) for j in (-1, 0, 1)}
ZONE = ZoneInfo("Asia/Jerusalem")

SCHEMA = """
CREATE TABLE IF NOT EXISTS peak_issue (
  slot INTEGER PRIMARY KEY CHECK(slot%300=0),
  issued REAL NOT NULL CHECK(issued>=slot AND issued<slot+60),
  has_echo INTEGER NOT NULL CHECK(has_echo IN (0,1)),
  payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS peak_outcome (
  target INTEGER PRIMARY KEY CHECK(target%300=0),
  label INTEGER NOT NULL CHECK(label BETWEEN 0 AND 4),
  settled REAL NOT NULL CHECK(settled>=target+360),
  receipt TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS echo_outcome (
  target INTEGER PRIMARY KEY CHECK(target%300=0),
  actual TEXT NOT NULL,
  settled REAL NOT NULL CHECK(settled>=target),
  receipt TEXT NOT NULL
);
CREATE VIEW IF NOT EXISTS peak_targets AS
  SELECT slot, slot+900 AS target, 15 AS lead FROM peak_issue
  UNION ALL SELECT slot, slot+1800, 30 FROM peak_issue
  UNION ALL SELECT slot, slot+3600, 60 FROM peak_issue;
"""


def connect(path):
    """Open the independent ledger. The caller owns and closes the connection."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA recursive_triggers=ON")
    db.executescript(SCHEMA)
    for table in ("peak_issue", "peak_outcome", "echo_outcome"):
        for action in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS immutable_{table}_{action}
              BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT,'immutable trial record'); END""")
    return db


def _dump(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _receipt(value):
    if not isinstance(value, (dict, list)) or not value:
        raise ValueError("An acquisition receipt is required")
    return _dump(value)


def _slot(value):
    if type(value) is not int or value<0 or value%300:
        raise ValueError("Expected aligned Unix seconds")


def _echo_map(value):
    if not isinstance(value, dict) or set(value)!=GRID or any(type(v) is not bool for v in value.values()):
        raise ValueError("Expected all nine boolean radar grid cells")


def _probabilities(p):
    if (not isinstance(p,(list,tuple)) or len(p)!=5 or
            not all(type(v) in (float,int) and 0<=v<=1 for v in p) or
            not math.isclose(sum(p),1., rel_tol=0, abs_tol=1e-7)):
        raise ValueError("Invalid rain class distribution")


def _forecast_payload(payload):
    models = payload["models"]
    if set(models)!=set(ARMS) or not all(isinstance(v,str) and v.strip() for v in models.values()):
        raise ValueError("Expected both frozen model IDs")
    _receipt(payload["receipts"])
    if set(payload["leads"])!={str(h) for h in LEADS}:
        raise ValueError("Expected +15, +30 and +60 forecasts")
    for h in LEADS:
        row = payload["leads"][str(h)]
        if type(row["active"]) is not bool:
            raise ValueError(f"Invalid +{h} activity flag")
        for arm in ARMS:
            _probabilities(row[arm])
    if "echo60" in payload:
        if set(payload["echo60"])!=set(ECHO_ARMS):
            raise ValueError("Expected paired +60 radar methods")
        for cells in payload["echo60"].values():
            _echo_map(cells)
    if "motion60" in payload:
        if "echo60" not in payload or not isinstance(payload["motion60"],dict) or not payload["motion60"]:
            raise ValueError("Motion forecasts require the paired echo forecasts")
        for name, model in payload["motion60"].items():
            if not isinstance(name,str) or not name.strip() or name in ECHO_ARMS:
                raise ValueError("Invalid motion candidate name")
            _probabilities(model["probabilities"])
            _echo_map(model["echo"])
    return _dump(payload)


def _clock(now):
    stamp = time.time() if now is None else float(now)
    if not math.isfinite(stamp):
        raise ValueError("Invalid ledger clock")
    return stamp


def issued(db, slot):
    _slot(slot)
    return db.execute("SELECT 1 FROM peak_issue WHERE slot=?", (slot,)).fetchone() is not None


def record(db, slot, payload, now=None):
    """Commit an entire paired issue once. An existing slot always keeps its first record."""
    _slot(slot)
    body = _forecast_payload(payload)
    with db:
        db.execute("BEGIN IMMEDIATE")
        if issued(db, slot):
            return False
        # Acquire the write lock before sampling the clock; a blocked writer can miss the deadline.
        stamp = _clock(now)
        if not slot<=stamp<slot+60:
            raise TimeoutError("Issue outside its one-minute publication window")
        db.execute("INSERT INTO peak_issue VALUES(?,?,?,?)", (slot, stamp, int("echo60" in payload), body))
    return True


def pending(db):
    """All unmatched peak targets, including future targets. A verifier filters by time."""
    return [t for t, in db.execute("""SELECT DISTINCT t.target FROM peak_targets t
        LEFT JOIN peak_outcome o ON o.target=t.target WHERE o.target IS NULL ORDER BY t.target""")]


def pending_echo(db):
    return [t for t, in db.execute("""SELECT i.slot+3600 FROM peak_issue i
        LEFT JOIN echo_outcome o ON o.target=i.slot+3600 WHERE i.has_echo=1 AND o.target IS NULL ORDER BY i.slot""")]


def _settle(db, target, value, receipt, now, echo):
    _slot(target)
    body = _receipt(receipt)
    table, column = ("echo_outcome", "actual") if echo else ("peak_outcome", "label")
    with db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute(f"SELECT {column} FROM {table} WHERE target=?", (target,)).fetchone()
        if previous:
            if previous[0]!=value:
                raise ValueError("Verification conflicts with the stored outcome")
            return False
        if echo:
            known = db.execute("SELECT 1 FROM peak_issue WHERE slot=? AND has_echo=1",(target-3600,)).fetchone()
        else:
            known = db.execute("SELECT 1 FROM peak_targets WHERE target=? LIMIT 1",(target,)).fetchone()
        if known is None:
            raise ValueError("Outcome has no corresponding forecast")
        stamp = _clock(now)
        if stamp<target+(0 if echo else 360):
            raise ValueError("Verification window has not finished")
        db.execute(f"INSERT INTO {table} VALUES(?,?,?,?)", (target,value,stamp,body))
    return True


def settle(db, target, label, receipt, now=None):
    if type(label) is not int or not 0<=label<=4:
        raise ValueError("Invalid rainfall class")
    return _settle(db, target, label, receipt, now, False)


def settle_echo(db, target, actual_echo_map, receipt, now=None):
    _echo_map(actual_echo_map)
    return _settle(db, target, _dump(actual_echo_map), receipt, now, True)


def _rps(prob, label):
    return sum((sum(prob[:i+1])-int(label<=i))**2 for i in range(4))/4


def _day_interval(blocks):
    # One paired draw per local target date preserves overlapping issues within the day.
    if len(blocks)<3:
        return None
    rng = random.Random(45)
    draws = []
    for _ in range(2000):
        sampled = rng.choices(blocks,k=len(blocks))
        draws.append(sum(block[0] for block in sampled)/sum(block[1] for block in sampled))
    draws.sort()
    return [draws[49],draws[1949]]


def _lead_summary(rows):
    active = [(day,y,row) for day,y,row in rows if y is not None and row["active"]]
    errors = {a:[_rps(row[a],y) for _,y,row in active] for a in ARMS}
    count = len(active)
    daily = defaultdict(lambda:[0.,0])
    for (day,_,_),a,b in zip(active, errors["reference"], errors["candidate"]):
        daily[day][0] += b-a
        daily[day][1] += 1
    means = {a:sum(e)/count if count else None for a,e in errors.items()}
    return dict(issued=len(rows), matched=sum(y is not None for _,y,_ in rows), active=count,
                active_wet=sum(y>0 for _,y,_ in active), days=len(daily), active_rps=means,
                delta_rps=means["candidate"]-means["reference"] if count else None,
                paired_day_delta_ci95=_day_interval(list(daily.values())))


def _counts():
    return dict(hits=0, misses=0, false_alarms=0, correct_dry=0)


def _new_echo_counts(arms):
    return dict(matched=0, pending=0, total={a:_counts() for a in arms},
                by_cell={key:{a:_counts() for a in arms} for key in sorted(GRID)})


def _score_echo(panel, predicted, actual):
    if actual is None:
        panel["pending"] += 1
        return
    panel["matched"] += 1
    for arm, calls in predicted.items():
        for key,expected in actual.items():
            called = calls[key]
            if expected:
                result = "hits" if called else "misses"
            else:
                result = "false_alarms" if called else "correct_dry"
            panel["by_cell"][key][arm][result] += 1
            panel["total"][arm][result] += 1


def _echo_summary(db, start, end):
    base = _new_echo_counts(ECHO_ARMS)
    motion = {}
    for body, truth in db.execute("""SELECT i.payload,o.actual FROM peak_issue i LEFT JOIN echo_outcome o
      ON o.target=i.slot+3600 WHERE i.has_echo=1 AND i.slot>=? AND i.slot<?""",(start,end)):
        payload = json.loads(body)
        actual = json.loads(truth) if truth is not None else None
        _score_echo(base,payload["echo60"],actual)
        for name,candidate in payload.get("motion60",{}).items():
            arms = {"repeat_last_echo":payload["echo60"]["repeat_last_echo"], name:candidate["echo"]}
            if name not in motion:
                motion[name] = _new_echo_counts(arms)
            _score_echo(motion[name],arms,actual)
    for panel in (base,*motion.values()):
        for site in (panel["total"],*panel["by_cell"].values()):
            for counts in site.values():
                denom = counts["hits"] + counts["misses"] + counts["false_alarms"]
                counts["csi"] = counts["hits"]/denom if denom else None
    base["motion60"] = motion
    return base


def summary(db, start=None, end=None):
    """Score issues whose aligned issue slot falls in the UTC seconds interval [start,end)."""
    start = 0 if start is None else start
    end = 2**63-1 if end is None else end
    if start>=end:
        raise ValueError("Summary end must follow start")
    groups = defaultdict(lambda:defaultdict(list))
    motion = defaultdict(lambda:defaultdict(list))
    with db:
        db.execute("BEGIN")
        matched_targets, unmatched_targets = set(), set()
        rows = db.execute("""SELECT i.payload,t.lead,t.target,o.receipt FROM peak_targets t
          JOIN peak_issue i ON i.slot=t.slot LEFT JOIN peak_outcome o ON o.target=t.target
          WHERE i.slot>=? AND i.slot<? ORDER BY t.slot,t.lead""",(start,end))
        for body,h,target,receipt in rows:
            y = None
            if receipt is not None:
                evidence = json.loads(receipt)
                readings = dict(enumerate(evidence["mm"], evidence["first_minute"]))
                y = observed(readings, target//60)
                if y is None:
                    raise ValueError("Incomplete gauge receipt")
            (unmatched_targets if y is None else matched_targets).add(target)
            payload = json.loads(body)
            key = tuple(payload["models"][a] for a in ARMS)
            day = datetime.fromtimestamp(target,ZONE).date()
            lead = payload["leads"][str(h)]
            groups[key][h].append((day,y,lead))
            if h==60:
                for name,model in payload.get("motion60",{}).items():
                    pair = dict(reference=lead["reference"],candidate=model["probabilities"],active=lead["active"])
                    motion[key][name].append((day,y,pair))
        comparisons = [dict(models=dict(zip(ARMS,k)),
                            leads={str(h):_lead_summary(l[h]) for h in LEADS},
                            motion60={name:_lead_summary(rows) for name,rows in motion[k].items()})
                       for k,l in groups.items()]
        return dict(target_id=TARGET, issues=sum(len(l[LEADS[0]]) for l in groups.values()),
                    pending_targets=len(unmatched_targets), settled_targets=len(matched_targets),
                    comparisons=comparisons, echo60=_echo_summary(db,start,end))
