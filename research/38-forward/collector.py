"""Collect pre-outcome forecasts, then verify against independently received gauge minutes."""
import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time
from zoneinfo import ZoneInfo

import live_gauge
from forecast_log import render

DEFAULT = Path.home()/"Library/Application Support/WeatherRadar/forward.sqlite3"
LOCAL = ZoneInfo("Asia/Jerusalem")
END = int(datetime(2027,3,1,tzinfo=LOCAL).timestamp()/60)
GRACE = 60
DDL = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempts(slot INTEGER,at REAL,status TEXT,detail TEXT);
CREATE INDEX IF NOT EXISTS attempts_slot ON attempts(slot,status);
CREATE TABLE IF NOT EXISTS receipts(id INTEGER PRIMARY KEY,body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS gauge(minute INTEGER PRIMARY KEY,mm REAL NOT NULL CHECK(mm>=0),receipt INTEGER NOT NULL REFERENCES receipts);
CREATE TABLE IF NOT EXISTS forecasts(slot INTEGER,site TEXT,target INTEGER NOT NULL,issued REAL NOT NULL,active INTEGER NOT NULL,
 champion TEXT NOT NULL,challenger TEXT NOT NULL,features TEXT NOT NULL,receipts TEXT NOT NULL,PRIMARY KEY(slot,site),
 CHECK(site IN ('home','coast') AND slot%5=0 AND target=slot+15 AND issued>=slot*60 AND issued<(slot+1)*60));
CREATE TABLE IF NOT EXISTS outcomes(target INTEGER PRIMARY KEY,label INTEGER NOT NULL CHECK(label BETWEEN 0 AND 4),matched REAL NOT NULL,evidence TEXT NOT NULL,
 CHECK(matched>=(target+3)*60));
CREATE TABLE IF NOT EXISTS repairs(target INTEGER PRIMARY KEY,checked INTEGER NOT NULL);
"""


def connect(path):
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(DDL)
    for table in ("forecasts","outcomes","receipts","gauge"):
        for event in ("UPDATE","DELETE"):
            db.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{event} BEFORE {event} ON {table} BEGIN SELECT RAISE(ABORT,'immutable observation'); END")
    return db


def fetch_range(db,lo,hi):
    values,receipt = live_gauge.fetch(lo,hi)
    with db:
        rid = db.execute("INSERT INTO receipts(body) VALUES(?)",(json.dumps(receipt),)).lastrowid
        for minute,mm in values.items():
            old = db.execute("SELECT mm FROM gauge WHERE minute=?",(minute,)).fetchone()
            if old and old[0]!=mm:
                raise ValueError(f"Gauge revised minute {minute}; stored observations require review")
            if old is None:
                db.execute("INSERT INTO gauge VALUES(?,?,?)",(minute,mm,rid))
    return rid


def readings(db,lo,hi):
    rows = db.execute("SELECT minute,mm,receipt FROM gauge WHERE minute BETWEEN ? AND ?",(lo,hi)).fetchall()
    return {m:v for m,v,_ in rows}, sorted({r for _,_,r in rows})


def record(db,slot):
    import live_inputs
    if db.execute("SELECT 1 FROM forecasts WHERE slot=?",(slot,)).fetchone():
        return
    now = time.time()
    if not slot*60<=now<slot*60+GRACE:
        return
    values,ids = readings(db,slot-79,slot-20)
    forecast = live_inputs.predict(datetime.fromtimestamp(slot*60,UTC),live_gauge.features(values,slot))
    snapshot = Path(__file__).resolve().parents[2]
    payload = json.dumps(dict(code_snapshot=snapshot.name if (snapshot/"manifest.json").is_file() else None, gauge_receipts=ids,known_gauge_minutes=len(values),radar=forecast["radar"],lock_sha256=forecast["lock_sha256"]))
    db.execute("BEGIN IMMEDIATE")
    with db:
        issued = time.time()
        if not slot*60<=issued<slot*60+GRACE:
            raise TimeoutError("Forecast missed the one-minute publication deadline")
        for site,row in forecast["sites"].items():
            db.execute("INSERT INTO forecasts VALUES(?,?,?,?,?,?,?,?,?)",
                       (slot,site,slot+15,issued,int(row["active"]),json.dumps(row["champion"]),
                        json.dumps(row["challenger"]),json.dumps(row["features"]),payload))
        if len(forecast["sites"])!=2:
            raise ValueError("Incomplete paired forecast")
        db.execute("INSERT INTO attempts VALUES(?,?,?,?)",(slot,issued,"issued","both sites"))


def match(db,now):
    pending = db.execute("""SELECT DISTINCT target FROM forecasts WHERE target<=?
        AND target NOT IN (SELECT target FROM outcomes)""",(now-3,)).fetchall()
    with db:
        for (target,) in pending:
            values,ids = readings(db,target-2,target+2)
            label = live_gauge.label(values,target)
            if label is not None:
                db.execute("INSERT INTO outcomes VALUES(?,?,?,?)",(target,label,time.time(),json.dumps(dict(mm=values,receipts=ids))))


def event(db,slot,status,detail):
    with db:
        db.execute("INSERT INTO attempts VALUES(?,?,?,?)",(slot,time.time(),status,str(detail)))
    if status.endswith("error"):
        print(f"{datetime.now(LOCAL).isoformat()} {status} {detail}",flush=True)


def run_tick(db):
    now = int(time.time()//60)
    slot = now-now%5
    if now>END+7*1440:
        return
    ready = db.execute("SELECT 1 FROM attempts WHERE slot=? AND status='gauge_polled'",(slot,)).fetchone()
    if not ready:
        try:
            fetch_range(db,now-180,now-1)
            event(db,slot,"gauge_polled","trailing three hours")
        except (subprocess.SubprocessError,OSError) as error:
            event(db,slot,"gauge_error",error)
    if slot<END and time.time()<slot*60+GRACE and not db.execute(
        "SELECT 1 FROM forecasts WHERE slot=?",(slot,)).fetchone():
        import live_inputs
        try:
            record(db,slot)
        except (live_inputs.RadarUnavailable,TimeoutError) as error:
            event(db,slot,"radar_error",error)
    match(db,now)
    if db.execute("SELECT 1 FROM attempts WHERE slot=? AND status='maintenance'",(slot,)).fetchone():
        return
    row = db.execute("SELECT value FROM meta WHERE key='history_cursor'").fetchone()
    cursor = int(row[0]) if row else now-420
    # Revisit older minutes after IMS has had six hours to publish them.
    hi = min(cursor+1439,now-360)
    if hi>=cursor:
        fetch_range(db,cursor,hi)
        with db:
            db.execute("INSERT OR REPLACE INTO meta VALUES('history_cursor',?)",(str(hi+1),))
    pending = db.execute("""SELECT DISTINCT f.target FROM forecasts f LEFT JOIN outcomes o USING(target)
      LEFT JOIN repairs r USING(target) WHERE o.target IS NULL AND f.target<?
      AND (r.checked IS NULL OR r.checked<?) ORDER BY COALESCE(r.checked,0),f.target LIMIT 1""",(now-180,now-1440)).fetchone()
    if pending:
        first = pending[0]
        fetch_range(db,first-2,min(first+1437,now-3))
        with db:
            db.execute("""INSERT OR REPLACE INTO repairs SELECT DISTINCT target,? FROM forecasts
                WHERE target BETWEEN ? AND ? AND target NOT IN (SELECT target FROM outcomes)""",
                (now,first,min(first+1435,now-5)))
    match(db,now)
    event(db,slot,"maintenance","gauge reconciliation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,default=DEFAULT)
    args = parser.parse_args()
    os.umask(0o077)
    with connect(args.db) as db:
        run_tick(db)
        render(db,args.db.with_name('home-forecasts.txt'),int(time.time()//60))


if __name__=="__main__":
    main()
