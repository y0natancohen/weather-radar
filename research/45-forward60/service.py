"""Issue and verify separate prospective forecasts; no historical forecast insertion."""
import argparse
import os
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import ledger

APP = Path.home() / "Library/Application Support/WeatherRadarPeak"
DB = APP / "forward.sqlite3"
ZONE = ZoneInfo("Asia/Jerusalem")
START = int(datetime(2026,12,9,tzinfo=ZONE).timestamp())
END = int(datetime(2027,3,1,tzinfo=ZONE).timestamp())


def next_batch(db, pending, channel, now):
    db.execute("CREATE TABLE IF NOT EXISTS verification_checks(channel TEXT, target INTEGER, checked INTEGER, PRIMARY KEY(channel,target))")
    checked = dict(db.execute("SELECT target, checked FROM verification_checks WHERE channel=?", (channel,)))
    delay = 360 if channel=="gauge" else 600
    ready = [t for t in pending if t+delay <= now and
             now-checked.get(t,0) >= (300 if now-t<3*3600 else 6*3600)]
    if not ready:
        return []
    first=min(ready,key=lambda t:(checked.get(t,0),t))
    # Bound each API window; other older targets rotate to the front on later passes.
    selected=sorted(t for t in ready if first<=t<=first+3600)[:12 if channel=="gauge" else 4]
    with db:
        db.executemany("INSERT OR REPLACE INTO verification_checks VALUES(?,?,?)",[(channel,t,now) for t in selected])
    return selected


def tick(db,action):
    now=int(time.time())
    if action=="issue":
        slot=now//300*300
        if slot>=END or now-slot>=60 or ledger.issued(db,slot):
            return
        import acquire
        payload=acquire.predict(datetime.fromtimestamp(slot,UTC))
        ledger.record(db,slot,payload)
        print("Recorded issue",datetime.fromtimestamp(slot,UTC).isoformat(),flush=True)
    else:
        import acquire
        for name,pending,fetch,settle in (
            ("gauge",ledger.pending,acquire.observations,ledger.settle),
            ("echo",ledger.pending_echo,acquire.echo_observations,ledger.settle_echo)):
            targets=next_batch(db,pending(db),name,now)
            if targets:
                for t,(actual,receipt) in fetch(targets).items():
                    settle(db,t,actual,receipt)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["issue","verify","status"])
    parser.add_argument("--db",type=Path,default=DB)
    args=parser.parse_args()
    os.umask(0o077)
    args.db.parent.mkdir(parents=True,exist_ok=True)
    with closing(ledger.connect(args.db)) as db:
        if args.action=="status":
            import json
            print(json.dumps({"warmup":ledger.summary(db,end=START),
                              "prospective":ledger.summary(db,start=START,end=END)},indent=2))
        else:
            tick(db,args.action)


if __name__=="__main__":
    main()
