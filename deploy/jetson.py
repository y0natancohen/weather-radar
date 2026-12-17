"""Switch the forecast jobs on a provisioned Jetson. Runs under Python 3.6."""

import fcntl
import json
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path.home() / ".local/share/weather-radar"
MOBILE = ROOT.parent / "weather-radar-mobile"
JOBS = ("mobile", "grid", "coast-client", "sources", "receipt-capture", "public")
PREFIX = "$HOME/.local/share/weather-radar/releases/"


def schedule(text, old, new):
    lines = text.splitlines()
    for job in JOBS:
        tag = "logger -t weather-radar-" + job
        [index] = [i for i, line in enumerate(lines) if line.rstrip("'").endswith(tag)]
        line = lines[index]
        if line.count(PREFIX + old) != 1 or not re.search(re.escape(PREFIX + old) + "[/:]", line):
            raise ValueError("Unexpected production revision for " + job)
        lines[index] = line.replace(PREFIX + old, PREFIX + new)
    return "\n".join(lines) + "\n"


def reader(revision):
    path = ROOT / "releases" / revision / "serving/mobile.py"
    pattern = "^/usr/bin/python3 " + re.escape(str(path)) + " "
    result = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", pattern], stdout=subprocess.PIPE)
    if result.returncode == 1:
        return None
    result.check_returncode()
    [pid] = result.stdout.split()
    return int(pid)


def restart(old, new, record):
    pid = reader(old)
    if pid is not None:
        os.kill(pid, signal.SIGTERM)
        time.sleep(1)
    if reader(new) is None:
        cmd = ["/usr/bin/flock", "-n", str(MOBILE / "web.lock"), "/usr/bin/python3",
               str(ROOT / "releases" / new / "serving/mobile.py"),
               "--snapshot", str(MOBILE / "data/champion.json"), "--location", str(MOBILE / "home.json")]
        with (record / "reader.log").open("ab") as log:
            subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                             start_new_session=True, close_fds=True)
        time.sleep(2)
    if reader(new) is None or reader(old) is not None:
        raise RuntimeError("Forecast reader did not switch")


def health(revision):
    sys.path.insert(0, str(ROOT / "releases" / revision / "serving"))
    from predictor import validate_snapshot

    snapshot = json.loads((MOBILE / "data/champion.json").read_bytes())
    validate_snapshot(snapshot)
    request = Request("http://127.0.0.1:8767/api/forecast?version=2",
                      data=b'{"latitude":32.08,"longitude":34.78}',
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        result = json.load(response)
    if result["model"] != snapshot["model"] or reader(revision) is None:
        raise RuntimeError("Private reader mismatch")
    sys.path.insert(0, str(ROOT / "releases" / revision / "serving/public"))
    from publish import project

    receipt = json.loads((ROOT / "public/champion.receipt").read_bytes())
    body = json.dumps(project(snapshot), allow_nan=False, separators=(",", ":")).encode()
    result["uploaded"] = (receipt["issue"] == snapshot["issue_time"]
                          and receipt["digest"] == hashlib.sha256(body).hexdigest())
    print(json.dumps(result))


def switch(action, old, new):
    record = ROOT / "release-records" / new
    record.mkdir(mode=0o700, exist_ok=True)
    before = record / "crontab.before"
    after = record / "crontab.after"
    current = subprocess.check_output(["crontab", "-l"]).decode()
    if action == "probe":
        if current != after.read_text():
            raise RuntimeError("Forecast schedule drift")
        health(new)
        return
    if action == "prepare":
        updated = schedule(current, old, new)
        health(old)
        before.write_text(current)
        after.write_text(updated)
        return
    if action == "restore":
        old, new = new, old
        before, after = after, before
    elif action != "activate":
        raise ValueError("Unknown operation")
    if current == before.read_text():
        subprocess.run(["crontab", "-"], input=after.read_bytes(), check=True)
    elif current != after.read_text():
        raise RuntimeError("Schedule changed outside deployment")
    restart(old, new, record)
    health(new)


if __name__ == "__main__":
    os.umask(0o077)
    operation, source, target = sys.argv[1:]
    if not all(re.fullmatch("[a-f0-9]{40}", rev) for rev in (source, target)) or source == target:
        raise ValueError("Expected two distinct Git revisions")
    with (ROOT / "public/publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        switch(operation, source, target)
