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
from urllib.error import URLError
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


def restart(old, new):
    pid = reader(old)
    if pid is not None:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 10
        while reader(old) is not None:
            if time.monotonic() >= deadline:
                raise TimeoutError("Previous forecast reader did not stop")
            time.sleep(0.25)
    if reader(new) is None:
        # The lock owner may briefly outlive the reader it launched.
        cmd = ["/usr/bin/flock", "-w", "5", str(MOBILE / "web.lock"), "/usr/bin/python3",
               str(ROOT / "releases" / new / "serving/mobile.py"),
               "--snapshot", str(MOBILE / "data/champion.json"), "--location", str(MOBILE / "home.json")]
        # Keep the reader outside the oneshot service's process group after the check exits.
        subprocess.check_call(["systemd-run", "--user", "--quiet"] + cmd)


def read_forecast(request, revision, starting):
    # The process exists before SQLite initialization and the loopback bind.
    deadline = time.monotonic() + 30
    while True:
        pid = reader(revision)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Forecast reader startup timed out for " + revision)
        if pid is not None:
            try:
                with urlopen(request, timeout=min(10, remaining)) as response:
                    return json.load(response)
            except URLError as error:
                if not starting or not isinstance(error.reason, ConnectionRefusedError):
                    raise
        if not starting:
            raise RuntimeError("Forecast reader unavailable for " + revision)
        time.sleep(min(0.5, remaining))


def health(revision, starting=False):
    sys.path.insert(0, str(ROOT / "releases" / revision / "serving"))
    from predictor import validate_snapshot

    snapshot = json.loads((MOBILE / "data/champion.json").read_bytes())
    validate_snapshot(snapshot)
    request = Request("http://127.0.0.1:8767/api/forecast?version=2",
                      data=b'{"latitude":32.08,"longitude":34.78}',
                      headers={"Content-Type": "application/json"})
    result = read_forecast(request, revision, starting)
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
    restart(old, new)
    health(new, starting=True)
    if reader(old) is not None:
        raise RuntimeError("Previous forecast reader still running")


if __name__ == "__main__":
    os.umask(0o077)
    operation, source, target = sys.argv[1:]
    if not all(re.fullmatch("[a-f0-9]{40}", rev) for rev in (source, target)) or source == target:
        raise ValueError("Expected two distinct Git revisions")
    with (ROOT / "public/publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        switch(operation, source, target)
