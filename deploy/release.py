"""Run from an installed copy on the trusted release Mac."""

from __future__ import annotations

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "state.json"
REPO = "y0natancohen/weather-radar"
REMOTE = f"https://github.com/{REPO}.git"
SSH = ("jetson", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10")
PAYLOAD = ("collect_radar.py", "evaluate.py", "pyproject.toml", "rain.py", "research", "serving", "uv.lock")
# A new input schema, policy, schedule or container requires a coordinated migration.
MIGRATIONS = ("pyproject.toml", "uv.lock", "serving/Dockerfile.grid", "serving/champion.json",
              "serving/predictor.py", "serving/public/publish.py",
              "serving/thresholds.json", "serving/public/wrangler.jsonc", "serving/*.cron",
              "serving/public/*.cron", "serving/public/*.mjs", "serving/reminders.py")


def run(*args, cwd=ROOT, data=None, timeout=180):
    return subprocess.run(args, cwd=cwd, input=data, check=True, stdout=subprocess.PIPE,
                          timeout=timeout).stdout


def github(endpoint):
    return json.loads(run("gh", "api", f"repos/{REPO}/{endpoint}", timeout=30))


def head():
    revision = github("commits/main")["sha"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Invalid main revision")
    return revision


def verified(revision):
    runs = github(f"actions/workflows/verify.yml/runs?branch=main&event=push&head_sha={revision}")
    if not runs["workflow_runs"]:
        return False
    latest = max(runs["workflow_runs"], key=lambda r: r["id"])
    if (latest["head_sha"] != revision or latest["event"] != "push" or latest["head_branch"] != "main"
            or latest["status"] != "completed" or latest["conclusion"] != "success"):
        return False
    return any(pr["merged_at"] and pr["merge_commit_sha"] == revision and pr["base"]["ref"] == "main"
               for pr in github(f"commits/{revision}/pulls"))


def save(state):
    temp = STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(state) + "\n")
    temp.replace(STATE)


def identity():
    expected = (ROOT / "hostname").read_text().strip()
    if not expected or run(*SSH, "hostname").decode().strip() != expected:
        raise RuntimeError("Unexpected Jetson identity")


def device(action, active, revision):
    return json.loads(run(*SSH, f"python3 - {action} {active} {revision}",
                          data=(ROOT / "jetson.py").read_bytes()))


def stage(active, revision, directory):
    repo = ROOT / "repo.git"
    if not repo.exists():
        run("git", "init", "--bare", repo)
    git = ("git", "--git-dir", repo)
    run(*git, "fetch", "--depth=1", "--no-tags", REMOTE, active, revision, timeout=600)
    if run(*git, "diff", "--name-only", active, revision, "--", *MIGRATIONS):
        raise RuntimeError("Release requires the migration procedure")
    package = directory / "release.tgz"
    run(*git, "archive", "--format=tar.gz", "-o", package, revision, *PAYLOAD)
    with tarfile.open(package) as archive:
        archive.extractall(directory, filter="data")
    target = f".local/share/weather-radar/releases/{revision}"
    # The final name exists only after successful extraction. Retry an interrupted upload.
    run(*SSH, f"""set -eu
umask 077
if test -d {target}; then cat >/dev/null; exit 0; fi
stage=$(mktemp -d {target}.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
tar -xzf - -C "$stage"
mv -T "$stage" {target}""", data=package.read_bytes(), timeout=600)
    return directory / "serving/public"


def cloud(public, *args):
    return run("bunx", "wrangler@4.173.1", *args, cwd=public, timeout=300)


def worker(public):
    rows = json.loads(cloud(public, "deployments", "list", "--json"))
    latest = max(rows, key=lambda row: datetime.fromisoformat(row["created_on"]))
    [version] = latest["versions"]
    if version["percentage"] != 100:
        raise RuntimeError("Expected one active Worker")
    return version["version_id"], latest["annotations"]["workers/message"]


def check(private, *, baseline=False):
    origin = (Path.home() / ".config/weather-radar/owner/origin").read_text().strip().rstrip("/")
    request = Request(origin + "/api/forecast?version=2", data=b'{"place":"home"}',
                      headers={"Content-Type": "application/json", "User-Agent": "Rain-Release/1"})
    with urlopen(request, timeout=20) as response:
        public = json.load(response)
    if (public["model"] != private["model"] or public["grid"]["status"] not in ("fresh", "delayed")
            or [r["lead_minutes"] for r in public["grid"]["forecasts"]] != [0, 15, 30, 60]):
        raise RuntimeError("Public forecast unavailable or mismatched")
    issued = datetime.fromisoformat(public["grid"]["issued_at"])
    if (not baseline and public["grid"]["status"] == "delayed"
            and issued >= datetime.fromisoformat(private["grid"]["issued_at"])):
        raise RuntimeError("Current public forecast is delayed")
    return issued


def scheduled(active, revision, first):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        time.sleep(30)
        private = device("probe", active, revision)
        issued = datetime.fromisoformat(private["grid"]["issued_at"])
        if private["uploaded"] and issued > first and check(private) == issued:
            return issued.isoformat()
    raise TimeoutError("No matching scheduled publication in 15 minutes")


def restore(state, public):
    pending = state["pending"]
    version, message = worker(public)
    if version != state["worker"]:
        if message != "main " + pending:
            raise RuntimeError("Worker changed outside deployment")
        cloud(public, "rollback", state["worker"], "--yes", "--message", "restore " + state["active"])
    device("restore", state["active"], pending)
    if worker(public)[0] != state["worker"]:
        raise RuntimeError("Worker rollback failed")
    save({"active": state["active"], "worker": state["worker"], "failed": pending})


def release(state, revision, public):
    active = state["active"]
    if worker(public)[0] != state["worker"]:
        raise RuntimeError("Worker changed outside deployment")
    initial = device("prepare", active, revision)
    if (not initial["uploaded"] or initial["grid"]["status"] != "fresh"
            or check(initial) != datetime.fromisoformat(initial["grid"]["issued_at"])):
        raise RuntimeError("Wait for the current issue to reach the public reader")
    if head() != revision or not verified(revision):
        raise RuntimeError("Main changed during staging or verification was revoked")
    transaction = dict(state, pending=revision)
    save(transaction)
    try:
        cloud(public, "deploy", "--keep-vars", "--message", "main " + revision)
        version, message = worker(public)
        if message != "main " + revision or version == state["worker"]:
            raise RuntimeError("Worker revision mismatch")
        private = device("activate", active, revision)
        first = max(check(private, baseline=True), datetime.fromisoformat(private["grid"]["issued_at"]))
        issued = scheduled(active, revision, first)
        if worker(public)[0] != version:
            raise RuntimeError("Worker changed during verification")
        save({"active": revision, "worker": version, "issued": issued})
    except BaseException:
        restore(transaction, public)
        raise


def tick():
    state = json.loads(STATE.read_bytes())
    if "pending" not in state:
        revision = head()
        if revision in (state["active"], state.get("failed")):
            return
        if not verified(revision):
            print("Waiting for a merged main revision with passing push CI", revision)
            return
    identity()
    if "pending" in state:
        restore(state, ROOT)
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as path:
        public = stage(state["active"], revision, Path(path))
        release(state, revision, public)
    print("Verified scheduled production forecast", revision)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ["WRANGLER_SEND_METRICS"] = "false"
    with (ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tick()
