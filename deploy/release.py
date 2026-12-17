"""Poll verified main from the Jetson. Runs on the system Python 3.6."""

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import jetson

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "state.json"
REPO = "y0natancohen/weather-radar"
REMOTE = f"https://github.com/{REPO}.git"
CREDENTIALS = ROOT / "cloudflare.env"
WORKER_INPUTS = ("serving/public", "serving/*.js", "serving/*.css", "serving/*.html",
                 "serving/*.webmanifest", "serving/*.png", "serving/*.json",
                 ":(exclude)serving/public/*.test.ts", ":(exclude)serving/public/test_*.py",
                 ":(exclude)serving/public/asset_routing_test.py", ":(exclude)serving/location.test.js")
PAYLOAD = ("collect_radar.py", "evaluate.py", "pyproject.toml", "rain.py", "research", "serving", "uv.lock")
# A new input schema, policy, schedule or container requires a coordinated migration.
MIGRATIONS = ("pyproject.toml", "uv.lock", "serving/Dockerfile.grid", "serving/champion.json",
              "serving/predictor.py", "serving/public/publish.py",
              "serving/thresholds.json", "serving/public/wrangler.jsonc", "serving/*.cron",
              "serving/public/*.cron", "serving/public/*.mjs", "serving/reminders.py")


def run(*args, cwd=ROOT, data=None, timeout=180):
    return subprocess.run(list(map(str, args)), cwd=str(cwd), input=data, check=True, stdout=subprocess.PIPE,
                          timeout=timeout).stdout


def github(endpoint):
    request = Request("https://api.github.com/repos/{}/{}".format(REPO, endpoint),
                      headers={"User-Agent": "Rain-Release/1", "Accept": "application/vnd.github+json"})
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as exc:
        if exc.code in (403, 429):
            retry = int(exc.headers.get("Retry-After", "60"))
            reset = int(exc.headers["X-RateLimit-Reset"]) if exc.headers.get("X-RateLimit-Remaining") == "0" else 0
            write_atomic(ROOT / "retry-at", str(max(int(time.time()) + retry, reset)))
        raise


def head():
    # Git ref discovery keeps idle polling outside the unauthenticated REST budget.
    revision, ref = run("git", "ls-remote", "--exit-code", REMOTE, "refs/heads/main",
                        timeout=30).decode().split()
    if ref != "refs/heads/main" or not re.fullmatch("[0-9a-f]{40}", revision):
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


def write_atomic(path, text):
    temp = path.with_suffix(".tmp")
    temp.write_text(text)
    temp.replace(path)


def save(state):
    write_atomic(STATE, json.dumps(state) + "\n")


def device(action, active, revision):
    # Separate processes keep each revision's predictor and publisher imports isolated.
    return json.loads(run(sys.executable, ROOT / "jetson.py", action, active, revision))


def stage(active, revision):
    repo = ROOT / "repo.git"
    if not repo.exists():
        run("git", "init", "--bare", repo)
    git = ("git", "--git-dir", repo)
    run(*git, "fetch", "--depth=1", "--no-tags", REMOTE, active, revision, timeout=600)
    if run(*git, "diff", "--name-only", active, revision, "--", *MIGRATIONS):
        raise RuntimeError("Release requires the migration procedure")
    changed = bool(run(*git, "diff", "--name-only", active, revision, "--", *WORKER_INPUTS))
    releases = jetson.ROOT / "releases"
    target = releases / revision
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=str(releases)) as directory:
            package = Path(directory) / "release.tar"
            app = Path(directory) / "app"
            app.mkdir()
            run(*git, "archive", "-o", package, revision, *PAYLOAD)
            run("tar", "-xf", package, "-C", app)
            app.rename(target)
    return target / "serving/public" if changed else None


def cloud(public, *args):
    cache = ROOT / "npm-cache"
    cache.mkdir(mode=0o700, exist_ok=True)
    if not CREDENTIALS.is_file():
        raise FileNotFoundError("Worker or asset changes require a private cloudflare.env")
    if CREDENTIALS.stat().st_mode & 0o077:
        raise PermissionError("Cloudflare credentials must be private")
    # Wrangler prepares assets in place. Keep the live release immutable.
    with tempfile.TemporaryDirectory(dir=str(ROOT)) as directory:
        serving = str(Path(directory) / "serving")
        shutil.copytree(str(public.parent), serving)
        return run("docker", "run", "--rm", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                   "--user", "{}:{}".format(os.getuid(), os.getgid()), "--env-file", CREDENTIALS,
                   "-e", "HOME=/tmp", "-e", "WRANGLER_SEND_METRICS=false", "-e", "CI=true",
                   "-v", str(cache) + ":/tmp/.npm",
                   "-v", serving + ":/app/serving", "-w", "/app/serving/public",
                   "node:22", "npx", "--yes", "--prefer-offline", "wrangler@4.173.1", *args, timeout=300)


def worker(public):
    rows = json.loads(cloud(public, "deployments", "list", "--json"))
    latest = max(rows, key=lambda row: timestamp(row["created_on"]))
    [version] = latest["versions"]
    if version["percentage"] != 100:
        raise RuntimeError("Expected one active Worker")
    return version["version_id"], latest["annotations"]["workers/message"]


def timestamp(value):
    # The Worker emits UTC with milliseconds. The private reader uses whole seconds.
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z", value):
        raise ValueError("Expected a UTC timestamp")
    pattern = "%Y-%m-%dT%H:%M:%S.%fZ" if "." in value else "%Y-%m-%dT%H:%M:%SZ"
    return datetime.strptime(value, pattern)


def check(private, *, baseline=False):
    origin = (jetson.ROOT / "public/origin").read_text().strip().rstrip("/")
    request = Request(origin + "/api/forecast?version=2", data=b'{"place":"home"}',
                      headers={"Content-Type": "application/json", "User-Agent": "Rain-Release/1"})
    with urlopen(request, timeout=20) as response:
        public = json.load(response)
    if (public["model"] != private["model"] or public["grid"]["status"] not in ("fresh", "delayed")
            or [r["lead_minutes"] for r in public["grid"]["forecasts"]] != [0, 15, 30, 60]):
        raise RuntimeError("Public forecast unavailable or mismatched")
    issued = timestamp(public["grid"]["issued_at"])
    if (not baseline and public["grid"]["status"] == "delayed"
            and issued >= timestamp(private["grid"]["issued_at"])):
        raise RuntimeError("Current public forecast is delayed")
    return issued


def scheduled(active, revision, first):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        time.sleep(30)
        private = device("probe", active, revision)
        issued = timestamp(private["grid"]["issued_at"])
        if private["uploaded"] and issued > first and check(private) == issued:
            return issued.isoformat() + "Z"
    raise TimeoutError("No matching scheduled publication in 15 minutes")


def restore(state, public):
    pending = state["pending"]
    if public is not None:
        version, message = worker(public)
        if version != state["worker"]:
            if message != "main " + pending:
                raise RuntimeError("Worker changed outside deployment")
            cloud(public, "rollback", state["worker"], "--yes", "--message", "restore " + state["active"])
    device("restore", state["active"], pending)
    if public is not None and worker(public)[0] != state["worker"]:
        raise RuntimeError("Worker rollback failed")
    save({"active": state["active"], "worker": state["worker"], "failed": pending})


def release(state, revision, public):
    active = state["active"]
    if public is not None and worker(public)[0] != state["worker"]:
        raise RuntimeError("Worker changed outside deployment")
    initial = device("prepare", active, revision)
    if (not initial["uploaded"] or initial["grid"]["status"] != "fresh"
            or check(initial) != timestamp(initial["grid"]["issued_at"])):
        raise RuntimeError("Wait for the current issue to reach the public reader")
    if head() != revision or not verified(revision):
        raise RuntimeError("Main changed during staging or verification was revoked")
    transaction = dict(state, pending=revision, deploy_worker=public is not None)
    save(transaction)
    try:
        version = state["worker"]
        if public is not None:
            cloud(public, "deploy", "--keep-vars", "--message", "main " + revision)
            version, message = worker(public)
            if message != "main " + revision or version == state["worker"]:
                raise RuntimeError("Worker revision mismatch")
        private = device("activate", active, revision)
        first = max(check(private, baseline=True), timestamp(private["grid"]["issued_at"]))
        issued = scheduled(active, revision, first)
        if public is not None and worker(public)[0] != version:
            raise RuntimeError("Worker changed during verification")
        save({"active": revision, "worker": version, "issued": issued})
    except BaseException:
        restore(transaction, public)
        raise


def tick():
    state = json.loads(STATE.read_bytes())
    if "pending" in state:
        public = jetson.ROOT / "releases" / state["pending"] / "serving/public"
        restore(state, public if state["deploy_worker"] else None)
        return
    retry = ROOT / "retry-at"
    if retry.exists() and time.time() < int(retry.read_text()):
        return
    revision = head()
    if revision in (state["active"], state.get("failed")):
        return
    if not verified(revision):
        print("Waiting for a merged main revision with passing push CI", revision)
        return
    print("Staging verified revision", revision, flush=True)
    public = stage(state["active"], revision)
    release(state, revision, public)
    print("Verified scheduled production forecast", revision)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    with (ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tick()
