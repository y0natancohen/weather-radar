"""Install the release controller for the current macOS user."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys

import release

LABEL = "local.weather-radar.release"
DEST = Path.home() / ".local/share/weather-radar-deployment"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("active", help="full main revision running in production")
    parser.add_argument("inventory", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if not re.fullmatch("[a-f0-9]{40}", args.active):
        parser.error("Supply the full deployed revision")
    rows = [row.split("|") for row in args.inventory.read_text().splitlines()]
    [hostname] = [row[2].strip() for row in rows if len(row) >= 3 and row[1].strip() == "Hostname"]
    if not hostname or release.run(*release.SSH, "hostname").decode().strip() != hostname:
        raise RuntimeError("Jetson identity mismatch")
    worker, message = release.worker(release.ROOT.parent / "serving/public")
    if message != "main " + args.active:
        raise RuntimeError("Unexpected live Worker")
    DEST.mkdir(parents=True, exist_ok=False)
    (DEST / "hostname").write_text(hostname)
    (DEST / "state.json").write_text(json.dumps({"active": args.active, "worker": worker}))
    shutil.copyfile(release.ROOT.parent / "serving/public/wrangler.jsonc", DEST / "wrangler.jsonc")
    for filename in ("release.py", "jetson.py"):
        shutil.copyfile(release.ROOT / filename, DEST / filename)
    path = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
    path.parent.mkdir(parents=True, exist_ok=True)
    log = str(DEST / "release.log")
    with path.open("xb") as stream:
        plistlib.dump(dict(Label=LABEL, RunAtLoad=True, StartInterval=120,
                          ProgramArguments=[str(Path(sys.executable).resolve()), str(DEST / "release.py")],
                          EnvironmentVariables={"PATH": ":".join([str(Path.home() / ".local/bin"),
                                                str(Path.home() / ".bun/bin"), "/opt/homebrew/bin",
                                                "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"])},
                          WorkingDirectory=str(DEST), StandardOutPath=log, StandardErrorPath=log), stream)
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", path], check=True)


if __name__ == "__main__":
    main()
