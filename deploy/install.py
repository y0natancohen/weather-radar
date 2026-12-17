"""Install the Jetson user timer from reviewed files and a verified release record."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import jetson

LABEL = "weather-radar-release"
DEST = Path.home() / ".local/share/weather-radar-deployment"


def validate(state):
    if "pending" in state or not re.fullmatch("[a-f0-9]{40}", state["active"]):
        raise ValueError("Expected a completed deployment")
    if not re.fullmatch("[a-f0-9-]{36}", state["worker"]):
        raise ValueError("Invalid Worker version")
    current = subprocess.check_output(["crontab", "-l"]).decode()
    jetson.schedule(current, state["active"], state["active"])
    if jetson.reader(state["active"]) is None:
        raise RuntimeError("Active revision does not match running reader")
    linger = subprocess.check_output(["loginctl", "show-user", str(os.getuid()), "-p", "Linger"])
    if linger.strip() != b"Linger=yes":
        raise RuntimeError("Enable user lingering before installing the timer")


def install_file(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError("Refusing to replace an existing controller or state")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def main():
    os.umask(0o077)
    state = json.load(sys.stdin)
    validate(state)
    source = Path(__file__).resolve().parent
    units = Path.home() / ".config/systemd/user"
    units.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(mode=0o700, exist_ok=True)
    for name in ("release.py", "jetson.py"):
        install_file(DEST / name, (source / name).read_bytes())
    install_file(DEST / "state.json", (json.dumps(state) + "\n").encode())
    for suffix in (".service", ".timer"):
        path = units / (LABEL + suffix)
        install_file(path, (source / path.name).read_bytes())
    subprocess.check_call(["systemctl", "--user", "daemon-reload"])
    subprocess.check_call(["systemctl", "--user", "enable", "--now", LABEL + ".timer"])


if __name__ == "__main__":
    main()
