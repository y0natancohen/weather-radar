"""Private output paths and the selection lock for one offline replication."""

import json
from hashlib import sha256
from pathlib import Path

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
OUT = ROOT / ".radar-week/62"
RESULTS = OUT / "results"


def digest(data):
    return sha256(data).hexdigest()


def signature():
    files = (
        DIR / "radar_run.py",
        DIR / "inventory.py",
        DIR / "splits.py",
        DIR / "replay.py",
        DIR / "fields.py",
        DIR / "transport.py",
        DIR / "compare.py",
        DIR / "report.py",
        ROOT / "research/models.py",
        ROOT / "evaluate.py",
        ROOT / "uv.lock",
        RESULTS / "inventory.json",
        OUT / "splits.json",
    )
    manifest = json.loads((RESULTS / "inventory.json").read_text())
    if digest((OUT / "index.json").read_bytes()) != manifest["source"]["index"]:
        raise ValueError("Archive index changed after splitting")
    return digest(b"".join(sha256(file.read_bytes()).digest() for file in files))


def locked_selection():
    path = RESULTS / "freeze.json"
    if not path.is_file():
        raise ValueError("Run the selection report before opening confirmation")
    lock = json.loads(path.read_text())
    if lock["split"] != "selection" or lock["signature"] != signature():
        raise ValueError("Selection uses different sources or input data")
    return lock
