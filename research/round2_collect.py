"""Collect the fixed three-hourly late-winter blind archive."""

import fcntl
import hashlib
import json
import subprocess
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

from models import UnsupportedFrame, image_fields
from PIL import Image
from prepare import stamps

ROOT = Path(__file__).resolve().parent / "cache" / "round2-blind"
BASE = "https://ims.gov.il/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_"
START = datetime(2026, 2, 16, 3)


def timestamp():
    return datetime.now(UTC).isoformat()


def key(t):
    return t.strftime("%Y%m%d%H%M")


def write_json(path, value):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    part.replace(path)


def validate(k, source):
    path = ROOT / (k + ".png")
    try:
        with Image.open(source) as image:
            if image.format != "PNG":
                raise ValueError("Expected PNG image")
            image.verify()
        image_fields(source)
    except UnsupportedFrame as e:
        source.unlink()
        return {"status": "unsupported", "reason": str(e)}
    except (OSError, ValueError) as e:
        source.unlink()
        return {"status": "invalid-file", "reason": str(e)}
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if source != path:
        source.replace(path)
    return {"status": "ok", "sha256": digest}


def transfer(batch):
    cmd = [
        "curl",
        "-s",
        "--parallel",
        "--parallel-max",
        "4",
        "--max-time",
        "8",
        "-w",
        "%{stderr}%{filename_effective} %{http_code} %{exitcode}\\n",
    ]
    requested = set()
    for k in batch:
        path = ROOT / (k + ".png")
        if path.exists():
            yield k, validate(k, path)
            continue
        cmd.extend(["-o", str(path.with_suffix(".part")), BASE + k + "_0.png"])
        requested.add(k)
    if not requested:
        return
    with subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    ) as proc:
        try:
            for line in proc.stderr:
                filename, http, code = line.strip().rsplit(" ", 2)
                part = Path(filename)
                k = part.stem
                requested.remove(k)
                if http in ("403", "429"):
                    proc.terminate()
                if http != "200" or code != "0":
                    part.unlink(missing_ok=True)
                    yield (
                        k,
                        {
                            "status": http if http != "200" else "transfer-error",
                            "curl_exit": int(code),
                        },
                    )
                else:
                    yield k, validate(k, part)
                if http in ("403", "429"):
                    raise SystemExit(f"IMS declined archive requests: {http}")
        finally:
            if proc.poll() is None and requested:
                proc.terminate()
    if requested:
        raise RuntimeError(f"curl exited without reporting {len(requested)} transfers")


def collect():
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        raise SystemExit("Frozen manifest already exists")
    dates = [START + timedelta(hours=3 * i) for i in range(223)]
    origin_frames = {key(t): [key(s) for s in stamps(t)] for t in dates}
    targets = sorted({s for frames in origin_frames.values() for s in frames})
    log_path = ROOT / "transfers.jsonl"
    rows = {}
    attempts = Counter()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            entry = json.loads(line)
            rows[entry["frame"]] = entry["result"]
            attempts[entry["frame"]] += 1
            if entry["result"]["status"] in ("403", "429"):
                raise SystemExit("Archive refused the previous run")
    with log_path.open("a", buffering=1) as log:
        for _ in range(3):
            missing = [
                k
                for k in targets
                if attempts[k] < 3
                and (
                    k not in rows
                    or rows[k]["status"] not in ("ok", "404", "unsupported")
                )
            ]
            for start in range(0, len(missing), 128):
                for k, result in transfer(missing[start : start + 128]):
                    rows[k] = result
                    attempts[k] += 1
                    log.write(
                        json.dumps({"utc": timestamp(), "frame": k, "result": result})
                        + "\n"
                    )
    for k, result in rows.items():
        if result["status"] == "ok":
            file = ROOT / (k + ".png")
            with Image.open(file) as image:
                image.verify()
            if hashlib.sha256(file.read_bytes()).hexdigest() != result["sha256"]:
                raise ValueError(f"Hash mismatch before freeze: {k}")
    usable = [
        k
        for k, frames in origin_frames.items()
        if all(rows[s]["status"] == "ok" for s in frames)
    ]
    write_json(
        manifest,
        {
            "frozen_utc": timestamp(),
            "timezone": "Asia/Jerusalem",
            "source": BASE,
            "frames": rows,
            "origins": origin_frames,
            "usable": usable,
        },
    )
    print(
        len(usable),
        "usable of",
        len(dates),
        "origins",
        Counter(r["status"] for r in rows.values()),
    )


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect()
