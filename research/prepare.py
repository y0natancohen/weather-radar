from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import json
import hashlib
import os

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
START = datetime(2025, 11, 24)
DAYS = 28
STEP = timedelta(minutes=5)
LEADS = (1, 2, 3, 6, 12)


def origins(split):
    first = START + timedelta(days=DAYS * split)
    for i in range(1, DAYS * 24 - 1):
        yield first + timedelta(hours=i)


def path(t):
    return DATA / t.strftime("%Y%m%d%H%M.png")


def stamps(t):
    return [t + i * STEP for i in (-3, -2, -1, 0, *LEADS)]


def collect_split(split):
    DATA.mkdir(exist_ok=True)
    manifest = DATA / f"manifest-{split}.json"
    if manifest.exists():
        return
    targets = sorted({t for origin in origins(split) for t in stamps(origin)})
    statuses = {}
    url = "https://ims.gov.il/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_"
    for attempt in range(3):
        missing = [
            t
            for t in targets
            if not path(t).exists() and statuses.get(path(t).stem) != "404"
        ]
        for n in range(0, len(missing), 128):
            batch = missing[n : n + 128]
            cmd = [
                "curl",
                "--parallel",
                "--parallel-max",
                "4",
                "-s",
                "--max-time",
                "8",
                "-w",
                "%{filename_effective} %{http_code}\\n",
            ]
            for t in batch:
                p = path(t)
                cmd.extend(["-o", str(p.with_suffix(".part")), url + p.stem + "_0.png"])
            run = subprocess.run(cmd, capture_output=True, text=True)
            for row in run.stdout.splitlines():
                name, code = row.rsplit(" ", 1)
                if code in ("403", "429"):
                    raise RuntimeError("Archive declined request: " + code)
                p = Path(name)
                statuses[p.stem] = code
                if not p.exists():
                    continue
                b = p.read_bytes()
                if (
                    code == "200"
                    and b.startswith(b"\x89PNG\r\n\x1a\n")
                    and b.endswith(bytes.fromhex("0000000049454e44ae426082"))
                ):
                    p.replace(p.with_suffix(".png"))
                else:
                    p.unlink()
        print(
            "split",
            split,
            "attempt",
            attempt + 1,
            sum(path(t).exists() for t in targets),
            "of",
            len(targets),
            flush=True,
        )
    rows = {}
    for t in targets:
        p = path(t)
        rows[p.stem] = (
            hashlib.sha256(p.read_bytes()).hexdigest()
            if p.exists()
            else statuses.get(p.stem, "missing")
        )
    temp = manifest.with_suffix(".part")
    temp.write_text(json.dumps(rows, sort_keys=True))
    temp.replace(manifest)


if __name__ == "__main__":
    for split in range(3):
        collect_split(split)
