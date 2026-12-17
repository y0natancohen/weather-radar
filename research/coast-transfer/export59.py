"""Read the local archive without modifying it. Write a private gzip stream to stdout."""

import argparse
import base64
import gzip
import hashlib
import json
import sqlite3
import sys
import zlib
from pathlib import Path

START = 1797091200
END = 1797292800
FREEZE = 1797450300


def radar_snapshot(root, db, start, end):
    radar = {}
    images = {}
    for t, r, v in db.execute(
        "select observed,received,value from revision where source='radar' and key='ims' and observed between ? and ? and received<=? order by id",
        (start - 40 * 60, end, end),
    ):
        digest = json.loads(v)
        if digest not in images:
            img = (root / "tiles" / digest[:2] / digest).read_bytes()
            if hashlib.sha256(img).hexdigest() != digest:
                raise ValueError("Tile checksum mismatch")
            images[digest] = base64.b64encode(img).decode()
        radar.setdefault(t, []).append((r, digest))
    return radar, images


def snapshot(root, db, *, decision=False):
    start, end = (1797102900, 1797488101) if decision else (START, END)
    db.execute("BEGIN")
    issued = {}
    grid = {}
    for kind, t, p in db.execute(
        "select product,issued,payload from issue where product in ('production_coast','production_grid') and issued>=? and issued<?",
        (start, end),
    ):
        if decision and kind != "production_coast":
            continue
        s = json.loads(zlib.decompress(p))
        if not decision and s["archived_at"] > FREEZE:
            continue
        if t != s["issue_time"]:
            raise ValueError("Archive clock mismatch")
        if kind == "production_coast":
            if s["model"] != "coast_phase51_full_strength":
                continue
            leads = [
                {k: lead[k] for k in ("lead_minutes", "model", "wet_probability")}
                for lead in s["leads"]
            ]
            issued[t] = {
                "archived_at": s["archived_at"],
                "phase51": s["phase51"],
                "leads": leads,
            }
        else:
            g = s["grid"]
            x, y = 461 - g["x0"], 463 - g["y0"]
            if not (0 <= x < g["width"] and 0 <= y < g["height"]):
                raise ValueError("Coast outside grid")
            grid[t] = {
                "model": s.get("model"),
                "archived_at": s["archived_at"],
                "wet": {l["minutes"]: l["wet_probability"][y][x] for l in s["leads"]},
            }
    radar, images = radar_snapshot(root, db, min(issued), max(issued))
    if decision:
        return {"issued": issued, "radar": radar, "images": images}
    rain = {}
    for day in range(min(issued) // 86400, (max(issued) + 3720) // 86400 + 1):
        cutoff = (day + 2) * 86400
        if cutoff > FREEZE:
            continue
        rain[day] = {
            t: json.loads(v)
            for t, v in db.execute(
                "select observed,value from revision where id in (select max(id) from revision where source='coast_minute' and key='299' and observed between ? and ? and received<=? group by observed)",
                (day * 86400 - 240, (day + 1) * 86400 - 1, cutoff),
            )
        }
    return {
        "issued": issued,
        "grid": grid,
        "radar": radar,
        "images": images,
        "rain": rain,
    }


if __name__ == "__main__":
    root = Path.home() / ".local/share/weather-radar-mobile/data/sources"
    db = sqlite3.connect((root / "sources.sqlite3").as_uri() + "?mode=ro", uri=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", choices=("original", "coast", "now"), default="original"
    )
    mode = parser.parse_args().capture
    if mode == "now":
        radar, images = radar_snapshot(root, db, 29948650 * 60, 1797486600)
        data = {"radar": radar, "images": images}
    else:
        data = snapshot(root, db, decision=mode == "coast")
    sys.stdout.buffer.write(
        gzip.compress(json.dumps(data, allow_nan=False).encode(), compresslevel=1)
    )
