"""Repeat Phase 32 inventory without importing station predictors or local settings."""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from inventory import UnsupportedFrame, image_fields
from PIL import UnidentifiedImageError
from radar_run import OUT, digest


def supported(path):
    try:
        return image_fields(path)[1]
    except (UnsupportedFrame, UnidentifiedImageError):
        return None
    except OSError as exc:
        if "truncated" in str(exc).lower():
            return None
        raise


def inventory(source):
    paths = defaultdict(set)
    for parent, dirs, files in os.walk(source):
        dirs[:] = sorted(d for d in dirs if d not in (".git", "__pycache__"))
        for name in files:
            if re.fullmatch(r"\d{12}\.png", name):
                p = Path(parent, name)
                if p.is_file():
                    paths[name[:12]].add(p.resolve())
    for stamp, copies in sorted(paths.items()):
        valid = []
        for path in sorted(copies):
            with path.open("rb") as f:
                if f.read(8) == b"\x89PNG\r\n\x1a\n":
                    valid.append(path)
        if len(valid) > 1 and len({digest(p.read_bytes()) for p in valid}) > 1:
            decoded = [(p, supported(p)) for p in valid]
            good = [(p, r) for p, r in decoded if r is not None]
            if any(not np.array_equal(r, good[0][1]) for _, r in good[1:]):
                raise ValueError(f"Conflicting scans at {stamp}")
            valid = [p for p, _ in good]
        if valid:
            yield stamp, str(valid[0])


def build(source):
    if not source.is_dir():
        raise FileNotFoundError("Expected the archive root")
    data = dict(inventory(source))
    if not data:
        raise ValueError("No named radar images")
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "manifest.json"
    print(len(data), "deduplicated scans")
    if output.exists():
        old = json.loads(output.read_text())
        if old != data:
            changed = sum(old[k] != data[k] for k in old.keys() & data.keys())
            raise ValueError(
                f"Archive changed. {changed} different paths, {len(old.keys() ^ data.keys())} different keys"
            )
        return
    tmp = OUT / "manifest.tmp"
    tmp.write_text(json.dumps(data, sort_keys=True))
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive_root", type=Path)
    build(parser.parse_args().archive_root)
