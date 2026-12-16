"""Rebuild five-minute Coast labels without changing any frozen forecast or input."""
import argparse
import csv
import gzip
import json
import shutil
import tempfile
from pathlib import Path

from build import calendar_stats, encode, target_label, wet_episodes, write_rows
from score import DEFAULT_DATA, TARGET, VERSION, Benchmark, checksum, content_digest
from sensor_archive import RESEARCH, minute

SOURCE = "v1-preview"
SOURCE_DIGEST = "81ff796afb913e50953ff7edc22bea240d7e3b470ab590441528ba975014fbe9"


def relabel(root):
    source = root / SOURCE
    destination = root / VERSION
    if destination.exists():
        data = Benchmark(destination)
        for name in data.manifest["sha256"]:
            data.verified(name)
        return
    manifest = json.loads((source / "manifest.json").read_bytes())
    if manifest["version"] != SOURCE or content_digest(manifest) != SOURCE_DIGEST:
        raise ValueError("Unrecognized frozen input archive")
    gauge = RESEARCH / "32-maximum/gauge.csv.gz"
    with gzip.open(gauge, "rt") as stream:
        readings = {minute(row["target"]): float(row["mm"]) for row in csv.DictReader(stream)}
    episodes = wet_episodes(readings)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        out = Path(temp) / VERSION
        for name, digest in manifest["sha256"].items():
            path = out / name
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source / name, path)
            if checksum(path) != digest:
                raise ValueError(f"Source archive changed: {name}")
        for split in ("train", "eval"):
            name = split + ".csv.gz"
            with gzip.open(out / name, "rt") as stream:
                rows = list(csv.DictReader(stream))
            times = set()
            for row in rows:
                issue = minute(row["issue_utc"])
                times.add(issue)
                row["rain"] = target_label(readings, issue, int(row["lead_min"]))
            write_rows(out / name, list(rows[0]), [r.values() for r in rows])
            manifest["sha256"][name] = checksum(out / name)
            manifest["stats"][split] = calendar_stats(sorted(times), readings, episodes)
        manifest.update(version=VERSION, target_id=TARGET, source_version=SOURCE,
                        relabel_gauge_sha256=checksum(gauge), relabel_sha256=checksum(Path(__file__)))
        (out / "manifest.json").write_bytes(encode(manifest))
        Benchmark(out)
        out.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    relabel(parser.parse_args().data)
