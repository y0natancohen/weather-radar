"""Compare one candidate with the frozen Coast incumbent on identical forecast keys."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rain_target import TARGET, require_target

LEADS = (15, 30, 60)
DEFAULT_DATA = Path(__file__).resolve().parents[2] / ".radar-week/coast-benchmark"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


VERSION = "v2-centered"
CONTENT_SHA256 = "cb999521c1c7e7e1e292aaa7de3348f030a8dc7ee65a8395f851e9ca730f54e1"


def content_digest(manifest):
    entries = json.dumps(manifest["sha256"], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(entries.encode()).hexdigest()


class Benchmark:
    def __init__(self, directory):
        self.directory = directory
        self.manifest = json.loads((directory / "manifest.json").read_text())
        require_target(self.manifest)
        if (
            self.manifest["version"] != VERSION
            or content_digest(self.manifest) != CONTENT_SHA256
        ):
            raise ValueError(f"Dataset does not match the frozen {VERSION} content")

    def verified(self, name):
        path = self.directory / name
        if checksum(path) != self.manifest["sha256"][name]:
            raise ValueError(f"Benchmark file changed: {name}")
        return path


def read_values(path, field):
    values = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = {"issue_utc", "lead_min", field}
        if field == "rain":
            expected.add("snapshot")
        if (
            reader.fieldnames is None
            or set(reader.fieldnames) != expected
            or len(reader.fieldnames) != len(expected)
        ):
            raise ValueError(f"Unexpected columns in {path.name}")
        for row in reader:
            key = row["issue_utc"], int(row["lead_min"])
            value = float(row[field])
            if (
                None in row
                or key in values
                or key[1] not in LEADS
                or not 0 <= value <= 1
            ):
                raise ValueError(f"Invalid or duplicate {field} at {key}")
            if field == "rain" and value not in (0, 1):
                raise ValueError(f"Nonbinary label at {key}")
            values[key] = value
    return values


def brier(truth, predictions):
    if predictions.keys() != truth.keys():
        raise ValueError(
            f"Forecast keys differ: {len(truth.keys() - predictions.keys())} missing, "
            f"{len(predictions.keys() - truth.keys())} unexpected"
        )
    losses = {lead: [] for lead in LEADS}
    for key, y in truth.items():
        losses[key[1]].append((predictions[key] - y) ** 2)
    if not all(losses.values()):
        raise ValueError("Each lead must have verified examples")
    return math.fsum(math.fsum(v) / len(v) for v in losses.values()) / len(LEADS)


class Scorer:
    def __init__(self, directory):
        self.benchmark = Benchmark(directory)
        self.truth = read_values(self.benchmark.verified("eval.csv.gz"), "rain")
        self.incumbent = brier(
            self.truth, read_values(self.benchmark.verified("incumbent.csv.gz"), "p_rain")
        )

    def result(self, candidate):
        value = brier(self.truth, read_values(candidate, "p_rain"))
        verdict = "BETTER" if value < self.incumbent else "NOT BETTER"
        line = f"{verdict} on {VERSION} ({TARGET}) | candidate {value:.12g} | incumbent {self.incumbent:.12g}"
        return value, line


def compare(directory, candidate):
    return Scorer(directory).result(candidate)[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=VERSION, choices=[VERSION])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    print(compare(args.data / args.version, args.candidate))
