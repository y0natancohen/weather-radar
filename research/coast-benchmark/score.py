"""Compare one candidate with the frozen Coast incumbent on identical forecast keys."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

LEADS = (15, 30, 60)
DEFAULT_DATA = Path(__file__).resolve().parents[2] / ".radar-week/coast-benchmark"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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


def compare(directory, candidate):
    manifest = json.loads((directory / "manifest.json").read_text())
    for name in ("eval.csv.gz", "incumbent.csv.gz"):
        if checksum(directory / name) != manifest["sha256"][name]:
            raise ValueError(f"Benchmark file changed: {name}")
    truth = read_values(directory / "eval.csv.gz", "rain")
    incumbent = brier(truth, read_values(directory / "incumbent.csv.gz", "p_rain"))
    score = brier(truth, read_values(candidate, "p_rain"))
    verdict = "BETTER" if score < incumbent else "NOT BETTER"
    return f"{verdict} on {manifest['version']} | candidate {score:.12g} | incumbent {incumbent:.12g}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1-preview", choices=["v1-preview"])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    print(compare(args.data / args.version, args.candidate))
