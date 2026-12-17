"""Prepare a champion decision for review, without changing the deployed model."""

import argparse
from datetime import datetime
import gzip
import json
from pathlib import Path

from decisions import evaluate
from run_output import run_output
from score import DEFAULT_DATA, LEADS, Scorer, VERSION, checksum


def load_archive(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def prepare(directory, archive_path, candidate=None):
    scorer = Scorer(directory)
    benchmark = scorer.benchmark
    result = dict(version=VERSION, incumbent_brier=scorer.incumbent,
                  incumbent_sha256=benchmark.manifest["sha256"]["incumbent.csv.gz"])
    if candidate is not None:
        digest = checksum(candidate)
        value, verdict = scorer.result(candidate)
        if checksum(candidate) != digest:
            raise ValueError("Forecast submission changed during scoring")
        result.update(candidate_brier=value, candidate_sha256=digest, verdict=verdict)
        if value >= scorer.incumbent:
            return dict(result, status="rejected")
        selected = result["candidate_sha256"]
    else:
        selected = result["incumbent_sha256"]
    archive = load_archive(archive_path)
    if archive["benchmark_sha256"] != selected:
        raise ValueError("Threshold archive belongs to a different forecast submission")
    if candidate is None and archive["model"] != benchmark.manifest["incumbent_model"]:
        raise ValueError("Unexpected incumbent model")
    last_issue = max(datetime.fromisoformat(key[0]).timestamp() for key in scorer.truth)
    earliest = int(last_issue) + (max(LEADS) + 2) * 60 + 1
    return dict(result, status="pending_approval", archive_sha256=checksum(archive_path),
                decisions=evaluate(archive, LEADS, earliest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--incumbent", action="store_true")
    mode.add_argument("--candidate", type=Path)
    mode.add_argument("--grid-replay", action="store_true")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.grid_replay:
        result = dict(status="diagnostic", archive_sha256=checksum(args.archive),
                      decisions=evaluate(load_archive(args.archive), (0, *LEADS), 0))
    else:
        result = prepare(args.data / VERSION, args.archive, args.candidate)
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with run_output(args.output) as staging:
        (staging / "decision.json").write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
