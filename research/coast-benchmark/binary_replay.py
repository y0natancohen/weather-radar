"""Reproduce archived v2 decisions for historical studies only."""

from datetime import datetime
import gzip
import json

from decisions import evaluate
from score import LEADS, Scorer, VERSION, checksum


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
