"""Rank unified forecasts on the pinned Coast observations, including Now."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from decisions import counts
from score import DEFAULT_DATA, LEADS as FUTURE_LEADS
from rain_target import RATE_CLASSES, RATE_TARGET, rps

VERSION = "v3-peak3"
METRIC = "normalized_rps_4x4_v1"
LEADS = (0, *FUTURE_LEADS)
BOUNDARIES = ("rain", "moderate_plus", "heavy_plus", "violent")
CONTRACT = dict(version=VERSION, metric_id=METRIC, target_id=RATE_TARGET,
                leads=list(LEADS), classes=list(RATE_CLASSES))
REFERENCE_SHA256 = "5e8667a90d84f7f9a2c18086f6415286219590df435ba2fa98a47c5e64a69d8b"


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw, object_pairs_hook=unique_fields), sha256(raw).hexdigest()


def require_contract(data):
    if any(data[key] != value for key, value in CONTRACT.items()):
        raise ValueError("Expected the registered four-lead peak-rate contract")
    if not isinstance(data["model"], str) or not data["model"].strip():
        raise ValueError("Missing forecast model")


def reliability(p, event):
    bucket = np.minimum((10 * p).astype(int), 9)
    bins = []
    for i in np.unique(bucket):
        use = bucket == i
        bins.append(dict(decile=int(i), n=int(use.sum()), forecast=float(p[use].mean()),
                         observed=float(event[use].mean())))
    return bins


def lead_report(labels, previous, mass):
    score = rps(labels, mass)
    prob = np.clip(1 - mass.cumsum(axis=1)[:, :4], 0, 1)
    truth = labels[:, None] > np.arange(4)
    losses = ((prob - truth) ** 2).mean(axis=0)
    wet = truth[:, 0]
    rain = prob[:, 0]

    def decisions(mask, *, clearing=False):
        # An inclusive rain call means cessation requires strictly less than half.
        calls = rain[mask] >= 0.5
        obs = wet[mask]
        if clearing:
            calls, obs = ~calls, ~obs
        return counts(list(zip(calls.tolist(), obs.tolist(), strict=True)), 0.5)

    return dict(
        rps=score, n=len(labels), class_counts=np.bincount(labels, minlength=5).tolist(),
        brier=dict(zip(BOUNDARIES, losses.tolist(), strict=True)),
        reliability={key: reliability(prob[:, i], truth[:, i]) for i, key in enumerate(BOUNDARIES)},
        rain_at_half=decisions(slice(None)), onset_at_half=decisions(previous == 0),
        cessation_at_half=decisions(previous > 0, clearing=True), missing_prior=int((previous < 0).sum()),
    )


def report(data, labels, prior, issues):
    require_contract(data)
    times, forecasts = zip(*data["issues"], strict=True)
    if any(type(t) is not int for t in times) or list(times) != issues:
        raise ValueError("Expected every registered issue exactly once in chronological order")
    if any(type(p) not in (float, int) for row in forecasts for dist in row for p in dist):
        raise ValueError("Expected numeric probabilities")
    mass = np.asarray(forecasts, dtype=float)
    if mass.shape != (len(issues), len(LEADS), len(RATE_CLASSES)):
        raise ValueError("Expected four five-class distributions per issue")
    if not np.allclose(mass.sum(axis=2), 1, rtol=0, atol=1e-12):
        raise ValueError("Submit unrounded normalized probabilities")
    by_lead = {
        str(h): lead_report(labels[:, j], prior[:, j], mass[:, j])
        for j, h in enumerate(LEADS)
    }
    avg = {key: sum(item["brier"][key] for item in by_lead.values()) / len(LEADS)
           for key in BOUNDARIES}
    return dict(model=data["model"], rps=sum(x["rps"] for x in by_lead.values()) / len(LEADS),
                brier=avg, by_lead=by_lead,
                future_rain_brier=sum(by_lead[str(h)]["brier"]["rain"]
                                      for h in FUTURE_LEADS) / len(FUTURE_LEADS))


def compare(directory, candidate=None):
    registered, digest = read_json(directory / "benchmark.json")
    if digest != REFERENCE_SHA256:
        raise ValueError("Registered benchmark changed")
    incumbent = registered["incumbent"]
    selected = Path(__file__).resolve().parents[2] / "serving/champion.json"
    if incumbent["model"] != json.loads(selected.read_bytes())["model"]:
        raise ValueError("Benchmark incumbent differs from serving configuration")
    issues = [t for t, _ in incumbent["issues"]]
    inputs = np.array(registered["labels"]), np.array(registered["previous"]), issues
    result = dict(**CONTRACT, benchmark_sha256=digest, issues=len(issues),
                  last_issue=issues[-1], incumbent=report(incumbent, *inputs))
    if candidate is None:
        return result
    submission, signature = read_json(candidate)
    challenger = report(submission, *inputs)
    if submission["model"] == incumbent["model"] and submission["issues"] != incumbent["issues"]:
        raise ValueError("Changed predictions require a distinct model ID")
    delta = challenger["rps"] - result["incumbent"]["rps"]
    return dict(result, candidate=challenger, candidate_sha256=signature, delta_rps=delta,
                verdict="REVIEW" if delta < 0 else "HOLD")


def benchmark_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="parent directory for versioned Coast benchmarks")
    return parser


if __name__ == "__main__":
    parser = benchmark_parser(__doc__)
    parser.add_argument("candidate", type=Path, help="five-category submission JSON")
    args = parser.parse_args()
    print(json.dumps(compare(args.data / VERSION, args.candidate), allow_nan=False, indent=2))
