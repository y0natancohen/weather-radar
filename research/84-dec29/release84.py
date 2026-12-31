"""Reproduce the Coast release cutoffs and export the native four-anchor reference."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "coast-benchmark"))
from coast_data import open_history
from decisions import counts
from rps_score import CONTRACT, REFERENCE_SHA256, read_json
from score import checksum

MODEL = "coast84_motion25"
PREDICTOR = "station_grid_coast84"
LEADS = range(5, 61, 5)
ANCHOR_LEADS = (15, 30, 60)


def refit(args):
    from dec29 import ANCHORS, eligible_rows, indices, save
    from review84 import DAY, fits, timeline, truth

    if checksum(args.day) != DAY:
        raise ValueError("Unexpected December 29 evidence")
    with (
        open_history(args.history) as history,
        np.load(args.native) as native,
        np.load(args.day) as day,
        np.load(args.extra) as ext,
        np.load(args.review / "projections.npz") as reviewed,
    ):
        split = history["matched_split"]
        times = history["issue"][split > 0]
        test, train = split[split > 0] == 1, split[split > 0] == 2
        np.testing.assert_array_equal(native["issue"], times)
        np.testing.assert_array_equal(reviewed["issue"], times)
        np.testing.assert_array_equal(native["wet"], reviewed["wet"])
        np.testing.assert_allclose(native["bars"], reviewed["bars"], rtol=0, atol=1e-12)
        sel = eligible_rows(day)
        np.testing.assert_array_equal(sel, day["proposed_fit"])
        extra = day["issue"][sel]
        if (
            len(extra) != 126
            or len(times[train]) != 656
            or times[train].max() >= extra.min()
        ):
            raise ValueError("Unexpected Coast fit schedule")
        idx = indices(ext["issue"], extra)
        np.testing.assert_array_equal(ext["motion"][idx], day["motion"][sel])
        recent = timeline(day["corrected"][sel], ext["intermediate"][idx])
        wet = np.vstack([native["wet"], recent])
        labels = truth(history, np.r_[times, extra])[0]
        # Phase 74 uses all matched issues for intermediate decisions. The three
        # scored future anchors reserve the benchmark exclusively for ranking.
        anchor_fit = np.r_[train, np.ones(len(extra), dtype=bool)]
        thresholds = fits(wet[:, 1:], labels[:, 1:])
        future = ANCHORS[1:]
        thresholds[future - 1] = fits(
            wet[anchor_fit][:, future], labels[anchor_fit][:, future]
        )
        np.testing.assert_array_equal(
            native["signals"][:, 1:], native["wet"][:, 1:] >= thresholds
        )
        decisions = read_json(args.review / "decision.json")[0]
        if decisions["verdict"] != "REVIEW" or decisions["candidate"]["model"] != MODEL:
            raise ValueError("Expected winning Coast submission")
        leads = {}
        for j, h in enumerate(LEADS):
            use = anchor_fit if h in ANCHOR_LEADS else slice(None)
            rows = list(
                zip(
                    wet[use, j + 1].tolist(),
                    (labels[use, j + 1] > 0).tolist(),
                    strict=True,
                )
            )
            fit = {
                "release_threshold": float(thresholds[j]),
                "refit": counts(rows, thresholds[j]),
            }
            if h in ANCHOR_LEADS and fit != decisions["decisions"]["leads"][str(h)]:
                raise ValueError("Anchor fit differs from review")
            leads[str(h)] = fit
        reference = dict(
            CONTRACT,
            model=MODEL,
            issues=list(
                zip(
                    times[test].tolist(),
                    native["bars"][test][:, ANCHORS].tolist(),
                    strict=True,
                )
            ),
        )
        save(args.submission, reference)
        return {
            "model": MODEL,
            "target_id": CONTRACT["target_id"],
            "anchor_issues": int(anchor_fit.sum()),
            "intermediate_issues": len(wet),
            "leads": leads,
            "benchmark_sha256": REFERENCE_SHA256,
            "submission_sha256": checksum(args.submission),
        }


def release_policy(evidence):
    previous = read_json(RESEARCH / "82-quarter/thresholds.json")[0]
    expected = dict(
        read_json(RESEARCH / "82-quarter/champion.json")[0],
        model=MODEL,
        predictor=PREDICTOR,
    )
    if read_json(RESEARCH.parent / "serving/champion.json")[0] != expected:
        raise ValueError("Unexpected Coast champion configuration")
    if (
        evidence["model"] != MODEL
        or evidence["benchmark_sha256"] != REFERENCE_SHA256
        or evidence["target_id"] != CONTRACT["target_id"]
        or evidence["anchor_issues"] != 782
        or evidence["intermediate_issues"] != 1343
        or set(evidence["leads"]) != set(map(str, LEADS))
    ):
        raise ValueError("Unexpected Coast cutoff evidence")
    thresholds = {}
    for h, row in evidence["leads"].items():
        size = evidence[
            "anchor_issues" if int(h) in ANCHOR_LEADS else "intermediate_issues"
        ]
        stats = row["refit"]
        threshold = row["release_threshold"]
        if (
            not 0 <= threshold <= 1
            or sum(stats[k] for k in ("tp", "fp", "fn", "tn")) != size
        ):
            raise ValueError("Invalid fitted decision")
        thresholds[h] = threshold
    return dict(
        previous,
        coast=dict(previous["coast"], predictor=PREDICTOR, thresholds=thresholds),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    opts, _ = parser.parse_known_args()
    if opts.refit:
        for field in ("history", "native", "day", "extra", "review", "submission"):
            parser.add_argument(field, type=Path)
    args = parser.parse_args()
    result = (
        refit(args)
        if args.refit
        else release_policy(read_json(HERE / "cutoffs.json")[0])
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
