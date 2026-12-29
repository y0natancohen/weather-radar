"""Choose per-lead rain decisions without changing forecast probabilities."""

from datetime import datetime, timezone
from fractions import Fraction
from itertools import groupby
import math

from score import TARGET, require_target
from rain_target import RATE_TARGET, observed, rate_observed


def counts(rows, threshold):
    tp = fp = fn = tn = 0
    for probability, wet in rows:
        if probability >= threshold:
            if wet:
                tp += 1
            else:
                fp += 1
        elif wet:
            fn += 1
        else:
            tn += 1
    return dict(
        tp=tp, fp=fp, fn=fn, tn=tn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    )


def best_threshold(rows):
    positives = sum(wet for _, wet in rows)
    if not 0 < positives < len(rows):
        raise ValueError("Threshold fitting requires wet and dry examples")
    tp = predicted = 0
    best = Fraction(-1)
    # Equal probabilities must cross together. Descending order keeps the higher
    # threshold on exact ties, avoiding extra alarms with identical F1.
    for p, group in groupby(sorted(rows, reverse=True), key=lambda row: row[0]):
        for _, wet in group:
            tp += wet
            predicted += 1
        f1 = Fraction(2 * tp, predicted + positives)
        if f1 > best:
            best = f1
            threshold = p
    return threshold


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def evaluate(archive, leads, earliest, *, target=TARGET):
    if target == RATE_TARGET:
        if archive["target_id"] != target:
            raise ValueError("Expected the rate target for threshold fitting")
        label_at = rate_observed
    elif target == TARGET:
        require_target(archive)
        label_at = observed
    else:
        raise ValueError("Unknown threshold target")
    if not isinstance(archive["model"], str) or not archive["model"].strip():
        raise ValueError("Missing model ID")
    if archive["leads"] != list(leads):
        raise ValueError("Unexpected forecast horizons")
    split = archive["holdout_start"]
    if split is not None and (type(split) is not int or split % 300):
        raise ValueError("Invalid holdout start")
    gauge = {}
    for stamp, mm in archive["minutes"]:
        if (type(stamp) is not int or stamp % 60 or stamp in gauge
                or type(mm) not in (float, int) or not math.isfinite(mm) or mm < 0):
            raise ValueError("Invalid or duplicate gauge reading")
        gauge[stamp] = mm
    # Require an observed dry break so a single storm cannot straddle the split.
    end = split - 6 * 3600 if split is not None else None
    if split is not None and any(t not in gauge or gauge[t] != 0 for t in range(end, split, 60)):
        raise ValueError("Expected six complete dry hours before holdout")
    by_lead = {lead: ([], [], []) for lead in leads}
    excluded = dict(gap=0, incomplete=0)
    previous = earliest - 1
    for issue, probabilities in archive["issues"]:
        if (type(issue) is not int or issue % 300 or issue <= previous
                or len(probabilities) != len(leads)
                or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in probabilities)):
            raise ValueError("Invalid, unordered or overlapping forecast archive")
        previous = issue
        # Keep every lead of an issue in one partition, including its full label window.
        if split is None or issue + (max(leads) + 2) * 60 < end:
            partition = 0
        elif issue >= split:
            partition = 1
        else:
            excluded["gap"] += 1
            partition = 2
        for lead, p in zip(leads, probabilities, strict=True):
            label = label_at(gauge, issue + lead * 60, unit=60)
            if label is None:
                excluded["incomplete"] += 1
                continue
            by_lead[lead][partition].append((p, label > 0))
    results = {}
    for lead, (fit, holdout, gap) in by_lead.items():
        all_rows = fit + gap + holdout
        release = best_threshold(all_rows)
        results[str(lead)] = dict(release_threshold=release, refit=counts(all_rows, release))
        if len({wet for _, wet in fit}) < 2 or not holdout:
            continue
        threshold = best_threshold(fit)
        results[str(lead)].update(
            threshold=threshold, fit=counts(fit, threshold),
            holdout=counts(holdout, threshold), holdout_at_half=counts(holdout, 0.5),
        )
    return dict(target_id=target, model=archive["model"], comparison=">=",
                fit_targets_end_exclusive=utc(end) if end is not None else None,
                holdout_start=utc(split) if split is not None else None,
                first_issue=utc(archive["issues"][0][0]), last_issue=utc(previous),
                excluded_gap_issues=excluded["gap"], incomplete_labels=excluded["incomplete"],
                leads=results)
