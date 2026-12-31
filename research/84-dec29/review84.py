"""Four fixed combinations of Coast motion and rain cutoffs on paired forecasts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from candidate84 import MODEL, PRIOR_POLICY, predictor
from dec29 import (
    ANCHORS,
    DIRECT,
    blend,
    fit_archive,
    indices,
    open_history,
    paired,
    rescale,
    save,
    thresholds,
)
from decisions import best_threshold, counts
from promote import prepare, read_archive
from rain_target import rate_labels, rps
from rps_score import LEADS, VERSION, read_json
from run_output import run_output
from score import checksum

DAY = "dce27c63e399987d267a7c35e9aef342d951f0f954a0b73741c1bbbeeb388533"
MOTION = "607b9202188c29beb2f901d57713b5a844d61e07b981911ae6a1b3c8f76c6a7f"
EXPERTS = "14d0c80f11ade03cc07eac7a8a8133d81ae0852d10e54887ca5330a1626678d7"
OTHER = np.array(predictor.INTERMEDIATE) // 5
FUTURE = ANCHORS[1:]
CURRENT = thresholds(PRIOR_POLICY, True)[1:]


def fits(wet, labels):
    if (
        wet.shape != labels.shape
        or (labels < 0).any()
        or not np.all((wet >= 0) & (wet <= 1))
    ):
        raise ValueError("Incomplete cutoff fit")
    return np.array(
        [
            best_threshold(list(zip(p.tolist(), (y > 0).tolist(), strict=True)))
            for p, y in zip(wet.T, labels.T, strict=True)
        ]
    )


def scenarios(before, after, lower):
    return {
        "current": (before, CURRENT),
        "motion": (after, CURRENT),
        "lower": (before, lower),
        "both": (after, lower),
    }


def timeline(anchors, flows):
    p = np.empty((len(anchors), 13))
    p[:, ANCHORS] = anchors
    for k, j in enumerate(OTHER):
        right = np.searchsorted(ANCHORS, j)
        a, b = ANCHORS[right - 1 : right + 1]
        linear = predictor.blend(p[:, a], p[:, b], (j - a) / (b - a))
        p[:, j] = (linear + flows[:, k]) / 2
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid timeline")
    return p


def masses(wet, shares):
    conditional = np.empty((*wet.shape, 4))
    conditional[:, ANCHORS] = shares
    for j in OTHER:
        right = np.searchsorted(ANCHORS, j)
        a, b = ANCHORS[right - 1 : right + 1]
        w = (j - a) / (b - a)
        left, right = (1 - w) * wet[:, a, None], w * wet[:, b, None]
        zero = left + right == 0
        left, right = np.where(zero, 1 - w, left), np.where(zero, w, right)
        conditional[:, j] = (left * conditional[:, a] + right * conditional[:, b]) / (
            left + right
        )
    return np.concatenate([(1 - wet)[..., None], wet[..., None] * conditional], axis=2)


def truth(history, times):
    idx = indices(history["issue"], times)
    centers = (times[:, None] - int(history["gauge_start"])) // 60 + np.arange(
        -5, 61, 5
    )
    y = rate_labels(history["gauge_tick"] / 10, centers.ravel()).reshape(centers.shape)
    if (y[:, 1:] < 0).any():
        raise ValueError("Missing verification within frozen schedule")
    np.testing.assert_array_equal(y[:, 1:][:, ANCHORS], history["y"][idx])
    return y[:, 1:], y[:, :-1], history["burst"][idx].astype(bool)


def rates(calls, events):
    return counts(
        list(zip(calls.ravel().tolist(), events.ravel().tolist(), strict=True)), 0.5
    )


def grouped_f1(calls, events, groups):
    _, idx = np.unique(groups, return_inverse=True)
    n = idx.max() + 1
    weights = np.random.default_rng(84).multinomial(n, np.full(n, 1 / n), 10000)

    def totals(mask):
        return weights @ np.bincount(idx, weights=mask.sum(1))

    numerator = 2 * totals(calls & events)
    denominator = totals(calls) + totals(events)
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 0,
    )


def distinct(times, calls, events):
    targets = times[:, None] + 60 * np.array(LEADS[1:])
    wet = np.unique(targets[events])
    dry = np.unique(targets[~events])
    if np.intersect1d(wet, dry).size:
        raise ValueError("Contradictory target labels")
    return {
        "wet": len(wet),
        "hits": len(np.unique(targets[events & calls])),
        "dry": len(dry),
        "false_alarms": len(np.unique(targets[~events & calls])),
    }


def decisions(calls, y, previous, burst):
    events = y > 0
    start, continuing = previous == 0, previous > 0
    return {
        **rates(calls, events),
        "heavy_missed": int(((y >= 3) & ~calls).sum()),
        "burst_missed": int((burst & ~calls).sum()),
        "heavy": int((y >= 3).sum()),
        "bursts": int(burst.sum()),
        "onset": rates(calls[start], events[start]),
        "cessation": rates(~calls[continuing], ~events[continuing]),
        "prior_missing": int((previous < 0).sum()),
    }


def evaluate(
    times, y, prev, burst, groups, before, after, bars, corrected, lower, controls
):
    if (y < 0).any() or len(times) == 0 or not (np.diff(times) > 0).all():
        raise ValueError("Incomplete or unordered evaluation")
    losses = []
    scores = {}
    for name, v, p in (("current", bars, before), ("motion", corrected, after)):
        np.testing.assert_allclose(1 - p, v[:, :, 0], atol=1e-14, rtol=0)
        losses.append(
            (
                (
                    v[:, ANCHORS].cumsum(2)[:, :, :4]
                    - (y[:, ANCHORS, None] <= np.arange(4))
                )
                ** 2
            ).mean((1, 2))
        )
        scores[name] = {
            "rps": rps(y[:, ANCHORS], v[:, ANCHORS]),
            "mid_rps": rps(y[:, OTHER], v[:, OTHER]),
            "rps_by_lead": [rps(y[:, j], v[:, j]) for j in range(13)],
            "brier_by_lead": ((p - (y > 0)) ** 2).mean(0).tolist(),
            "future_brier": float(((p[:, FUTURE] - (y[:, FUTURE] > 0)) ** 2).mean()),
        }
    outcome = {"issues": len(times), "scores": scores, "arms": {}}
    if len(np.unique(groups)) > 1:
        outcome["paired_rps"] = paired(losses[1] - losses[0], groups)
    labels, prior = y[:, FUTURE], prev[:, FUTURE]
    arms = scenarios(before[:, FUTURE], after[:, FUTURE], lower)
    arms.update(
        {
            "refit_base": (before[:, FUTURE], controls["cutoff_only"]),
            "motion_prior_fit": (after[:, FUTURE], controls["registered"]),
        }
    )
    first = None
    for name, (wet, cut) in arms.items():
        calls = wet >= cut
        result = decisions(calls, labels, prior, burst)
        result["distinct"] = distinct(times, calls, labels > 0)
        result["by_lead"] = {
            str(h): decisions(calls[:, j], labels[:, j], prior[:, j], burst[:, j])
            for j, h in enumerate(LEADS[1:])
        }
        if len(np.unique(groups)) > 1 and (labels > 0).any():
            draws = grouped_f1(calls, labels > 0, groups)
            if first is None:
                first = draws
            delta = draws - first
            valid = np.isfinite(delta)
            result["f1_draws"] = int(valid.sum())
            result["f1_delta_interval"] = np.quantile(
                delta[valid], [0.025, 0.975]
            ).tolist()
        outcome["arms"][name] = result
    return outcome


def check_refits(y, split, before, after, day, controls):
    fit = split == 2
    eligible = day["proposed_fit"]
    baseline = fits(before[fit][:, FUTURE], y[fit][:, FUTURE])
    np.testing.assert_array_equal(baseline, CURRENT)
    np.testing.assert_array_equal(
        fits(after[fit][:, FUTURE], y[fit][:, FUTURE]), controls["registered"]
    )
    extended_y = np.vstack([y[fit][:, FUTURE], day["y"][eligible, 1:]])
    for p, key, field in (
        (before, "wet", "cutoff_only"),
        (after, "corrected", "expanded"),
    ):
        extended = np.vstack([p[fit][:, FUTURE], day[key][eligible, 1:]])
        np.testing.assert_array_equal(fits(extended, extended_y), controls[field])


def holdout_fit(history, day, fit_times, wet, corrected, outcomes):
    # Each earlier group is scored with cutoffs fitted without its issues or adjacent windows.
    added = day["proposed_fit"]
    times = np.r_[fit_times, day["issue"][added]]
    groups = history["storm"][indices(history["issue"], times)]
    baseline = np.vstack((wet, day["wet"][added, 1:]))
    candidate = np.vstack((corrected, day["corrected"][added, 1:]))
    labels = np.vstack((outcomes, day["y"][added, 1:]))
    old, new = np.empty_like(wet), np.empty_like(wet)
    folds = []
    for group in np.unique(groups[: len(wet)]):
        test = groups[: len(wet)] == group
        difference = np.abs(times[:, None] - fit_times[test])
        train = (groups != group) & (difference.min(axis=1) > 87 * 60)
        old[test] = fits(
            baseline[train & (times <= fit_times[-1])],
            labels[train & (times <= fit_times[-1])],
        )
        new[test] = fits(candidate[train], labels[train])
        folds.append(
            {
                "group": int(group),
                "issues": int(test.sum()),
                "prior": old[test][0].tolist(),
                "expanded": new[test][0].tolist(),
            }
        )
    return {
        "folds": folds,
        "current": rates(wet >= old, outcomes > 0),
        "motion": rates(corrected >= old, outcomes > 0),
        "lower": rates(wet >= new, outcomes > 0),
        "both": rates(corrected >= new, outcomes > 0),
    }


def later(args, data, ext, day, controls, before, after, shares, split, y, out):
    from replay_review import records, schedule

    added = day["issue"][day["proposed_fit"]]
    served, _ = records(args.week)
    times = schedule(data, served)
    n = len(times)
    np.testing.assert_array_equal(ext["issue"], np.r_[times, added])
    np.testing.assert_array_equal(ext["motion"][n:], day["motion"][day["proposed_fit"]])
    idx = indices(data["issue"], times)
    if np.isin(idx, np.r_[data["regional_index"], data["coast_index"]]).any():
        raise ValueError("Later observations overlap historic training bank")
    new_day = timeline(day["corrected"][day["proposed_fit"]], ext["intermediate"][n:])
    day_y = truth(data, added)[0]
    prior = fits(before[:, OTHER], y[:, OTHER])
    np.testing.assert_array_equal(
        prior,
        [
            PRIOR_POLICY["coast"]["thresholds"][str(h)]
            for h in predictor.INTERMEDIATE
        ],
    )
    future = fits(
        np.vstack((after[:, OTHER], new_day[:, OTHER])),
        np.vstack((y[:, OTHER], day_y[:, OTHER])),
    )
    policy = {
        **dict(zip(predictor.INTERMEDIATE, future.tolist(), strict=True)),
        **dict(zip(LEADS[1:], controls["expanded"].tolist(), strict=True)),
    }
    save(out / "coast-cutoffs.json", policy)
    a, b = ext["wet"].transpose(1, 0, 2)
    np.testing.assert_array_equal(timeline(a[:, ANCHORS], ext["intermediate"][:n]), a)
    np.testing.assert_array_equal(
        timeline(
            blend(a[:, ANCHORS], ext["motion"][:n], slice(None)),
            ext["intermediate"][:n],
        ),
        b,
    )
    truth_y, prev, burst = truth(data, times)
    groups = data["storm"][idx]
    same_storm = np.isin(groups, data["storm"][indices(data["issue"], added)])
    if data["matched_split"][idx].any():
        raise ValueError("Supplement overlaps original matched archive")
    report = {}
    for label, select in (("separate", ~same_storm), ("shared_storm", same_storm)):
        report[label] = evaluate(
            times[select],
            truth_y[select],
            prev[select],
            burst[select],
            groups[select],
            a[select],
            b[select],
            masses(a[select], ext["shares"][select]),
            masses(b[select], ext["shares"][select]),
            controls["expanded"],
            controls,
        )
    # Keep the original issue-time split for comparison. Four issues have targets that overlap the refit storm.
    union = np.r_[data["issue"][data["matched_split"] > 0], times[~same_storm]]
    combined = np.vstack([before, a[~same_storm]])
    changed = np.vstack([after, b[~same_storm]])
    conditional = np.vstack([shares, ext["shares"][~same_storm]])
    report["union"] = evaluate(
        union,
        *truth(data, union),
        data["storm"][indices(data["issue"], union)],
        combined,
        changed,
        masses(combined, conditional),
        masses(changed, conditional),
        controls["expanded"],
        controls,
    )
    old = np.array(
        [PRIOR_POLICY["coast"]["thresholds"][str(t)] for t in range(5, 61, 5)]
    )
    new = np.array([policy[t] for t in range(5, 61, 5)])
    for name, pre, post, labels in (
        ("benchmark", before[split == 1], after[split == 1], y[split == 1]),
        ("prior_fit", before[split == 2], after[split == 2], y[split == 2]),
        ("matched", before, after, y),
        ("union", combined, changed, truth(data, union)[0]),
        ("separate", a[~same_storm], b[~same_storm], truth_y[~same_storm]),
        ("shared_storm", a[same_storm], b[same_storm], truth_y[same_storm]),
    ):
        for key, cols in (("intermediate", OTHER), ("timeline", np.arange(1, 13))):
            results = report.setdefault(key, {})
            results[name] = {
                arm: rates(wet[:, cols] >= cut[cols - 1], labels[:, cols] > 0)
                for arm, wet, cut in (
                    ("current", pre, old),
                    ("motion", post, old),
                    ("lower", pre, new),
                    ("both", post, new),
                )
            }
    # Keep the additional dates out of the four fixed arms even when testing their influence on fitting.
    extended = np.vstack((after[split == 2], b, new_day))
    ext_y = np.vstack((y[split == 2], truth_y, day_y))
    all_cutoffs = fits(extended[:, 1:], ext_y[:, 1:])
    full = fit_archive(
        args.data / VERSION,
        args.prior / "candidate.json",
        data,
        np.r_[
            np.flatnonzero(data["matched_split"] == 2),
            idx,
            indices(data["issue"], added),
        ],
        extended[:, ANCHORS],
        out,
        "sensitivity",
    )
    np.testing.assert_array_equal(all_cutoffs[FUTURE - 1], full)
    test = split == 1
    report["sensitivity"] = {
        "n": len(extended),
        "thresholds": all_cutoffs.tolist(),
        "benchmark": rates(after[test][:, FUTURE] >= full, y[test][:, FUTURE] > 0),
        "hour": rates(after[test, -1] >= full[-1], y[test, -1] > 0),
    }
    save(out / "later.json", report)


def review(args, data, replay, day, motion, experts, out):
    summary = read_json(args.prior / "summary.json")[0]
    controls = {
        k: np.array(summary[k]) for k in ("expanded", "registered", "cutoff_only")
    }
    lower = controls["expanded"]
    path = args.prior / "candidate.json"
    cutoffs = args.prior / "expanded.json.gz"
    judge = prepare(args.data / VERSION, cutoffs, path)
    if judge["status"] != "pending_approval" or judge["candidate"]["model"] != MODEL:
        raise ValueError("Unapproved comparison inputs or losing model")
    save(out / "decision.json", judge)
    np.testing.assert_array_equal(
        [judge["decisions"]["leads"][str(h)]["release_threshold"] for h in LEADS[1:]],
        lower,
    )
    idx = data["matched_split"] > 0
    times, split = data["issue"][idx], data["matched_split"][idx]
    np.testing.assert_array_equal(times, replay["issues"])
    np.testing.assert_array_equal(times, experts["issue"])
    np.testing.assert_array_equal(times, motion["issue"][-len(times) :])
    y, prev, burst = truth(data, times)
    before, bars = replay["direct"], replay["candidate"]
    new = blend(
        before[:, ANCHORS], motion["wet"][-len(times) :][:, [0, 1, 3]], slice(None)
    )
    flows = experts["motion"]
    np.testing.assert_array_equal(timeline(before[:, ANCHORS], flows), before)
    after = timeline(new, flows)
    shares = bars[:, ANCHORS, 1:] / before[:, ANCHORS, None]
    np.testing.assert_allclose(masses(before, shares), bars, rtol=0, atol=1e-14)
    corrected = masses(after, shares)
    corrected[:, ANCHORS] = rescale(bars[:, ANCHORS], before[:, ANCHORS], new)
    submitted = read_json(path)[0]["issues"]
    np.testing.assert_array_equal(times[split == 1], [row[0] for row in submitted])
    np.testing.assert_array_equal(
        corrected[split == 1][:, ANCHORS], [row[1] for row in submitted]
    )
    check_refits(y, split, before, after, day, controls)
    proposed = day["proposed_fit"]
    added = day["issue"][proposed]
    actual_archive = read_archive(cutoffs)[0]["issues"]
    np.testing.assert_array_equal(
        [r[0] for r in actual_archive], np.r_[times[split == 2], added]
    )
    np.testing.assert_array_equal(
        [r[1] for r in actual_archive],
        np.vstack([new[split == 2], day["corrected"][proposed]]),
    )
    groups = data["matched_group"]
    report = {}
    for name, use in (
        ("benchmark", split == 1),
        ("prior_fit", split == 2),
        ("matched", split > 0),
    ):
        report[name] = evaluate(
            times[use],
            y[use],
            prev[use],
            burst[use],
            groups[use],
            before[use],
            after[use],
            bars[use],
            corrected[use],
            lower,
            controls,
        )
    diagnostics = []
    for subset in (1, 2):
        for group in np.unique(groups[(split == subset) & (groups > 0)]):
            use = (split == subset) & (groups == group)
            for arm, (wet, cut) in scenarios(
                before[use][:, FUTURE], after[use][:, FUTURE], lower
            ).items():
                diagnostics.append(
                    {
                        "split": int(subset),
                        "group": int(group),
                        "arm": arm,
                        **rates(wet >= cut, y[use][:, FUTURE] > 0),
                    }
                )
    with (out / "storms.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)
    fit = split == 2
    save(
        out / "held-out.json",
        holdout_fit(
            data,
            day,
            times[fit],
            before[fit][:, FUTURE],
            after[fit][:, FUTURE],
            y[fit][:, FUTURE],
        ),
    )
    save(out / "matched.json", report)
    np.savez_compressed(
        out / "projections.npz", issue=times, wet=after, bars=corrected, shares=shares
    )
    if args.extra is not None:
        with np.load(args.extra) as ext:
            later(args, data, ext, day, controls, before, after, shares, split, y, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("history", "replay", "motion", "experts", "prior", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--week", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if (args.extra is None) != (args.week is None):
        parser.error("Use --week and --extra together")
    for path, digest in (
        (args.replay, DIRECT),
        (args.motion, MOTION),
        (args.experts, EXPERTS),
        (args.prior / "coast-dec29.npz", DAY),
    ):
        if checksum(path) != digest:
            raise ValueError(f"Changed replay evidence at {path.name}")
    with (
        open_history(args.history) as data,
        np.load(args.replay) as replay,
        np.load(args.prior / "coast-dec29.npz") as day,
        np.load(args.motion) as motion,
        np.load(args.experts) as experts,
        run_output(args.output) as out,
    ):
        review(args, data, replay, day, motion, experts, out)
