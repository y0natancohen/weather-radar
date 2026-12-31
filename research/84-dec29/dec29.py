"""Pair archived Coast forecasts with gauge truth and test a motion correction offline."""

import csv
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from candidate84 import MODEL, correct
from capture import START, STOP

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "coast-benchmark"), str(R / "76-station-calibration")]
from coast_data import open_history
from decisions import best_threshold, counts
from promote import prepare
from rain_target import rate_labels
from replay_station import paired
from rps_score import CONTRACT, LEADS, VERSION, benchmark_parser, compare, read_json
from run_output import run_output
from score import checksum

DIRECT = "f41cd3abcdaf653804399076dd41c9990cf06241e1d1b1480abf460e44e263ff"
ARCHIVE = "490ee159352f551cc0dfadddaac22835764ea7c9bcbb3b46662515d0b9f9f253"
ZONE = ZoneInfo("Asia/Jerusalem")
ANCHORS = np.array(LEADS) // 5


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n")


def indices(keys, wanted):
    positions = np.searchsorted(keys, wanted)
    if np.any(positions == len(keys)) or not np.array_equal(keys[positions], wanted):
        raise ValueError("Unmatched Coast issue")
    return positions


def blend(wet, motion, matched):
    if motion.shape != wet[:, 1:].shape or any(not np.all((a >= 0) & (a <= 1)) for a in (wet, motion)):
        raise ValueError("Invalid anchor probabilities")
    result = wet.copy()
    result[matched, 1:] = correct(wet[matched, 1:], motion[matched])
    return result


def rescale(bars, original, corrected):
    np.testing.assert_array_equal(bars[:, :, 0], 1 - original)
    np.testing.assert_array_equal(original[:, 0], corrected[:, 0])
    if np.any(original[:, 1:] == 0):
        raise ValueError("No conditional intensity at zero wet probability")
    result = bars.copy()
    result[:, 1:, 0] = 1 - corrected[:, 1:]
    result[:, 1:, 1:] *= (corrected[:, 1:] / original[:, 1:])[:, :, None]
    return result


def thresholds(policy, matched):
    return np.array([policy["coast" if matched and h else "grid"]["thresholds"][str(h)] for h in LEADS])


def archive_rows(history, rows):
    times = np.array([r["issue"] for r in rows])
    if (
        times.dtype.kind not in "iu"
        or np.any(np.diff(times) <= 0)
        or np.any(times % 300)
        or times.min() < START - 3600
        or times.max() >= STOP
    ):
        raise ValueError("Unexpected archive schedule")
    pub = np.array([r["published"] for r in rows])
    if not np.all((times <= pub) & (pub < times + 300)):
        raise ValueError("Publication outside issue slot")
    index = indices(history["issue"], times)
    if np.any(history["matched_split"][index]) or np.any(history["y"][index] < 0):
        raise ValueError("Overlap with matched history or missing label")
    policies = {}
    for version in ("v6", "v7"):
        config = read_json(R / f"unified/champion-{version}.json")[0]
        policies[config["model"]] = read_json(R / f"unified/thresholds-{version}.json")[0]
    cuts = np.array([thresholds(policies[r["model"]], r["matched"]) for r in rows])
    return {
        "issue": times,
        "history_index": index,
        "published": pub,
        "timing": history["timing"][index],
        "model": np.array([r["model"] for r in rows]),
        "matched": np.array([r["matched"] for r in rows]),
        "y": history["y"][index],
        "wet": np.array([r["wet"] for r in rows]),
        "issued_cut": cuts,
    }


def fit_archive(bench, submission, history, idx, wet, out, name):
    stamps = history["issue"][idx]
    ticks = history["ticks"][idx]
    if (ticks < 0).any():
        raise ValueError("Incomplete verification minutes")
    minutes = {}
    for t, row in zip(stamps.tolist(), ticks.tolist(), strict=True):
        for offset, value in enumerate(row, -2):
            if minutes.setdefault(t + offset * 60, value / 10) != value / 10:
                raise ValueError("Conflicting gauge observations")
    archive = {
        "model": MODEL,
        "target_id": CONTRACT["target_id"],
        "leads": list(LEADS),
        "benchmark_sha256": checksum(submission),
        "holdout_start": None,
        "issues": list(zip(stamps.tolist(), wet.tolist(), strict=True)),
        "minutes": sorted(minutes.items()),
    }
    path = out / f"{name}.json.gz"
    path.write_bytes(gzip.compress(json.dumps(archive, allow_nan=False).encode(), mtime=0))
    decision = prepare(bench, path, submission)
    save(out / f"{name}.json", decision)
    if decision["status"] != "pending_approval":
        raise ValueError("Candidate failed the official review")
    return [decision["decisions"]["leads"][str(h)]["release_threshold"] for h in LEADS[1:]]


def eligible_rows(day):
    return (
        day["matched"] & (day["timing"] == "on_time") & (day["issue"] >= START) & (day["issue"] + 3600 < STOP)
    )


def decisions_by_issue(labels, wet, cuts):
    calls = wet[:, 1:] >= cuts
    future = labels[:, 1:]
    report = counts(list(zip(calls.ravel().tolist(), (future > 0).ravel().tolist(), strict=True)), 0.5)
    report["heavy_missed"] = int(((future >= 3) & ~calls).sum())
    return report


def evaluate(history, day, motion, replay, bench, out):
    split = history["matched_split"]
    historical = np.flatnonzero(split > 0)
    times = history["issue"][historical]
    np.testing.assert_array_equal(replay["issues"], times)
    before = replay["direct"][:, ANCHORS]
    base = replay["candidate"][:, ANCHORS]
    # The archived +55 combines linear interpolation and motion in equal parts.
    linear = (1 - 25 / 30) * before[:, 2] + (25 / 30) * before[:, 3]
    np.testing.assert_allclose((linear + motion[:, 2]) / 2, replay["direct"][:, 11], rtol=0, atol=1e-12)
    wet = blend(before, motion[:, [0, 1, 3]], slice(None))
    bars = rescale(base, before, wet)
    test = split[historical] == 1
    fit = historical[~test]
    native = read_json(bench / "benchmark.json")[0]["incumbent"]["issues"]
    np.testing.assert_array_equal([r[1] for r in native], base[test])
    submission = out / "candidate.json"
    save(
        submission,
        dict(CONTRACT, model=MODEL, issues=list(zip(times[test].tolist(), bars[test].tolist(), strict=True))),
    )
    review = compare(bench, submission)
    if review["verdict"] != "REVIEW":
        raise ValueError("Retain incumbent")
    y = history["y"][historical[test]]
    truth = y[:, :, None] <= np.arange(4)
    losses = [((v[test].cumsum(2)[:, :, :4] - truth) ** 2).mean((1, 2)) for v in (base, bars)]
    uncertainty = paired(losses[1] - losses[0], history["matched_group"][test])
    original = fit_archive(bench, submission, history, fit, wet[~test], out, "registered")
    eligible = day["proposed_fit"]
    extended = np.r_[fit, day["history_index"][eligible]]
    expanded = fit_archive(
        bench,
        submission,
        history,
        extended,
        np.vstack([wet[~test], day["corrected"][eligible]]),
        out,
        "expanded",
    )
    unchanged = np.vstack([before[~test], day["wet"][eligible]])
    truth = history["y"][extended] > 0
    cutoff_only = [
        best_threshold(list(zip(unchanged[:, j].tolist(), truth[:, j].tolist(), strict=True)))
        for j in range(1, 4)
    ]
    current = thresholds(read_json(R.parent / "serving/thresholds.json")[0], True)[1:]
    panels = {}
    for name, sel in (("benchmark", test), ("prior_fit", ~test)):
        labels = history["y"][historical[sel]]
        panels[name] = {
            "current": decisions_by_issue(labels, before[sel], current),
            "registered": decisions_by_issue(labels, wet[sel], original),
            "expanded": decisions_by_issue(labels, wet[sel], expanded),
        }
    return {
        "previous_decisions": panels,
        "cutoff_only": cutoff_only,
        "incumbent": review["incumbent"]["rps"],
        "candidate": review["candidate"]["rps"],
        "uncertainty": uncertainty,
        "registered": original,
        "expanded": expanded,
    }


def target_rows(history, day, result):
    policy = read_json(R.parent / "serving/thresholds.json")[0]
    cuts = np.array([thresholds(policy, m) for m in day["matched"]])
    calls = {"archived": day["wet"] >= day["issued_cut"], "current": day["wet"] >= cuts}
    for name in ("registered", "expanded", "cutoff_only"):
        proposed = cuts.copy()
        proposed[day["matched"], 1:] = result[name]
        calls[name] = day["wet" if name == "cutoff_only" else "corrected"] >= proposed
    times = np.arange(START, STOP, 300)
    y = rate_labels(history["gauge_tick"] / 10, (times - int(history["gauge_start"])) // 60)
    if (y < 0).any():
        raise ValueError("Missing centered day label")
    lookup = {t: i for i, t in enumerate(day["issue"])}
    for target, label in zip(times.tolist(), y.tolist(), strict=True):
        for j, lead in enumerate(LEADS):
            issue = target - lead * 60
            row = {
                "target_local": datetime.fromtimestamp(target, ZONE).isoformat(),
                "issue": issue,
                "lead": lead,
                "observed": label,
                "status": "missing",
            }
            if issue in lookup:
                i = lookup[issue]
                if label != day["y"][i, j]:
                    raise ValueError("Misaligned day label")
                row.update(
                    status="matched" if day["matched"][i] else "grid",
                    radar=day["timing"][i],
                    published=day["published"][i],
                    wet=day["wet"][i, j],
                    corrected=day["corrected"][i, j],
                    **{k: int(v[i, j]) for k, v in calls.items()},
                )
            yield row


def distinct_targets(rows):
    result = {}
    for scope in ("all", "on_time"):
        available = [
            r
            for r in rows
            if r["lead"] and r["status"] != "missing" and (scope == "all" or r["radar"] == scope)
        ]
        wet = {r["target_local"] for r in available if r["observed"]}
        stats = {"wet": len(wet)}
        for method in ("archived", "current", "registered", "expanded", "cutoff_only"):
            calls = {r["target_local"] for r in available if r[method]}
            stats[method] = {"hits": len(calls & wet), "false_alarms": len(calls - wet)}
        result[scope] = stats
    return result


def summary(rows):
    result = {}
    for h in LEADS:
        available = [r for r in rows if r["lead"] == h and r["status"] != "missing"]
        missing = [r for r in rows if r["lead"] == h and r["status"] == "missing"]
        stats = {"missing": len(missing), "missing_wet": sum(r["observed"] > 0 for r in missing)}
        for name in ("archived", "current", "registered", "expanded", "cutoff_only"):
            for suffix, sample in (
                ("", available),
                ("_on_time", [r for r in available if r["radar"] == "on_time"]),
            ):
                score = counts([(r[name], r["observed"] > 0) for r in sample], 0.5)
                score["heavy_missed"] = sum(r["observed"] >= 3 and not r[name] for r in sample)
                stats[name + suffix] = score
        for field in ("wet", "corrected"):
            stats[field + "_brier"] = float(
                np.mean([(r[field] - (r["observed"] > 0)) ** 2 for r in available])
            )
        result[h] = stats
    return result


def run(args, history, replay, projection, out):
    if checksum(args.capture) != ARCHIVE or checksum(args.replay) != DIRECT:
        raise ValueError("Changed forecast archive")
    day = archive_rows(history, read_json(args.capture)[0])
    issue = history["issue"]
    daily = issue[(issue >= START - 3600) & (issue < STOP)]
    np.testing.assert_array_equal(projection["issue"], np.r_[daily, issue[history["matched_split"] > 0]])
    p = projection["wet"]
    day["motion"] = p[indices(daily, day["issue"])][:, [0, 1, 3]]
    day["corrected"] = blend(day["wet"], day["motion"], day["matched"])
    day["proposed_fit"] = eligible_rows(day)
    result = evaluate(history, day, p[len(daily) :], replay, args.data / VERSION, out)
    rows = list(target_rows(history, day, result))
    with (out / "targets.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    gauge = history["gauge_tick"]
    start = (START - int(history["gauge_start"])) // 60
    depths = gauge[start + 1 : start + 1441]
    if depths.size != 1440 or (depths < 0).any():
        raise ValueError("Incomplete local gauge day")
    digest = checksum(args.history)
    np.savez_compressed(
        out / "coast-dec29.npz", **day, history_sha256=digest, leads=LEADS, target_id=CONTRACT["target_id"]
    )
    save(
        out / "summary.json",
        dict(
            **result,
            scores=summary(rows),
            distinct=distinct_targets(rows),
            mm=int(depths.sum()) / 10,
            history_sha256=digest,
            capture_sha256=ARCHIVE,
            motion_sha256=checksum(args.projection),
            issued=len(day["issue"]),
            matched=int(day["matched"].sum()),
            added=int(day["proposed_fit"].sum()),
        ),
    )


if __name__ == "__main__":
    parser = benchmark_parser(__doc__)
    for arg in ("history", "capture", "replay", "projection", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    with (
        open_history(args.history) as history,
        np.load(args.replay) as replay,
        np.load(args.projection) as projection,
        run_output(args.output) as out,
    ):
        run(args, history, replay, projection, out)
