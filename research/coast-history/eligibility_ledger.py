"""Join private audit evidence by UTC issue without modifying the Coast archive."""

import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from eligibility import ANCHORS, R, checksum, dry_boundary, overlap
from transfer import clusters

ISSUED = "67c08ba6a075ef987266aa90f6fa69e5e28e2fadbdc9f117d8f96ef20d774367"
DAY = "dce27c63e399987d267a7c35e9aef342d951f0f954a0b73741c1bbbeeb388533"


def read(path, utc=False):
    result = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (
                int(datetime.fromisoformat(row["issue_utc"]).timestamp())
                if utc
                else int(row["issue"])
            )
            if key in result or key % 300:
                raise ValueError(f"Duplicate or off-schedule issue in {path.name}")
            result[key] = row
    return result


def verify(keys, expected, label):
    if set(keys) != set(expected):
        raise ValueError(f"Unexpected issue membership for {label}")


def prior_use(root):
    sys.path.insert(0, str(R / "72-five-minute"))
    from issued72 import issued

    path = root / "issued.gz"
    if checksum(path) != ISSUED:
        raise ValueError("Unverified issued history")
    issues, targets = set(), set()
    for panel in issued(path)[1].values():
        issues.update(panel.issue)
        times = panel.issue[:, None] + 300 * np.arange(13)
        targets.update(times[panel.label >= 0])
    return issues, targets


def iso(t):
    return datetime.fromtimestamp(int(t), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def evidence(key, row, aux, receipts):
    if key in receipts:
        return receipts[key]["status"]
    if key in aux:
        missing = aux[key]["missing"].split("|") if aux[key]["missing"] else []
        if row["calendar"] == "training_period":
            if row["coverage_targets"] != "True":
                missing.append("coverage_minutes")
            if not missing:
                return "training_inventory_review"
        elif row["clock"] != "True":
            missing.insert(0, "collection_record")
        if not missing:
            raise ValueError("Unreviewed full-input issue")
        return "missing " + ", ".join(missing)
    if row["calendar"] == "april_guard":
        return "split_guard"
    if row["complete"] != "True":
        return "incomplete_targets"
    if row["late"] == "True":
        return "late_radar"
    if row["archive"] == "True":
        return "unknown_radar_receipt"
    raise ValueError("Unclassified issue")


def storm_overlap(issues, ticks, epoch, proposal):
    centers = (issues[:, None] - epoch) // 60 + ANCHORS
    if centers.min() < 0 or centers.max() >= len(ticks):
        raise ValueError("Storm check outside gauge history")
    mm = np.where(ticks >= 0, ticks / 10, np.nan)
    groups, _ = clusters(mm, centers.ravel(), epoch // 60)
    groups = groups.reshape(centers.shape)
    used = groups[np.isin(issues, list(proposal))]
    return np.isin(groups, used[used > 0]).any(axis=1)


def ledger(history, phase72, day, root):
    report = json.loads(Path(__file__).with_name("eligibility.json").read_bytes())
    if report != json.loads((root / "eligibility.json").read_bytes()):
        raise ValueError("Changed coverage evidence")
    if checksum(history) != report["history_sha256"] or checksum(day) != DAY:
        raise ValueError("Unverified history or December 29 proposal")
    with np.load(history, allow_pickle=False) as d:
        t, role, y, storms = (d[k] for k in ("issue", "matched_split", "y", "storm"))
        used = role > 0
        used[d["regional_index"]] = True
        used[d["coast_index"]] = True
        train = np.zeros_like(used)
        train[d["coast_index"][~d["coast_test"]]] = True
        ticks, epoch = d["gauge_tick"], int(d["gauge_start"])
        timing = d["timing"]
    base = read(root / "issues.csv")
    verify(base, t[~used], "additions")
    regional = read(root / "regional/issues.csv")
    verify(regional, t, "regional")
    verify(
        [k for k, r in regional.items() if r["added"] == "True"],
        base,
        "regional additions",
    )
    controls = read(root / "aux/keys.csv", True)
    verify(
        [k for k, r in controls.items() if r["group"] == "control"],
        t[role == 1],
        "controls",
    )
    aux = {k: v for k, v in controls.items() if v["group"] != "control"}
    training = read(root / "aux/train.csv", True)
    verify(
        training,
        [k for k, v in base.items() if v["calendar"] == "training_period"],
        "training",
    )
    verify(
        aux,
        [k for k, v in base.items() if v["calendar"].startswith("benchmark_")],
        "evaluation",
    )
    aux.update(training)
    receipts = read(root / "receipts/status.csv")
    verify(receipts, t[t > max(t[role == 2])], "receipt audit")
    eligible = {
        k for k, r in receipts.items() if r["status"] == "cutoff_replay_eligible"
    }
    publication = read(root / "receipts/publication.csv")
    verify(publication, receipts, "published routes")
    station = read(root / "receipts/raw.csv")
    verify(station, eligible, "station replay")
    verify(
        eligible,
        t[(t > max(t[role == 2])) & (timing == "on_time") & (y >= 0).all(1)],
        "on-time complete",
    )
    prior_issues, prior_targets = prior_use(phase72)
    with np.load(day, allow_pickle=False) as d:
        inspected = set(d["issue"])
        proposal = set(d["issue"][d["proposed_fit"]])
        proposal_targets = {k + h * 60 for k in proposal for h in ANCHORS[1:]}
    proposal_groups = set(storms[np.isin(t, list(proposal)) & (storms > 0)])
    if not proposal <= eligible:
        raise ValueError("Missing December 29 proposal issues")
    selected = np.isin(t, list(eligible))
    shared_storm = storm_overlap(t[selected], ticks, epoch, proposal)
    remaining = y[selected, 1:][~shared_storm]
    print(
        "Exclude proposal storms at issue or target time",
        int(shared_storm.sum()),
        "remaining issues, wet and Heavy+ pairs",
        len(remaining),
        int((remaining > 0).sum()),
        int((remaining >= 3).sum()),
    )
    last = max(
        k
        for k, r in regional.items()
        if any(r[f"release_{h}"] == "True" for h in ANCHORS[1:])
    )
    boundary = dry_boundary(ticks, epoch, last)
    shared = overlap(t, storms, train)
    train_inputs = {
        k
        for k, a in training.items()
        if not a["missing"] and base[k]["coverage_targets"] == "True"
    }
    if len(train_inputs) != 12:
        raise ValueError("Training coverage changed")
    records = []
    for i in np.flatnonzero(~used):
        key = t[i]
        r = base[key]
        if key in aux:
            a = aux[key]
            if (a["clock"] or "unrecorded") != r["schedule"] or (
                a["indexed"] == "1"
            ) != (r["inventory"] == "True"):
                raise ValueError("Source membership disagreement")
        if key in receipts and (
            receipts[key]["radar"] != timing[i]
            or int(receipts[key]["complete"]) != (y[i] >= 0).all()
        ):
            raise ValueError("Receipt gates disagree")
        row = dict(issue_utc=iso(key), evidence=evidence(key, r, aux, receipts), **r)
        if int(r["storm"]) != storms[i] or int(r["heavy"]) != (y[i, 1:] >= 3).sum():
            raise ValueError("Stale history row")
        row["wet_future"] = int((y[i, 1:] > 0).sum()) if (y[i, 1:] >= 0).all() else ""
        for prefix, source in (
            ("aux", aux),
            ("regional", regional),
            ("receipt", receipts),
            ("collector", station),
            ("published", publication),
        ):
            if key in source:
                row.update(
                    {
                        prefix + "_" + k: v
                        for k, v in source[key].items()
                        if k not in ("issue", "issue_utc")
                    }
                )
        row.update({k + "_train": v[i] for k, v in shared.items()})
        row.update(
            prior_issued_issue=key in prior_issues,
            prior_issued_targets=sum(
                key + 60 * h in prior_targets for h in ANCHORS[1:]
            ),
            training_replay_candidate=key in train_inputs,
            dec29_review=key in inspected,
            dec29_proposal_targets=sum(
                key + 60 * h in proposal_targets for h in ANCHORS[1:]
            ),
            dec29_proposal_storm=storms[i] in proposal_groups,
            dec29_fit_proposal=key in proposal,
            after_history_guard=key > last + 1865 * 60,
            after_dry_guard=key >= boundary,
        )
        records.append(row)
    pool = [r for r in records if int(r["issue"]) in eligible]
    verify([int(r["issue"]) for r in pool], eligible, "joined receipts")
    if sum(int(r["heavy"]) for r in pool) != 35 or len(pool) != 1501:
        raise ValueError("Unexpected receipt coverage")
    matched = [r for r in pool if r["published_route"] == "matched"]
    if len(matched) != 1450 or sum(int(r["heavy"]) for r in matched) != 30:
        raise ValueError("Unexpected archived station use")
    fields = list(dict.fromkeys(k for row in records for k in row))
    for name, rows in (
        ("eligibility", records),
        ("focus", [r for r in records if r["calendar"] == "benchmark_extension"]),
    ):
        with (root / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(
        "Prior regional release ends", iso(last), "dry separation from", iso(boundary)
    )
    for guard in (
        None,
        "regional_after_guard",
        "after_history_guard",
        "after_dry_guard",
    ):
        chosen = [r for r in pool if guard is None or str(r[guard]) == "True"]
        strict = [
            r
            for r in chosen
            if r["collector_station_features"] == r["collector_gauge_reference"] == "1"
        ]
        for name, subset in (("stored", chosen), ("reconstructed", strict)):
            print(
                guard,
                name,
                len(subset),
                {
                    k: sum(int(r[k]) for r in subset)
                    for k in (
                        "wet_future",
                        "heavy",
                        "receipt_collector_complete_hour",
                        "dec29_proposal_storm",
                        "dec29_proposal_targets",
                        "burst",
                        "prior_issued_issue",
                        "prior_issued_targets",
                        "dec29_review",
                        "dec29_fit_proposal",
                    )
                },
            )


if __name__ == "__main__":
    ledger(*map(Path, sys.argv[1:]))
