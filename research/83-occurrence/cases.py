"""Local case ledger, provenance, event grouping and forecast timing."""

import json
from datetime import UTC, datetime

import numpy as np
from diagnostics import episode_ids, write
from occurrence_data import RATE_CLASSES, ROLES, F


def utc(t):
    return datetime.fromtimestamp(int(t), UTC).strftime("%Y-%m-%d %H:%M:%S")


def inputs(d, o):
    with (
        np.load(o / "radar.npz") as r,
        np.load(o / "experts.npz") as e,
        np.load(o / "radar_work/backward.npz") as b,
    ):
        for data in (e, r, b):
            np.testing.assert_array_equal(d.issue, data["issue"])
        np.testing.assert_array_equal(r["receipts"], d.received)
        trace = b["trace"]
        clear = (trace[:, :, :, 5] == 0) & (trace[:, :, :, 0] >= d.issue[:, None, None])
        complete = np.stack([np.isfinite(trace[:, j, k + 2, 0]) for j, k in enumerate(F)], 1)
        emergence = (clear[:, :, 1:] & clear[:, :, :-1]).any(-1) & (trace[:, :, 0, 3] >= 5)
        d.development = np.where(complete, emergence.astype(float), np.nan)
        d.e = dict(e)
        d.r = dict(r)
        origin = np.stack([trace[:, j, k + 2] for j, k in enumerate(F)], axis=1)
        d.drift = np.hypot(origin[:, :, 1] - r["source_dx"], origin[:, :, 2] - r["source_dy"])


def episodes(d, out):
    ids = episode_ids(d)
    heavy = d.y[:, F] >= 3
    targets = d.target[:, F]
    alerts = d.call[:, F]
    rows = []
    timing = []
    for split, name in enumerate(ROLES, 1):
        use = d.split == split
        for gap in [5, 15, 30, 60]:
            event = episode_ids(d, gap)[:, F]
            records = []
            for eid in np.unique(event[heavy & use[:, None]]):
                sub = (event == eid) & heavy
                t = targets[sub]
                first = t.min()
                sig = sub & alerts
                records.append(
                    {
                        "role": name,
                        "gap": gap,
                        "episode": eid,
                        "storm": d.storm[sub.any(1)][0],
                        "first_utc": utc(first),
                        "last_utc": utc(t.max()),
                        "targets": len(set(t)),
                        "windows": sub.sum(),
                        "misses": (sub & ~alerts).sum(),
                        "warned_times": len(set(targets[sig])),
                        "earliest_lead_to_first_sampled_heavy_min": (first - np.min(d.issue[sig.any(1)]))
                        // 60
                        if sig.any()
                        else None,
                        "warned_first": bool((sig & (targets == first)).any()),
                        "detected": bool(sig.any()),
                    }
                )
            rows.extend(records)
            print(
                name,
                "gap",
                gap,
                len(records),
                sum(x["detected"] for x in records),
                sum(x["warned_first"] for x in records),
            )
        for t in np.unique(targets[use[:, None] & heavy]):
            m = targets == t
            leads = np.broadcast_to(F * 5, m.shape)
            timed = (d.target == t) & (np.arange(13) > 0)
            valid = d.call & timed
            timing.append(
                dict(
                    role=name,
                    target=utc(t),
                    event=ids[d.target == t][0],
                    any_miss=(m & ~alerts).any(),
                    available=m.sum(),
                    max_available=leads[m].max(),
                    first_anchor=leads[m & alerts].max() if (m & alerts).any() else None,
                    first_all_leads=((t - d.issue[valid.any(1)].min()) // 60) if valid.any() else None,
                    **{
                        f"p{h * 5}": d.p[d.target[:, h] == t, h][0] if (d.target[:, h] == t).any() else None
                        for h in F
                    },
                )
            )
        cases = [x for x in timing if x["role"] == name]
        common = [x for x in cases if x["available"] == 3]
        print(
            name,
            "targets,unwarned,all-lead unwarned,common,common calls",
            len(cases),
            sum(x["first_anchor"] is None for x in cases),
            sum(x["first_all_leads"] is None for x in cases),
            len(common),
            [sum(x[f"p{j * 5}"] >= d.cut[j] for x in common) for j in F],
        )
    write(out / "episodes.csv", rows)
    write(out / "targets.csv", timing)


def nearest_offset(probs, cut, j):
    candidates = [(k - j) * 5 for k in range(max(1, j - 2), min(13, j + 3)) if probs[k] >= cut[k]]
    return min(candidates, key=abs) if candidates else None


def ledger(d, o):
    e, r = d.e, d.r
    rows = []
    event = episode_ids(d)
    receipts = [json.loads(s) for s in (o / "receipts.jsonl").read_text().splitlines()]
    issued = {(r["product"].split("_")[1], r["issued"]): r for r in receipts}
    current = [
        r for r in receipts if r["product"] == "production_champion" and r["model"] == "quarter82_spatial"
    ]
    for slot in (current, current[1:]):
        print(
            "local publication",
            len(slot),
            sum(x["matched"] for x in slot),
            np.percentile([x["published_at"] - x["issued"] for x in slot], [0, 50, 90, 95, 100]),
        )
    print("confirmed scan delay", np.percentile((d.received - d.scan)[d.split == 2, -1], [0, 50, 90, 100]))
    gy, gx = np.mgrid[-12:13, -12:13]
    disk = np.hypot(gx, gy)
    for i, t in enumerate(d.issue):
        for k, j in enumerate(F):
            target = d.target[i, j]
            depth = d.win[i, j]
            heavy = d.y[i, j] >= 3
            call = d.call[i, j]
            p = d.p[i, j]
            threshold = d.cut[j]
            offset = (target - d.start) // 60
            publication = {}
            for key in ("coast", "champion", "grid"):
                if (key, t) in issued:
                    record = issued[key, t]
                    for attr in ("published_at", "archived_at", "model", "matched"):
                        if attr in record and (attr != "matched" or key == "champion"):
                            publication[key + "_" + attr] = record[attr]
            old = d.gauge[(t - d.start) // 60 + np.arange(-60, 1)]
            gauge_index = (t - d.start) // 60 + np.arange(-120, 1)
            received = d.gauge_received[gauge_index]
            known = np.flatnonzero((received >= 0) & (received <= t))
            radar = {
                key: (arr[i] if arr.ndim == 1 else arr[i, k])
                for key, arr in r.items()
                if arr.shape in ((len(d.issue),), (len(d.issue), 3)) and key != "issue"
            }
            probabilities = {key: arr[i, k] for key, arr in e.items() if arr.shape == (len(d.issue), 3)}
            field = e["fields"][i, k + 1]
            peak = 2 * max(depth[a : a + 3].sum() for a in range(3))
            support = (
                "point"
                if radar["point"] >= 0.5
                else "near"
                if radar["nearby"] >= 0.5
                else "time"
                if radar["timing"] >= 0.5
                else "outer"
                if radar["nearest"] <= 12
                else "weak"
            )
            row = dict(
                role=ROLES[d.split[i] - 1],
                issue=utc(t),
                target=utc(target),
                lead=j * 5,
                storm=d.storm[i],
                group=d.group[i],
                episode=event[i, j] if event[i, j] > 0 else None,
                sequence_mm=" ".join(map(str, depth / 10)),
                peak_mmh=peak,
                category=RATE_CLASSES[d.y[i, j]],
                heavy=heavy,
                burst=d.burst[i, j],
                previous=RATE_CLASSES[d.prev[i, j]],
                issue_class=RATE_CLASSES[d.y[i, 0]],
                tips_prior_hour=old[:-1].sum() / 10 if (old[:-1] >= 0).all() else None,
                result=("heavy" if heavy else "other wet" if peak else "dry")
                + (" signal" if call else " silent"),
                p=p,
                threshold=threshold,
                shortfall=threshold - p,
                call=call,
                p_heavy=d.bars[i, j, 3:].sum(),
                conditional_heavy=d.bars[i, j, 3:].sum() / p if p else None,
                **probabilities,
                station_crossed=bool(e["station"][i, k] >= threshold),
                regional_crossed=bool(e["regional"][i, k] >= threshold),
                motion_removed=bool(e["phase51"][i, k] >= threshold > e["station"][i, k]),
                aux_absent=" ".join(
                    str(n) for n, b in zip(e["aux_names"], e["aux_absent"][i, k], strict=True) if b
                ),
                observed_origin_drift_px=d.drift[i, k],
                **{
                    f"seed_{seed}_{outcome}": e["neural_classes"][i, k // 2, seed, ix]
                    for seed in range(3)
                    for ix, outcome in enumerate(["dry", "onset", "clear", "continue"])
                    if k != 1
                },
                **{f"p_{h * 5}": d.p[i, h] for h in range(13)},
                grid=e["grid"][i, k + 1],
                grid_max5=field[disk <= 5].max(),
                grid_max12=field[disk <= 12].max(),
                **{str(n): v for n, v in zip(e["member_names"], e["members"][i, k], strict=True)},
                **radar,
                support=support,
                development=d.development[i, k],
                nearest_signal_minutes=nearest_offset(d.p[i], d.cut, j),
                scan_status=d.timing[i],
                scan_received_utc=" ".join(str(int(z)) for z in d.received[i]),
                gauge_recent_age_min=120 - known[-1] if len(known) else None,
                **publication,
                context_m30_to_p30_mm=" ".join(
                    str(z / 10) if z >= 0 else "NA" for z in d.gauge[offset - 30 : offset + 31]
                ),
            )
            rows.append(
                {
                    k: (None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v)
                    for k, v in row.items()
                }
            )
    write(o / "windows.csv", rows)
    write(o / "misses.csv", [x for x in rows if x["heavy"] and not x["call"]])
    features = [
        "p",
        "p_heavy",
        "conditional_heavy",
        "phase43",
        "phase47",
        "phase49",
        "phase51",
        "station",
        "regional",
        "grid",
        "grid_max5",
        "speed_kmh",
        "separation",
        "spread",
        "point",
        "pure",
        "ensemble",
        "growth",
        "local_growth",
        "nearby",
        "timing",
        "peak_rank",
        "obs_rank",
        "nearest_now",
        "gauge_recent_age_min",
    ]
    groups = []
    for name in ROLES:
        for h in F * 5:
            for key in sorted({x["result"] for x in rows}):
                cases = [x for x in rows if x["role"] == name and x["lead"] == h and x["result"] == key]
                if not cases:
                    continue
                group = {"role": name, "lead": h, "result": key, "n": len(cases)}
                for col in features:
                    vals = [x[col] for x in cases if x[col] is not None]
                    group[col] = np.mean(vals) if vals else None
                    group[col + "_n"] = len(vals)
                groups.append(group)
    write(o / "strata.csv", groups)
    return rows
