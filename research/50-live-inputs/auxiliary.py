"""Prospective Coast calibration and auxiliary-source ablations."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import math
import time
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
import prospective as p
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit

GROUPS = {
    "metar": ("relative_humidity", "visibility", "wind", "rain_code"),
    "infrared": ("coast_brightness", "change_30min"),
    "gfs": tuple(
        f"{loc}_{v}"
        for loc in ("onshore", "offshore")
        for v in (
            "precipitation",
            "relative_humidity_2m",
            "wind_speed_10m",
            "cape",
            "cloud_cover_low",
        )
    ),
    "sounding": ("rh850", "wind850"),
}
ARMS = {
    "calibration": (),
    "full": tuple(GROUPS),
    **{"without_" + k: tuple(g for g in GROUPS if g != k) for k in GROUPS},
}
PACKETS = "coast-auxiliary-inputs-v1"
CHAMPION = "coast_learned_eight_group_blend"
PENALTY = 8.0


def champion(store, issue, read_at):
    packet = store.get_issue("production_coast", issue)
    if packet is None:
        return None
    receipt = packet["archived_at"]
    if (
        packet["issue_time"] != issue
        or packet["model"] != CHAMPION
        or packet["station"] != "coast"
        or type(receipt) not in (int, float)
        or not math.isfinite(receipt)
        or receipt < issue
    ):
        raise ValueError("Invalid production Coast receipt")
    if receipt > read_at or receipt >= issue + p.SLOT:
        return None
    values = {str(r["lead_minutes"]): r["wet_probability"] for r in packet["leads"]}
    if (
        len(packet["leads"]) != len(p.LEADS)
        or set(values) != {str(h) for h in p.LEADS}
        or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values.values())
    ):
        raise ValueError("Invalid production Coast probabilities")
    return {"model": CHAMPION, "captured_at": receipt, "probability": values}


def revisions(db, source, key, start, end, issue, limit):
    return db.execute(
        "SELECT observed,received,id,value FROM revision WHERE id IN "
        "(SELECT MAX(id) FROM revision WHERE source=? AND key=? AND observed BETWEEN ? AND ? "
        "AND received<=? GROUP BY observed) ORDER BY observed DESC LIMIT ?",
        (source, key, start, end, issue, limit),
    ).fetchall()


@lru_cache(maxsize=160)
def brightness(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Infrared tile checksum mismatch")
    with Image.open(io.BytesIO(data)) as im:
        if im.size != (160, 112):
            raise ValueError("Unexpected IR footprint")
        x = round((34.7588 - 33.75) * 160 / 1.6 - 0.5)
        y = round((32.65 - 32.058) * 112 / 1.1 - 0.5)
        region = np.array(im.convert("RGBA").crop((x - 1, y - 1, x + 2, y + 2)))
        valid = region[:, :, 3] == 255
        return float(region[:, :, 0][valid].mean() / 255) if valid.sum() >= 5 else None


def bounded(value, scale, maximum=2):
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError("Invalid auxiliary measurement")
    return min(maximum, max(0.0, float(value) / scale))


def features(store, issue):
    values = {g: [None] * len(names) for g, names in GROUPS.items() if g != "gfs"}
    references = []
    gfs = {}
    with store.revision_lock(fcntl.LOCK_SH), closing(store.connect()) as db:
        db.execute("BEGIN")

        def get(group, key, first, last, limit=1):
            result = []
            for obs, receipt, row_id, raw in revisions(
                db, group, key, first, last, issue, limit
            ):
                references.append(
                    {
                        "source": group,
                        "key": key,
                        "observed": obs,
                        "received": receipt,
                        "revision": row_id,
                    }
                )
                result.append((obs, json.loads(raw)))
            return result

        reports = get("metar", "LLBG", issue - 120 * 60, issue - 20 * 60)
        if reports:
            a = reports[0][1]
            values["metar"] = [
                bounded(a["relh"], 100),
                bounded(a["vsby"], 10),
                bounded(a["sknt"], 20),
                bounded(a["rain"], 1),
            ]
        latest_ir = (issue - 1800) // 1800 * 1800
        ir = {}
        for stamp, value in get(
            "infrared", "mtg_fd:ir105_hrfi", latest_ir - 1800, latest_ir, 2
        ):
            ir[stamp] = brightness(store.tile_path(value), value)
        now, prev = ir.get(latest_ir), ir.get(latest_ir - 1800)
        values["infrared"] = [
            now,
            now - prev if now is not None and prev is not None else None,
        ]

        upper = get("sounding", "40179", issue - 22 * 3600, issue - 210 * 60)
        if upper:
            rows = upper[0][1]["profile"]
            levels = [
                r
                for r in rows
                if r["pressure_hPa"].strip()
                and abs(float(r["pressure_hPa"]) - 850) <= 10
            ]
            if levels:
                row = min(levels, key=lambda r: abs(float(r["pressure_hPa"]) - 850))
                values["sounding"] = [
                    bounded(row[k].strip() or None, scale)
                    for k, scale in (
                        ("relative humidity_%", 100),
                        ("wind speed_m/s", 20),
                    )
                ]

        for hour in sorted({(issue + h * 60) // 3600 * 3600 for h in p.LEADS}):
            series = []
            for location in ("onshore", "offshore"):
                forecast = get("gfs", location, hour, hour)
                fields = forecast[0][1]["fields"] if forecast else {}
                if forecast and (
                    forecast[0][1]["model"] != "gfs_seamless"
                    or forecast[0][1]["previous_day"] != 1
                ):
                    raise ValueError("Unexpected GFS vintage")
                series.extend(
                    bounded(fields.get(k), scale)
                    for k, scale in (
                        ("precipitation", 5),
                        ("relative_humidity_2m", 100),
                        ("wind_speed_10m", 40),
                        ("cape", 1000),
                        ("cloud_cover_low", 100),
                    )
                )
            gfs[hour] = series
    by_lead = {
        str(h): dict(values, gfs=gfs[(issue + h * 60) // 3600 * 3600]) for h in p.LEADS
    }
    return by_lead, references


def capture(store, issue, clock):
    prior = store.get_issue(PACKETS, issue)
    if prior is not None:
        return prior
    read_at = clock()
    if not issue <= read_at < issue + p.SLOT:
        return None
    base = champion(store, issue, read_at)
    if base is None:
        return None
    x, refs = features(store, issue)
    finished = clock()
    if finished >= issue + p.SLOT:
        return None
    packet = {
        "issue_time": issue,
        "read_started_at": read_at,
        "read_finished_at": finished,
        "input_as_of": issue,
        "champion": base,
        "features": x,
        "input_revisions": refs,
    }
    return store.save_issue(PACKETS, issue, packet)


def design(packet, h, groups):
    prob = packet["champion"]["probability"][h]
    clipped = min(1 - 1e-5, max(1e-5, prob))
    logit = math.log(clipped / (1 - clipped))
    values = [v for group in groups for v in packet["features"][h][group]]
    # Separate availability from a measured zero for every auxiliary field.
    return logit, [
        1.0,
        logit / 4,
        *(0.0 if v is None else v for v in values),
        *(float(v is not None) for v in values),
    ]


def estimate(examples, h, groups):
    base, matrix = zip(*(design(packet, h, groups) for packet, _ in examples))
    y = np.array([y for _, y in examples])
    x, offset = np.asarray(matrix), np.asarray(base)

    def objective(w):
        logits = offset + x @ w
        loss = np.sum(np.logaddexp(0.0, logits) - y * logits) + PENALTY * (w @ w) / 2
        return loss, x.T @ (expit(logits) - y) + PENALTY * w

    result = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 150},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Auxiliary calibration failed to converge")
    return result.x.tolist()


def fit(store, start, end):
    if start % p.SLOT or end != start + 14 * p.DAY:
        raise ValueError("Expected aligned 14-day training window")
    labels = p.Labels(store, end)
    samples = {str(h): [] for h in p.LEADS}
    for issue in range(start, end, p.SLOT):
        packet = store.get_issue(PACKETS, issue)
        if packet is None or packet["read_finished_at"] >= end:
            continue
        for h in p.LEADS:
            y = labels.at(p.COAST, issue, h)
            if y is not None:
                samples[str(h)].append((packet, y))
    models = {}
    for h, examples in samples.items():
        wet = sum(y for _, y in examples)
        wet_days = {packet["issue_time"] // p.DAY for packet, y in examples if y}
        ready = (
            min(wet, len(examples) - wet) >= p.MIN_CLASS_ISSUES
            and len(wet_days) >= p.MIN_WET_DAYS
        )
        models[h] = {
            "n": len(examples),
            "wet": wet,
            "wet_days": len(wet_days),
            "ready": ready,
            "source_cases": {
                g: sum(
                    any(v is not None for v in packet["features"][h][g])
                    for packet, _ in examples
                )
                for g in GROUPS
            },
            "arms": {a: estimate(examples, h, groups) for a, groups in ARMS.items()}
            if ready
            else {},
        }
    return {
        "protocol": 1,
        "training_start": start,
        "training_end": end,
        "models": models,
        "evaluation_start": ((end + 2 * p.DAY - 1) // p.DAY) * p.DAY,
    }


def predict(model, packet):
    predictions = {}
    for h, group in model["models"].items():
        result = {"champion": packet["champion"]["probability"][h]}
        if group["ready"]:
            for name, weights in group["arms"].items():
                offset, x = design(packet, h, ARMS[name])
                result[name] = float(expit(offset + np.dot(weights, x)))
        predictions[h] = result
    return predictions


def run_key(model):
    return "coast-auxiliary-v1-" + p.digest(model)


def tick(store, model=None, clock=time.time):
    issue = int(clock()) // p.SLOT * p.SLOT
    packet = capture(store, issue, clock)
    if packet is None:
        return {"status": "awaiting_timely_champion", "issue": issue}
    if model is None or issue < max(model["fitted_at"], model["evaluation_start"]):
        return {"status": "collecting", "issue": issue}
    key = run_key(model)
    saved = store.get_issue(key, issue)
    if saved is None:
        values = predict(model, packet)
        finished = clock()
        if finished >= issue + p.SLOT:
            return {"status": "expired", "issue": issue}
        saved = store.save_issue(
            key,
            issue,
            {
                "issue_time": issue,
                "run": key,
                "published_at": finished,
                "input_packet_digest": p.digest(packet),
                "champion_captured_at": packet["champion"]["captured_at"],
                "predictions": values,
            },
        )
    n = sum("full" in d for d in saved["predictions"].values())
    return {
        "status": "predicted" if n else "insufficient_training",
        "issue": issue,
        "ready_leads": n,
    }


def checked_prediction(packet, prediction, key, issue, baseline, lead):
    if (
        packet is None
        or baseline is None
        or prediction["run"] != key
        or prediction["issue_time"] != issue
        or packet["issue_time"] != issue
        or packet["input_as_of"] != issue
        or packet["champion"] != baseline
        or prediction["champion_captured_at"] != baseline["captured_at"]
        or prediction["input_packet_digest"] != p.digest(packet)
        or not issue
        <= baseline["captured_at"]
        <= packet["read_started_at"]
        <= packet["read_finished_at"]
        <= prediction["published_at"]
        < issue + p.SLOT
    ):
        raise ValueError("Invalid prospective auxiliary packet")
    values = prediction["predictions"][str(lead)]
    if (
        values["champion"] != baseline["probability"][str(lead)]
        or set(values) not in ({"champion"}, {"champion", *ARMS})
        or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in values.values())
    ):
        raise ValueError("Invalid archived auxiliary probabilities")
    return values


def served_policy(labelled, arm):
    issued = fallback = unavailable = 0
    loss = gain = 0.0
    for outcome, baseline, values in labelled:
        if arm in values:
            probability = values[arm]
            issued += 1
        elif baseline is not None:
            probability = baseline
            fallback += 1
        else:
            unavailable += 1
            continue
        error = (probability - outcome) ** 2
        loss += error
        # The auxiliary model conditions on a timely production receipt.
        gain += (baseline - outcome) ** 2 - error
    scored = issued + fallback
    return {
        "labelled": len(labelled),
        "shadow_used": issued,
        "production_fallback": fallback,
        "unavailable": unavailable,
        "scored": scored,
        "coverage_of_labelled": p.average(scored, len(labelled)),
        "brier": p.average(loss, scored),
        "paired_gain_over_production": p.average(gain, scored),
    }


def score(store, model, start, end, now):
    if (
        start % p.SLOT
        or end % p.SLOT
        or start < model["evaluation_start"]
        or not start < end <= now
    ):
        raise ValueError("Invalid confirmation bounds")
    labels = p.Labels(store, now)
    key = run_key(model)
    report = {}
    for h in p.LEADS:
        rows = []
        labels_seen = 0
        baseline_losses = []
        bases = 0
        labelled_policy = []
        for issue in range(start, end, p.SLOT):
            y = labels.at(p.COAST, issue, h)
            labels_seen += y is not None
            base = champion(store, issue, now)
            bases += base is not None
            if base is not None and y is not None:
                baseline_losses.append((base["probability"][str(h)] - y) ** 2)
            packet, prediction = (
                store.get_issue(PACKETS, issue),
                store.get_issue(key, issue),
            )
            values = {}
            if prediction is not None:
                values = checked_prediction(packet, prediction, key, issue, base, h)
                available = {
                    g
                    for g, x in packet["features"][str(h)].items()
                    if any(v is not None for v in x)
                }
                rows.append((issue, y, values, available))
            if y is not None:
                probability = base["probability"][str(h)] if base else None
                labelled_policy.append((y, probability, values))
        counts = {}
        comparisons = {}
        for arm in ("champion", *ARMS):
            matched = [
                (t, y, d[arm]) for t, y, d, _ in rows if arm in d and y is not None
            ]
            counts[arm] = {
                "predicted": sum(arm in d for _, _, d, _ in rows),
                "scored": len(matched),
                "brier": p.average(
                    sum((v - y) ** 2 for _, y, v in matched), len(matched)
                ),
                "wet": sum(y for _, y, _ in matched),
                "forecast_mean": p.average(sum(v for _, _, v in matched), len(matched)),
                "coverage": p.average(
                    sum(arm in d for _, _, d, _ in rows), (end - start) // p.SLOT
                ),
            }
        for arm in ("champion", "calibration", *("without_" + g for g in GROUPS)):
            criteria = (
                ("all", "source_present") if arm.startswith("without_") else ("all",)
            )
            for criterion in criteria:
                matched = [
                    (t, y, d)
                    for t, y, d, available in rows
                    if y is not None
                    and arm in d
                    and "full" in d
                    and (criterion == "all" or arm[8:] in available)
                ]
                blocks = defaultdict(lambda: [0.0, 0, 0])
                for t, y, d in matched:
                    blocks[t // p.DAY][0] += (d[arm] - y) ** 2 - (d["full"] - y) ** 2
                    blocks[t // p.DAY][1] += 1
                    blocks[t // p.DAY][2] += y
                comparisons[arm + "/" + criterion] = {
                    "paired": len(matched),
                    "wet": sum(y for _, y, _ in matched),
                    "brier_gain_full": p.average(
                        sum(b[0] for b in blocks.values()), len(matched)
                    ),
                    "utc_day_95pct": p.day_interval(blocks),
                }
        total = (end - start) // p.SLOT
        report[str(h)] = {
            "scheduled": total,
            "labels": labels_seen,
            "timely_champion": bases,
            "archived_shadow": len(rows),
            "available_by_source": {
                g: sum(g in a for _, _, _, a in rows) for g in GROUPS
            },
            "production_labelled": len(baseline_losses),
            "production_brier": p.average(sum(baseline_losses), len(baseline_losses)),
            "served_policy": {arm: served_policy(labelled_policy, arm) for arm in ARMS},
            "arms": counts,
            "paired": comparisons,
        }
    return {
        "target_id": p.TARGET,
        "run": key,
        "start": start,
        "end": end,
        "as_of": now,
        "training_support": {
            h: fit["source_cases"] for h, fit in model["models"].items()
        },
        "leads": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ("daily-fit", "tick", "score"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--model", required=True, type=Path)
        if mode != "tick":
            cmd.add_argument("--start", required=True, type=p.stamp)
        if mode == "score":
            cmd.add_argument("--end", required=True, type=p.stamp)
    args = parser.parse_args()
    if not (args.root / "sources.sqlite3").is_file():
        parser.error("The collector must initialize its receipt store first")
    store = p.SourceStore(args.root)
    now = time.time()
    model = json.loads(args.model.read_text()) if args.model.exists() else None
    if args.command == "daily-fit":
        end = args.start + 14 * p.DAY
        if model is not None:
            if model["training_start"] != args.start:
                raise ValueError("Existing model belongs to a different enrollment")
            result = {"status": "already_frozen", "run": run_key(model)}
        elif now < end:
            result = {"status": "collecting", "training_end": end}
        else:
            model = fit(store, args.start, end)
            model["fitted_at"] = math.ceil(time.time())
            p.freeze_file(args.model, model)
            result = {
                "status": "frozen",
                "run": run_key(model),
                "ready_leads": sum(m["ready"] for m in model["models"].values()),
            }
    elif args.command == "tick":
        result = tick(store, model)
    elif model is None:
        parser.error("The auxiliary model must be frozen before scoring")
    else:
        result = score(store, model, args.start, args.end, now)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
