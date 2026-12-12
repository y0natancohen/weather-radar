"""Factorial replay of personal gauges as additional labels and live inputs."""

import argparse
import hashlib
import itertools
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
from common import LEADS, Network, assemble, summary
from panel import ROOT, WINTER, N, aligned_sum, index, minute
from sklearn.ensemble import HistGradientBoostingClassifier

CACHE = ROOT / ".radar-week/48/e10"
OFFICIAL = ("coast", "kfar")
PERSONAL = ("IGIVAT1", "IHERZL11", "ITELAV7")
RECENT_START = "2026-11-23"
EVALUATION_START = "2026-12-07"
EVALUATION_END = "2026-12-09"
WIDTH = 15
GAUGE_DELAY = 30
TRAINING_ROW_LIMIT = 90_000
COAST_PACKET = "coast-20261206-09.json"
BROWSER_ROWS = (
    "Array.from(document.querySelectorAll('table')[1]?.rows ?? []).slice(1)"
    ".filter(row => row.cells.length >= 10)"
    ".map(row => [row.cells[0].innerText, row.cells[9].innerText])"
)


def sample_dates():
    start = date.fromisoformat(RECENT_START)
    end = date(2026, 12, 6)
    return [start + timedelta(days=k) for k in range((end - start).days)]


def save_packet(path, data):
    temporary = path.with_suffix(".part")
    temporary.write_bytes(data)
    temporary.replace(path)


def acquire_station(station):
    missing = [(day, CACHE / f"{station}-{day}.json") for day in sample_dates()]
    pending = [(day, path) for day, path in missing if not path.exists()]
    if not pending:
        return
    browser = ["agent-browser", "--session", f"rain48-{station}"]
    try:
        for day, path in pending:
            url = f"https://www.wunderground.com/dashboard/pws/{station}/table/{day}/{day}/daily"
            subprocess.run(
                [*browser, "open", url], check=True, stdout=subprocess.DEVNULL
            )
            status = subprocess.run(
                [
                    *browser,
                    "wait",
                    "--fn",
                    "document.querySelectorAll('table')[1]?.rows.length > 2",
                    "--timeout",
                    "6500",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            records = json.loads(
                subprocess.check_output([*browser, "eval", BROWSER_ROWS])
            )
            header_count = json.loads(
                subprocess.check_output(
                    [
                        *browser,
                        "eval",
                        "document.querySelectorAll('table')[1]?.rows.length ?? 0",
                    ],
                )
            )
            # A public table with only its header is a known missing-data response.
            if status.returncode and (
                header_count != 1 or records or "timed out" not in status.stderr.lower()
            ):
                raise RuntimeError(
                    f"Unexpected archive page state for {station} {day}: {status.stderr}"
                )
            save_packet(path, json.dumps(records).encode())
    finally:
        subprocess.run([*browser, "close"], check=True, stdout=subprocess.DEVNULL)


def acquire():
    CACHE.mkdir(parents=True, exist_ok=True)
    coast = CACHE / COAST_PACKET
    if not coast.exists():
        endpoint = (
            "https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/"
        )
        bounds = "202612060000/202612090000/1/W/C/M/W"
        packet = subprocess.check_output(
            [
                "curl",
                "-4",
                "--fail",
                "-sSL",
                "--connect-timeout",
                "8",
                "--max-time",
                "24",
                endpoint + bounds,
            ],
        )
        if not json.loads(packet)["data"]["records"]:
            raise ValueError("Empty Coast archive")
        save_packet(coast, packet)
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(acquire_station, PERSONAL))


def cumulative(value):
    if value.endswith("mm"):
        return float(value[:-2])
    if value.endswith("in"):
        return 25.4 * float(value[:-2])
    raise ValueError(f"Unknown accumulation unit for {value!r}")


def update_personal(net, station, j):
    rain = net.data["rain"][:, j]
    for path in sorted(CACHE.glob(f"{station}-*.json")):
        date = path.stem.split("-", 1)[1]
        points = {}
        for clock, value in json.loads(path.read_text()):
            value = value.strip()
            if value in ("—", "-", ""):
                continue
            instant = datetime.strptime(f"{date} {clock}", "%Y-%m-%d %I:%M %p")
            timestamp = int(instant.replace(tzinfo=WINTER).timestamp()) // 60
            amount = cumulative(value)
            if not np.isfinite(amount) or amount < 0:
                raise ValueError(f"Invalid personal accumulation in {path}")
            if timestamp in points and points[timestamp] != amount:
                raise ValueError(f"Conflicting timestamp in {path}")
            points[timestamp] = amount
        for previous, current in itertools.pairwise(sorted(points)):
            if current - previous == WIDTH and points[current] >= points[previous]:
                # The dashboard reports at minute :04 of the five-minute grid.
                # A late rounded endpoint cannot make a reading available prematurely.
                endpoint = current + (-current % 5)
                if endpoint - current <= 1:
                    rain[index(endpoint)] = points[current] - points[previous]
    net.labels[j, WIDTH] = rain
    for column, span in enumerate((15, 30, 60, 120)):
        aggregate = aligned_sum(rain, 15, span)
        last = np.maximum.accumulate(np.where(np.isfinite(aggregate), np.arange(N), -N))
        recent = np.arange(N) - last < 3
        net.history[recent, j, column] = aggregate[last[recent]] * (60 / span)


def update_coast(net):
    path = CACHE / COAST_PACKET
    rows = json.loads(path.read_text())["data"]["records"]
    bounds = minute("2026-12-06"), minute(EVALUATION_END)
    native = np.full(bounds[1] - bounds[0], np.nan)
    for row in rows:
        observed = datetime.fromisoformat(row["orig_winter_date"])
        if row["sid"] != "299" or observed.utcoffset() != timedelta(hours=2):
            raise ValueError("Unexpected IMS station or timestamp")
        location = int(observed.timestamp()) // 60 - bounds[0]
        if not 0 <= location < len(native):
            raise ValueError("IMS packet contains an out-of-window record")
        amount = row["Rain_1_min"]
        if amount not in ("-", None):
            if not np.isnan(native[location]) or not 0 <= float(amount) <= 200:
                raise ValueError("Duplicate or invalid IMS minute reading")
            native[location] = float(amount)
    ends = np.arange(5, len(native), 5)
    j = net.sites.index("coast")
    rain = net.data["rain"][:, j]
    offsets = index(bounds[0]) + ends // 5
    refreshed = native[ends[:, None] + np.arange(-4, 1)].sum(axis=1)
    old = rain[offsets]
    existing = np.isfinite(old) & np.isfinite(refreshed)
    np.testing.assert_allclose(old[existing], refreshed[existing], rtol=0, atol=1e-6)
    rain[offsets] = np.where(np.isfinite(refreshed), refreshed, old)
    net.labels[j, WIDTH] = aligned_sum(rain, 5, WIDTH)
    for column, span in enumerate((5, 30, 60, 120)):
        updated = aligned_sum(rain, 5, span)[offsets] * (60 / span)
        current = net.history[offsets, j, column]
        net.history[offsets, j, column] = np.where(
            np.isfinite(updated), updated, current
        )
    return int(np.isfinite(native).sum()), int(
        (~np.isfinite(old) & np.isfinite(refreshed)).sum()
    )


def personal_features(net, ids, site, personal):
    donors = [j for j in personal if j != site]
    history = net.history[ids[:, None] - GAUGE_DELAY // 5, donors]
    distance = np.linalg.norm(
        (net.data["xy"][donors] - net.data["xy"][site]) * [111, 94], axis=1
    )
    weights = (distance + 2) ** -1.5
    available = np.isfinite(history)
    divisor = np.sum(available * weights[None, :, None], axis=1)
    total = np.nansum(history * weights[None, :, None], axis=1)
    averages = np.divide(
        total, divisor, out=np.full_like(total, np.nan), where=divisor > 0
    )
    return np.log1p(averages).astype(np.float32)


def recent(net, sites, blocked, personal, start, end, mode):
    lower, upper = index(minute(start)), index(minute(end))
    records, x_values, personal_values = [], [], []
    for site in sites:
        truth = net.labels[site, WIDTH]
        for lead in LEADS:
            delay = (lead + 5) // 5
            ids = np.arange(lower, upper - delay)
            observed = truth[ids + delay]
            # Fifteen-minute windows must start within their own split.
            keep = np.isfinite(observed) & (ids + delay - 2 >= lower)
            ids = ids[keep]
            features, _, active, radar = net.features(
                ids, site, lead, blocked=blocked, mode=mode
            )
            x_values.append(features)
            personal_values.append(personal_features(net, ids, site, personal))
            records.append(
                np.column_stack(
                    [
                        ids,
                        np.full(len(ids), site),
                        np.full(len(ids), lead),
                        observed[keep] > 0,
                        active,
                        radar,
                    ]
                )
            )
    return (
        np.concatenate(x_values),
        np.concatenate(personal_values),
        np.concatenate(records),
    )


def train(features, labels):
    return HistGradientBoostingClassifier(
        max_leaf_nodes=12,
        max_iter=80,
        learning_rate=0.08,
        l2_regularization=6,
        min_samples_leaf=40,
        early_stopping=False,
        random_state=4810,
    ).fit(features, labels)


def predict_arms(net, official, personal, targets):
    visible = [j for j in official if j not in targets]
    if not visible:
        visible = official
        hidden = ()
    else:
        hidden = tuple(targets)
    # Phase 47 features include a generic station network. Block personal and
    # municipal gauges there so the factorial controls every personal input.
    other = tuple(j for j in range(len(net.sites)) if net.sites[j].isdigit())
    blocked = hidden + tuple(personal) + other
    mode = "hidden" if hidden else "full"
    x, _, rows = assemble(net, "train", visible, blocked, mode, width=WIDTH)
    indices = np.random.default_rng(4810).choice(
        len(rows),
        min(len(rows), TRAINING_ROW_LIMIT),
        replace=False,
    )
    recent_x, recent_p, recent_rows = recent(
        net, visible, blocked, personal, RECENT_START, EVALUATION_START, mode
    )
    labeled_x, labeled_p, labeled_rows = recent(
        net, personal, blocked, personal, RECENT_START, EVALUATION_START, mode
    )
    eval_x, eval_p, eval_rows = recent(
        net, targets, blocked, personal, EVALUATION_START, EVALUATION_END, mode
    )
    x_official = np.vstack([x[indices], recent_x])
    p_official = np.vstack(
        [np.full((len(indices), recent_p.shape[1]), np.nan), recent_p]
    )
    y_official = np.r_[rows[indices, 3], recent_rows[:, 3]]
    if not (len(labeled_rows) and len(eval_rows)):
        raise ValueError("Missing personal training labels or future official outcomes")
    extra = {"instances": len(labeled_rows), "wet": int(labeled_rows[:, 3].sum())}
    fit_counts = {
        "official_archive": len(indices),
        "official_recent": len(recent_rows),
        "official_recent_with_personal": int(
            np.any(np.isfinite(recent_p), axis=1).sum()
        ),
        "personal_extra": extra,
    }
    masks = {
        "all_verified": np.ones(len(eval_rows), bool),
        "personal_available": np.any(np.isfinite(eval_p), axis=1),
    }
    results = {}
    for add_labels, add_inputs in itertools.product((False, True), repeat=2):
        x_fit, p_fit, y_fit = x_official, p_official, y_official
        if add_labels:
            x_fit = np.vstack([x_fit, labeled_x])
            p_fit = np.vstack([p_fit, labeled_p])
            y_fit = np.r_[y_fit, labeled_rows[:, 3]]
        x_predict = eval_x
        if add_inputs:
            x_fit = np.column_stack([x_fit, p_fit])
            x_predict = np.column_stack([eval_x, eval_p])
        model = train(x_fit, y_fit)
        key = f"labels_{add_labels:d}_inputs_{add_inputs:d}"
        primary = model.predict_proba(x_predict)[:, 1]
        results[key] = {
            period: summary(eval_rows[mask], primary[mask])
            for period, mask in masks.items()
        }
        if add_inputs:
            masked = np.column_stack([eval_x, np.full_like(eval_p, np.nan)])
            alternate = model.predict_proba(masked)[:, 1]
            results[key]["same_fit_personal_masked"] = {
                period: summary(eval_rows[mask], alternate[mask])
                for period, mask in masks.items()
            }
    return eval_rows, eval_p, results, fit_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--acquire", action="store_true", help="Fill missing research cache files"
    )
    options = parser.parse_args()
    if options.acquire:
        acquire()
    sources = [CACHE / COAST_PACKET]
    sources.extend(
        CACHE / f"{station}-{day}.json"
        for station in PERSONAL
        for day in sample_dates()
    )
    fingerprints = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
    }
    net = Network()
    official = [net.sites.index(s) for s in OFFICIAL]
    personal = [net.sites.index(s) for s in PERSONAL]
    for station, j in zip(PERSONAL, personal, strict=True):
        update_personal(net, station, j)
    native, added = update_coast(net)
    availability = {}
    for station, j in zip(PERSONAL, personal, strict=True):
        counts = {}
        for day in range(minute(RECENT_START), minute(EVALUATION_END), 1440):
            values = net.data["rain"][index(day) : index(day + 1440), j]
            date = datetime.fromtimestamp(day * 60, WINTER).date().isoformat()
            counts[date] = {
                "observed": int(np.isfinite(values).sum()),
                "wet": int((values > 0).sum()),
            }
        availability[station] = counts
    results = {}
    for scenario, targets in (
        ("hold_coast", [official[0]]),
        ("hold_kfar", [official[1]]),
        ("pooled", official),
    ):
        rows, peers, metrics, counts = predict_arms(net, official, personal, targets)
        results[scenario] = {
            "training": counts,
            "results": metrics,
            "evaluation_cases": len(rows),
            "personal_input_cases": int(np.any(np.isfinite(peers), axis=1).sum()),
        }
    strict = {}
    for arm in results["hold_coast"]["results"]:
        strict[arm] = {}
        for population in ("all_verified", "personal_available"):
            strict[arm][population] = {}
            for mask in ("active", "all"):
                scores = [
                    results[f"hold_{target}"]["results"][arm][population][mask]
                    for target in OFFICIAL
                ]
                strict[arm][population][mask] = {
                    "cases": sum(score["cases"] for score in scores),
                    "wet": sum(score["wet"] for score in scores),
                    "brier": float(np.mean([score["brier"] for score in scores])),
                }
    payload = {
        "archive_source_sha256": fingerprints,
        "target_width_minutes": WIDTH,
        "verification_headline": "Official gauges with complete observations",
        "personal_training_start": RECENT_START,
        "last_training_label_before": EVALUATION_START,
        "official_evaluation_end_exclusive": EVALUATION_END,
        "coast_ims_minute_records": native,
        "coast_added_five_minute_blocks": added,
        "personal_coverage": availability,
        "design": (
            "Shared 2025 archive and pre-Dec-7 2026 official training data in each arm. "
            "Official target is excluded throughout strict folds. The pooled run exposes local official history. Personal labels use "
            "native 15-minute readings with endpoint alignment within one minute. Personal input "
            "features use only other personal gauges as donors and a 30-minute issue-time allowance. "
            "No municipal gauges supplied predictors."
        ),
        "folds": results,
        "strict_equal_site_mean": strict,
    }
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
