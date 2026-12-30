"""Build a private UTC issue bank. No fitted parameters are estimated here."""

import argparse
import csv
import gzip
import hashlib
import json
import sqlite3
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import project47 as radar
from freeze_rate import PANEL_SHA256, observations
from project47 import R, t
from rain_target import RATE_TARGET, RATE_THRESHOLDS, labels, rate_labels, rps
from rps_score import CONTRACT, LEADS, report
from score import Benchmark, checksum

sys.path.insert(0, str(R / "32-maximum"))
import gauge

V7_REFERENCE = "75ce036afaab2261f601c581d632c3bd7f8b4ee2aa85700660b1f3caee2db8c9"
PINS = {
    "regional": "d972fb40c94a8d067b096970aa3fca544319a087e1e0736679d6b559144872d9",
    "coast": "77f7ca5ecacbf60e746fb68b2618eaaa0c2193955e41fd71bf2245b3766eb281",
    "matched": PANEL_SHA256,
    "gauge": "7f1a01da7061130795b603837457cec1a5acbd0577aa67f52ebb104cf3dc18b5",
}
START = radar.START
AGES = np.array(radar.AGES)
OFFSETS = np.arange(-2, 63)
ANCHORS = np.array(LEADS)


def validate_stamps(times, step):
    if (
        times.ndim != 1
        or times.dtype.kind not in "iu"
        or (times % step).any()
        or (times[1:] <= times[:-1]).any()
    ):
        raise ValueError("Duplicate, unordered or misaligned observations")


def checked(path, key):
    if checksum(path) != PINS[key]:
        raise ValueError(f"Unverified {key} archive")
    return path


def gauge_bank(root, ledger, forward):
    source = checked(R / "32-maximum/gauge.csv.gz", "gauge")
    with gzip.open(source, "rt") as stream:
        data = np.array(
            [
                (
                    int(datetime.fromisoformat(row["target"]).timestamp()),
                    float(row["mm"]),
                )
                for row in csv.DictReader(stream)
            ]
        )
    times = data[:, 0].astype(np.int64)
    validate_stamps(times, 60)
    first = int(times[0])
    files = sorted((root / "minutes").glob("minute-*.json.gz"))
    extra, _, _ = gauge.merge(files, source_root=root)
    live = ledger["coast_minute"]
    end = max(max(extra), max(row[0] for row in live))
    if end > datetime.now(UTC).timestamp():
        raise ValueError("Future gauge value")
    size = (end - first) // 60 + 1
    tick = np.full(size, -1, np.int16)
    origin = np.zeros(size, np.uint8)
    receipt = np.full(size, -1, np.int64)

    def add(stamps, values, flag):
        validate_stamps(stamps, 60)
        ix = (stamps - first) // 60
        raw = values * 10
        if (
            not np.isfinite(raw).all()
            or (raw < 0).any()
            or (raw > 32767).any()
            or np.max(abs(raw - np.rint(raw))) > 1e-6
            or ix.min() < 0
        ):
            raise ValueError("Invalid gauge amount or range")
        new = np.rint(raw).astype(np.int16)
        conflict = (tick[ix] >= 0) & (tick[ix] != new)
        if conflict.any():
            raise ValueError(f"Conflicting gauge readings at {stamps[conflict][:5]}")
        tick[ix] = new
        origin[ix] |= flag
        return ix

    add(times, data[:, 1], 1)
    k, v = map(np.asarray, zip(*sorted(extra.items())))
    add(k, v, 2)
    k, recv, v = map(np.asarray, zip(*sorted(live)))
    if (recv < k).any():
        raise ValueError("Gauge received before measurement")
    receipt[add(k, v, 4)] = recv
    k, v = map(np.asarray, zip(*json.loads(forward.read_bytes())))
    add(k, v, 8)
    return {
        "gauge_start": first,
        "gauge_tick": tick,
        "gauge_origin": origin,
        "gauge_received": receipt,
    }


def truth(bank, issues):
    start = int(bank["gauge_start"]) // 60
    ticks = bank["gauge_tick"]
    mm = np.where(ticks >= 0, ticks / 10, np.nan)
    index = issues // 60 - start
    targets = index[:, None] + ANCHORS
    y = rate_labels(mm, targets.ravel()).reshape(targets.shape)
    padded = np.pad(ticks, (2, 63), constant_values=-1)
    window = padded[np.clip(index[:, None] + OFFSETS + 2, 0, len(padded) - 1)]
    future = window[:, ANCHORS[1:, None] + np.arange(5)]
    heavy = (future / 10 >= RATE_THRESHOLDS[1]).sum(-1)
    burst = np.isin(heavy, [1, 2]) & (future == 0).any(-1) & (y[:, 1:] >= 0)
    group = t.clusters(mm, index.clip(0, len(mm) - 1), start)[0]
    group[index >= len(mm)] = 0
    return {"y": y, "ticks": window, "burst": burst, "storm": group}


def load_panels(panels, coast):
    result = {}
    for key, path in (
        ("regional", panels / "train.npz"),
        ("coast", coast),
        ("matched", panels / "eval.npz"),
    ):
        with np.load(checked(path, key)) as data:
            d = dict(data)
        if key != "matched":
            d["issue"] *= 60
        validate_stamps(d["issue"], 300)
        result[key] = d
    return result


def reference_x(d):
    return np.column_stack(
        (np.sqrt(d["x"]), d["tracks"][:, :, :2].reshape(len(d["issue"]), 24))
    )


def schedule(scans, panels):
    historical = set().union(*(set(d["issue"]) for d in panels.values()))
    for ts, rows in radar.quartets(scans):
        if ts >= START or ts in historical or any(row[3] == "ims" for row in rows):
            yield ts, rows


def timing(ts, group):
    receipts = [r[2] for r in group]
    if any(r is not None and r > ts for r in receipts):
        return "late"
    if None in receipts:
        return "archive"
    return "on_time"


def decode_features(blob):
    return np.frombuffer(blob, dtype="<f8").reshape(47)


def validate_features(x, count):
    if x.shape != (count, 47) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Invalid radar features")


def assemble(root, scans, panels, bank):
    rows = list(schedule(scans, panels))
    issue = np.array([stamp for stamp, _ in rows])
    validate_stamps(issue, 300)
    data = dict(issue=issue, **truth(bank, issue))
    data["x"] = np.full((len(issue), 47), np.nan)
    data["matched_split"] = np.zeros(len(issue), np.int8)
    for key, d in panels.items():
        ix = np.searchsorted(issue, d["issue"])
        np.testing.assert_array_equal(issue[ix], d["issue"])
        if key == "matched":
            data["matched_split"][ix] = d["split"]
            np.testing.assert_array_equal(data["ticks"][ix], d["ticks"])
            data.update(matched_mass=d["mass"], matched_group=d["group"])
            continue
        data[key + "_index"] = ix
        data.update({key + "_" + k: v for k, v in d.items() if k != "issue"})
        use = np.isnan(data["x"][ix, 0])
        data["x"][ix[use]] = reference_x(d)[use]
        centers = (issue[ix, None] // 60 - bank["gauge_start"] // 60 + ANCHORS).ravel()
        total = labels(bank["gauge_tick"] / 10, centers).reshape(d["labels"].shape)
        valid = d["labels"] >= 0
        np.testing.assert_array_equal(total[valid], d["labels"][valid])
    db = sqlite3.connect(
        (root / "features.db").resolve().as_uri() + "?mode=ro", uri=True
    )
    cache = dict(db.execute("SELECT key, x FROM features"))
    db.close()
    status = []
    for i, (ts, group) in enumerate(rows):
        status.append(timing(ts, group))
        if ts >= START or np.isnan(data["x"][i, 0]):
            data["x"][i] = decode_features(cache[radar.fingerprint(group)])
    data["timing"] = np.array(status)
    validate_features(data["x"], len(issue))
    for key in ("regional", "coast"):
        ix = data[key + "_index"]
        ref = reference_x(panels[key])
        np.testing.assert_allclose(
            data["x"][ix], ref, rtol=0, atol=1e-7 if key == "coast" else 1e-12
        )
    matched = data["matched_split"]
    if (
        np.bincount(matched)[1:].tolist() != [561, 656]
        or np.any(data["timing"][matched == 2] != "on_time")
        or not np.all(
            data["timing"][data["regional_index"][data["regional_receipt"]]]
            == "on_time"
        )
    ):
        raise ValueError("Original issue schedule or receipt violation")
    np.testing.assert_array_equal(data["x"][matched > 0], panels["matched"]["x"])
    return data


def check_inputs(panels, source, scans, bank):
    bench = Benchmark(panels / "v2")
    for ts in source["coast"]["issue"]:
        with gzip.open(bench.verified(f"snapshots/{ts}.json.gz")) as stream:
            row = json.load(stream)
        dates = [
            int(datetime.fromisoformat(d).timestamp())
            for d in row["radar_observed_utc"]
        ]
        np.testing.assert_array_equal(dates, ts - AGES)
        if [scans[s][0] for s in dates] != [Path(f).stem for f in row["radar"]]:
            raise ValueError("Changed v2 radar")
    with gzip.open(panels / "recent.gz") as stream:
        early = json.load(stream)
    with gzip.open(panels / "latest.gz") as stream:
        late = json.load(stream)
    for s, r, k in [
        (int(s), r, k) for s, rows in early["radar"].items() for r, k in rows
    ] + late["radar"]:
        if (scans[s][0], scans[s][2]) != (k, r):
            raise ValueError("Receipt archive changed")
    minutes = [(int(s), v) for s, v in early["minutes"].items()]
    minutes.extend((s, v) for s, r, v in late["coast_minute"] if r <= late["until"])
    for s, v in minutes:
        if s % 60 or bank["gauge_tick"][(s - bank["gauge_start"]) // 60] / 10 != v:
            raise ValueError("Prior gauge export mismatch")


def scan_bank(scans):
    times = np.array(sorted(scans))
    validate_stamps(times, 300)
    raw = bytearray()
    offsets = [0]
    for ts in times:
        key, source, _, _ = scans[ts]
        payload = source if isinstance(source, bytes) else source.read_bytes()
        if radar.digest(payload) != key:
            raise ValueError(f"Radar digest mismatch at {ts}")
        raw.extend(payload)
        offsets.append(len(raw))
    return {
        "scan_time": times,
        "scan_sha256": np.array([scans[k][0] for k in times], dtype="S64"),
        "scan_received": np.array(
            [scans[k][2] if scans[k][2] is not None else -1 for k in times]
        ),
        "scan_origin": np.array([scans[k][3] for k in times]),
        "scan_start": np.array(offsets),
        "scan_png": np.frombuffer(raw, np.uint8),
    }


def reconstruct(d, key):
    if key == "matched":
        split = d["matched_split"]
        sel = split > 0
        return {
            "issue": d["issue"][sel],
            "split": split[sel].astype(np.int64),
            "x": d["x"][sel],
            "mass": d["matched_mass"],
            "ticks": d["ticks"][sel].astype(np.int64),
            "group": d["matched_group"],
        }
    fields = ["x", "tracks", "labels", "groups", "issue", "current"]
    fields += (
        ["train", "validation", "test", "weights", "receipt"]
        if key == "regional"
        else ["test"]
    )
    return {
        k: d["issue"][d[key + "_index"]] // 60 if k == "issue" else d[key + "_" + k]
        for k in fields
    }


def check_bank(d):
    np.testing.assert_array_equal(d["leads"], ANCHORS)
    np.testing.assert_array_equal(d["ages_seconds"], AGES)
    if d["target_id"].item() != RATE_TARGET:
        raise ValueError("Wrong target")
    scans, issues = d["scan_time"], d["issue"]
    validate_stamps(scans, 300)
    validate_stamps(issues, 300)
    validate_features(d["x"], len(issues))
    expected = issues[:, None] - AGES
    indices = np.searchsorted(scans, expected)
    np.testing.assert_array_equal(scans[indices], expected)
    recv = d["scan_received"][indices]
    status = np.select(
        [(recv > issues[:, None]).any(1), (recv == -1).any(1)],
        ["late", "archive"],
        default="on_time",
    )
    np.testing.assert_array_equal(d["timing"], status)
    for key, v in truth(d, issues).items():
        np.testing.assert_array_equal(d[key], v)
    blob, cuts = d["scan_png"], d["scan_start"]
    if cuts[0] != 0 or cuts[-1] != len(blob) or len(cuts) != len(scans) + 1:
        raise ValueError("Invalid image offsets")
    for a, b, key in zip(cuts[:-1], cuts[1:], d["scan_sha256"], strict=True):
        if radar.digest(blob[a:b]) != key.decode():
            raise ValueError("Stored radar digest mismatch")


def verify(path):
    with tempfile.TemporaryDirectory() as tmp, np.load(path) as d:
        check_bank(d)
        for key in ("regional", "coast", "matched"):
            out = Path(tmp) / (key + ".npz")
            panel = reconstruct(d, key)
            (np.savez_compressed if key == "matched" else np.savez)(out, **panel)
            checked(out, key)
        bridge = json.loads((R / "coast-benchmark/v7-rate-map.json").read_bytes())
        matrix = np.array([bridge[str(h)] for h in LEADS])
        scores = {}
        for split in (1, 2):
            m = panel["split"] == split
            issues = panel["issue"][m].tolist()
            y, previous = observations(issues, panel["ticks"][m])
            np.testing.assert_array_equal(y, d["y"][d["matched_split"] == split])
            p = np.einsum("nhi,hij->nhj", panel["mass"][m][:, ANCHORS // 5], matrix)
            if split == 1:
                # This archive contains native v7 bars even after a champion replacement.
                v7 = dict(CONTRACT, model="tel_aviv_unified_v7", issues=list(zip(issues, p.tolist(), strict=True)))
                frozen = dict(incumbent=v7, labels=y, previous=previous)
                raw = json.dumps(frozen, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
                if hashlib.sha256(raw).hexdigest() != V7_REFERENCE:
                    raise ValueError("Historical v7 benchmark mismatch")
                original = report(v7, np.asarray(y), np.asarray(previous), issues)
            scores[split] = np.mean(
                [rps(np.asarray(y)[:, j], p[:, j]) for j in range(4)]
            )
        np.testing.assert_allclose(
            scores[1], original["rps"], rtol=0, atol=1e-14
        )
        print("Verified source archives and benchmark. v7 RPS", scores, flush=True)


def build(root, archive, extra, panels, coast, output):
    scans, ledger = radar.sources(root, archive, extra)
    source = load_panels(panels, coast)
    bank = gauge_bank(root, ledger, root / "forward.json")
    print("Observation bank", len(scans), (bank["gauge_tick"] >= 0).sum(), flush=True)
    check_inputs(panels, source, scans, bank)
    data = assemble(root, scans, source, bank)
    print("Issues", len(data["issue"]), flush=True)
    provenance = {
        str(p.relative_to(root)): checksum(p)
        for p in [
            root / "ledger.gz",
            root / "forward.json",
            *sorted((root / "minutes").glob("*.gz")),
        ]
    }
    recovery = dict(map(json.loads, (root / "recover.jsonl").read_text().splitlines()))
    for k, v in recovery.items():
        if v["status"] == "ok":
            if scans[radar.seconds(k)][0] != v["sha256"]:
                raise ValueError("Recovered file differs from transfer receipt")
        elif v["status"] not in ("404", "unsupported"):
            raise ValueError("Unresolved radar transfer")
    attempts = sorted((radar.seconds(k), v["status"]) for k, v in recovery.items())
    attempt_time, attempt_status = map(np.asarray, zip(*attempts))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "history.npz"
        np.savez_compressed(
            path,
            **bank,
            **data,
            **scan_bank(scans),
            leads=ANCHORS,
            ages_seconds=AGES,
            target_id=RATE_TARGET,
            attempt_time=attempt_time,
            attempt_status=attempt_status,
            sources=json.dumps({**PINS, **provenance}, sort_keys=True),
        )
        verify(path)
        if output.exists() and checksum(path) != checksum(output):
            raise FileExistsError("Use a new snapshot path")
        if not output.exists():
            path.rename(output)
        print(checksum(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "extra", "panels", "coast", "output"):
        parser.add_argument(k, type=Path)
    build(**vars(parser.parse_args()))
