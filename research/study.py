"""Run the registered two development rounds, locked selection, then one final comparison."""

import hashlib
import json
import importlib.metadata
import subprocess
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
from judge import compare, judge, metrics, safe
from models import (
    UnsupportedFrame,
    CENTRAL,
    CENTER,
    GX,
    GY,
    HALF_SCORE,
    counts,
    cv2,
    fields,
    image_fields,
    pixel,
)
from prepare import DATA, DAYS, LEADS, ROOT, START, origins, path, stamps

OUT = ROOT / "01-results"
INC = "lk:nearest:0.50"
ARMS = [
    INC,
    "stationary:nearest:0.50",
    "reverse_lk:nearest:0.50",
    "shift:nearest:0.50",
    "ranks:nearest:0.50",
    "four:nearest:0.50",
]
LOCAL = json.loads((ROOT.parent / ".location.json").read_text())
hx, hy = pixel(LOCAL["latitude"], LOCAL["longitude"])
HOME = (hy - CENTER[1] + HALF_SCORE, hx - CENTER[0] + HALF_SCORE)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def dump(file, obj):
    file.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def score_origin(job):
    cv2.setNumThreads(1)
    t, configs = job
    files = [path(s) for s in stamps(t)]
    if not all(p.exists() for p in files):
        return None
    try:
        images = [image_fields(p) for p in files]
    except UnsupportedFrame as err:
        return str(err)
    obs = {lead: im[0][GY, GX] for lead, im in zip(LEADS, images[4:])}
    a = np.zeros((len(configs), 5, 3, 5), dtype=float)
    for config, lead, prob, pred in fields(images[:4], configs):
        a[configs.index(config), LEADS.index(lead)] = counts(
            pred, prob, obs[lead], HOME
        )
    return t, a, bool(images[3][0][GY, GX][CENTRAL].any())


def stage(name, split, configs):
    outfile = OUT / (name + ".json")
    manifest = DATA / f"manifest-{split}.json"
    while not manifest.exists():
        time.sleep(5)
    frozen = json.loads(manifest.read_text())
    started = time.monotonic()
    ts = list(origins(split))
    fingerprints = hashlib.sha256()
    for t in sorted(set(s for t in ts for s in stamps(t))):
        p = path(t)
        fingerprints.update(p.name.encode())
        if p.exists():
            ident = hashlib.sha256(p.read_bytes())
            if ident.hexdigest() != frozen[p.stem]:
                raise RuntimeError("Archived image changed after freezing " + p.stem)
            fingerprints.update(ident.digest())
        else:
            if len(frozen[p.stem]) == 64:
                raise RuntimeError("Previously archived frame is missing " + p.stem)
            fingerprints.update(b"missing")
    code = digest(
        b"".join(
            (ROOT / name).read_bytes()
            for name in ("study.py", "models.py", "judge.py", "prepare.py")
        )
        + (ROOT.parent / "evaluate.py").read_bytes()
        + (ROOT.parent / "rain.py").read_bytes()
    )
    if outfile.exists():
        cached = json.loads(outfile.read_text())
        m = cached["meta"]
        if (
            m["fingerprint"] != fingerprints.hexdigest()
            or m["code_hash"] != code
            or list(cached["arms"]) != configs
        ):
            raise RuntimeError(
                "Cached run differs from registered code, data or arm set: " + name
            )
        if m["valid"] / len(ts) < 0.8 or m["wet_days"] < 4:
            raise RuntimeError("Cached run failed dataset quality gate: " + name)
        return cached
    epoch = START.date() + timedelta(days=DAYS * split)
    daily = np.zeros((len(configs), DAYS, 5, 3, 5), dtype=float)
    valid = 0
    reason = None
    episode_rows = []
    rejected = []
    try:
        with ProcessPoolExecutor(max_workers=4) as pool:
            for record in pool.map(score_origin, [(t, configs) for t in ts]):
                if record is None:
                    continue
                if isinstance(record, str):
                    rejected.append(record)
                    continue
                t, a, wet = record
                if name == "04-blind-test":
                    episode_rows.append(
                        dict(t=t.isoformat(), wet=wet, counts=a[:, 2, :, :2].tolist())
                    )
                daily[:, (t.date() - epoch).days] += a
                valid += 1
    except Exception as e:
        reason = repr(e)
        raise
    finally:
        days = daily[0, :, 2, 0, 2]
        meta = dict(
            name=name,
            split=split,
            scheduled=len(ts),
            valid=valid,
            wet_days=int((days > 0).sum()),
            fingerprint=fingerprints.hexdigest(),
            code_hash=code,
            unavailable_format_cases=len(rejected),
            unavailable_frames=sorted(set(rejected)),
        )
        result = dict(meta=meta, arms={})
        for cfg, a in zip(configs, daily):
            summary = clean(metrics(a)) if valid and reason is None else {}
            result["arms"][cfg] = dict(metrics=summary, days=a.tolist())
            spec = digest(
                json.dumps(
                    [cfg, name, meta["fingerprint"], code], sort_keys=True
                ).encode()
            )
            row = dict(
                run_id=str(uuid.uuid4()),
                spec_id=spec,
                config_delta=cfg,
                family="radar-motion",
                phase=name,
                target="Tel Aviv radar echo",
                seed=42,
                fold_index=split,
                n_folds=3,
                split_strategy="chronological",
                split_params=[ts[0].isoformat(), ts[-1].isoformat()],
                dataset_source="IMS graphic radar",
                dataset_fingerprint=meta["fingerprint"],
                code_fingerprint=code,
                dependencies={
                    pkg: importlib.metadata.version(pkg)
                    for pkg in ("numpy", "pysteps", "opencv-python-headless", "pillow")
                },
                git_sha=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                dirty=bool(
                    subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
                ),
                n_train=0,
                n_test=valid,
                n_features=4,
                metrics_train=None,
                metrics_val=summary,
                baseline_val=clean(metrics(daily[configs.index(INC)]))
                if valid
                else None,
                status="crashed" if reason else "completed",
                error=reason,
                created_at=datetime.now(timezone.utc).isoformat(),
                timings={"stage_seconds": time.monotonic() - started},
                run_dir=str(outfile.relative_to(ROOT.parent)),
            )
            with (ROOT / "runs.jsonl").open("a") as log:
                print(json.dumps(row, allow_nan=False), file=log)
        if reason is None:
            dump(outfile, result)
            if episode_rows:
                dump(OUT / "blind-hourly.json", episode_rows)
    if valid / len(ts) < 0.8 or meta["wet_days"] < 4:
        raise RuntimeError(f"Dataset gate failed: {meta}")
    return result


def ranking(arms, names):
    def key(cfg):
        delta = compare(arms[cfg]["days"], arms[INC]["days"])
        return safe(delta), delta["gain15"]

    return sorted(names, key=key, reverse=True)


def main():
    OUT.mkdir(exist_ok=True)
    a = stage("01-development-motion", 0, ARMS)
    parent = ranking(a["arms"], [INC, ARMS[3], ARMS[4], ARMS[5]])[0].split(":")[0]
    configs = [
        f"{parent}:{mode}:{thr}"
        for mode in ("linear", "1", "2", "blend")
        for thr in ("0.35", "0.50")
    ]
    b = stage("02-development-footprint", 0, [INC, *configs])
    arms = {**a["arms"], **b["arms"]}
    options = [
        c
        for c in [*ARMS[3:], *configs]
        if safe(compare(arms[c]["days"], arms[INC]["days"]))
    ]
    # Integer shifts can give identical predictions under several interpolators.
    signatures = set()
    shortlist = []
    for c in ranking(arms, options):
        signature = digest(json.dumps(arms[c]["days"]).encode())
        if signature not in signatures:
            shortlist.append(c)
            signatures.add(signature)
        if len(shortlist) == 2:
            break
    if not shortlist:
        dump(
            OUT / "verdict.json",
            {
                "verdict": "HOLD",
                "reason": "No challenger passed development guardrails",
            },
        )
        return
    selection = stage("03-selection", 1, [INC, *shortlist])
    finalist = ranking(selection["arms"], shortlist)[0]
    sel = compare(selection["arms"][finalist]["days"], selection["arms"][INC]["days"])
    dump(
        OUT / "locked-finalist.json",
        dict(parent=parent, shortlist=shortlist, finalist=finalist, selection=sel),
    )
    test = stage("04-blind-test", 2, [INC, finalist])
    coverage = all(
        r["meta"]["valid"] / r["meta"]["scheduled"] >= 0.8
        and r["meta"]["wet_days"] >= 4
        for r in [a, b, selection, test]
    )
    inp = dict(
        selection=sel,
        test=[test["arms"][c]["days"] for c in [finalist, INC]],
        coverage=coverage,
    )
    dump(OUT / "judge-input.json", inp)
    dump(OUT / "verdict.json", judge(**inp))
    print((OUT / "verdict.json").read_text())


if __name__ == "__main__":
    main()
