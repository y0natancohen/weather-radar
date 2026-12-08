"""Compare registered radar forecasts on identical scan origins."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import importlib.metadata
import json
import re
import subprocess
import uuid
from pathlib import Path

import numpy as np

from judge import metrics
from models import CENTRAL, GX, GY, UnsupportedFrame, counts, cv2, image_fields
from prepare import DATA, DAYS, LEADS, ROOT, stamps
from study import HOME, clean

INCUMBENT = "lk:2:0.35"
STARTS = tuple(map(date.fromisoformat, ("2025-11-24", "2025-12-22", "2026-02-16")))


def schedule(start, hours):
    midnight = datetime.combine(start, time())
    return [midnight + timedelta(hours=h) for h in range(hours, DAYS * 24 - 1, hours)]


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def file_hashes(data, origins):
    frames = sorted({s for t in origins for s in stamps(t)})
    manifest = {}
    for s in frames:
        name = s.strftime("%Y%m%d%H%M.png")
        file = data / name
        manifest[name] = sha(file.read_bytes()) if file.is_file() else None
    return manifest


def fingerprint(obj):
    return sha(json.dumps(obj, sort_keys=True).encode())


def code_hash():
    paths = [ROOT / f for f in ("models.py", "round2_runner.py", "round2_variants.py",
                                "judge.py", "prepare.py", "study.py")]
    paths += [ROOT.parent / f for f in ("evaluate.py", "rain.py")]
    return fingerprint({p.name: sha(p.read_bytes()) for p in paths})


def score_origin(job):
    from round2_variants import fields

    t, configs, data = job
    paths = [data / s.strftime("%Y%m%d%H%M.png") for s in stamps(t)]
    if any(not p.is_file() for p in paths):
        return t, "missing", None
    try:
        images = [image_fields(p) for p in paths]
    except UnsupportedFrame as e:
        return t, str(e), None
    answers = {lead: image[0][GY, GX] for lead, image in zip(LEADS, images[4:])}
    totals = np.full((len(configs), len(LEADS), 3, 5), np.nan)
    for cfg, lead, prob, pred in fields(images[:4], configs, LEADS):
        slot = totals[configs.index(cfg), LEADS.index(lead)]
        if np.isfinite(slot).any():
            raise ValueError(f"duplicate output {cfg} at {lead}")
        if prob.shape != CENTRAL.shape or pred.shape != CENTRAL.shape:
            raise ValueError(f"incorrect grid {cfg} at {lead}")
        if not np.isfinite(prob).all() or np.min(prob) < 0 or np.max(prob) > 1:
            raise ValueError(f"invalid probability {cfg} at {lead}")
        slot[:] = counts(pred, prob, answers[lead], HOME)
    if not np.isfinite(totals).all():
        raise ValueError("Missing model output for a registered case")
    return t, None, totals


def exclusive(file, obj):
    with file.open("x") as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("--split", required=True, type=int, choices=range(3))
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "02-results")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--hours", type=int)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.stage):
        parser.error("stage must be a single alphanumeric filename component")
    split, output = args.split, args.output_dir
    configs = list(dict.fromkeys([INCUMBENT, *args.config]))
    start = args.start or STARTS[split]
    hours = args.hours if args.hours is not None else (3 if split == 2 else 1)
    if hours < 1 or hours > 24 or args.workers < 1:
        parser.error("hours must be 1–24 and workers positive")
    if split == 2 and (start != STARTS[2] or hours != 3 or len(configs) != 2):
        parser.error("blind split requires one finalist and the registered date and cadence")
    if args.freeze and split != 2:
        parser.error("only the blind split can be frozen")
    output.mkdir(exist_ok=True, parents=True)
    dependencies = {p: importlib.metadata.version(p) for p in
                    ("numpy", "pysteps", "opencv-python-headless", "pillow")}
    spec = dict(stage=args.stage, configs=configs, start=str(start), hours=hours, split=split,
                code_hash=code_hash(), dependencies=dependencies, home_grid_hash=fingerprint(HOME))
    lock = output / "locked-finalist.json"
    if args.freeze:
        exclusive(lock, spec)
        print(lock)
        return
    if split == 2 and json.loads(lock.read_text()) != spec:
        raise ValueError("Finalist differs from the frozen specification")
    if not args.data.is_dir():
        raise ValueError(f"Missing radar data folder {args.data}")
    origins = schedule(start, hours)
    hashes = file_hashes(args.data, origins)
    data_hash = fingerprint(hashes)
    outfile = output / (args.stage + ".json")
    if outfile.exists():
        result = json.loads(outfile.read_text())
        if result["spec"] != spec or result["meta"]["fingerprint"] != data_hash:
            raise ValueError(f"Cached stage differs from supplied inputs: {outfile}")
        print(outfile)
        return
    if split == 2:
        exclusive(output / "blind-attempt.json", dict(spec=spec, fingerprint=data_hash))
    daily = np.zeros((len(configs), DAYS, len(LEADS), 3, 5))
    accepted = []
    rejected = {}
    episodes = []
    cv2.setNumThreads(1)
    jobs = [(t, configs, args.data) for t in origins]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=cv2_single_thread) as pool:
        for t, reason, totals in pool.map(score_origin, jobs, chunksize=2):
            if reason is not None:
                rejected[t.isoformat()] = reason
                continue
            day = (t.date() - start).days
            daily[:, day] += totals
            accepted.append(t.isoformat())
            episodes.append(dict(t=t.isoformat(), counts15=totals[:, 2, :, :3].tolist()))
    if file_hashes(args.data, origins) != hashes:
        raise RuntimeError("Radar data changed during scoring")
    wet_days = int(np.count_nonzero(daily[0, :, 2, 0, 2]))
    meta = dict(name=args.stage, split=split, scheduled=len(origins), valid=len(accepted),
                wet_days=wet_days, coverage_passed=len(accepted) >= .8 * len(origins) and wet_days >= 4,
                fingerprint=data_hash, code_hash=spec["code_hash"],
                accepted=accepted, rejected=rejected, valid_by_day=dict(Counter(t[:10] for t in accepted)),
                count_fields=["hits", "union", "observed_wet", "squared_error_sum", "total"],
                zones=["central", "outer", "home"], leads_minutes=[5 * n for n in LEADS])
    arms = {cfg: dict(metrics=clean(metrics(a)) if accepted else {}, days=a.tolist())
            for cfg, a in zip(configs, daily)}
    result = dict(spec=spec, meta=meta, arms=arms, episodes=episodes)
    exclusive(outfile, result)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    with (ROOT / "runs.jsonl").open("a") as log:
        for cfg, arm in arms.items():
            row = dict(run_id=str(uuid.uuid4()), spec_id=fingerprint([spec, cfg, data_hash]),
                       config_delta=cfg, family="radar-motion", phase=args.stage, seed=42,
                       target="Tel Aviv radar echo", fold_index=split, n_folds=3,
                       split_strategy="chronological", split_params=[str(start), hours],
                       dataset_source="IMS graphic radar", dataset_fingerprint=data_hash,
                       code_fingerprint=spec["code_hash"], dependencies=dependencies,
                       git_sha=git_sha, dirty=dirty, n_train=0, n_test=len(accepted), n_features=4,
                       metrics_train=None, metrics_val=arm["metrics"], baseline_val=arms[INCUMBENT]["metrics"],
                       status="completed", created_at=datetime.now(timezone.utc).isoformat(),
                       run_dir=str(outfile))
            print(json.dumps(row, allow_nan=False), file=log)
    print(outfile, "valid", len(accepted), "/", len(origins), "wet days", wet_days, flush=True)


def cv2_single_thread():
    cv2.setNumThreads(1)


if __name__ == "__main__":
    main()
