"""First sustained radar transitions at the public lattice, from saved replay only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / ".radar-week/62"
STEPS = (5, 8, 14)


def transitions(changed):
    """Each row starts after S. Zero denotes right censoring, otherwise minutes since S."""
    if changed.ndim != 2 or changed.shape[1] < 2 or changed.dtype != bool:
        raise ValueError("need at least two binary future scans per path")
    sustained = changed[:, :-1] & changed[:, 1:]
    first = np.where(sustained.any(axis=1), sustained.argmax(axis=1) + 1, 0)
    before = (first[:, None] == 0) | (np.arange(1, changed.shape[1]) < first[:, None])
    spikes = changed[:, :-1] & ~changed[:, 1:] & before
    return first * 5, {
        "confirmed": int((first > 0).sum()),
        "right_censored": int((first == 0).sum()),
        "pending_at_cutoff": int(((first == 0) & changed[:, -1]).sum()),
        "false_starts": int(spikes.sum()),
        "paths_with_false_starts": int(spikes.any(axis=1).sum()),
    }


def compare_times(prediction, observed):
    time, counts = transitions(prediction)
    matched = (time > 0) & (observed > 0)
    error = time[matched] - observed[matched]
    within = int((np.abs(error) <= 5).sum())
    union = int(((time > 0) | (observed > 0)).sum())
    return time, {
        **counts,
        "matched": len(error),
        "missed": int(((time == 0) & (observed > 0)).sum()),
        "false": int(((time > 0) & (observed == 0)).sum()),
        "neither": int(((time == 0) & (observed == 0)).sum()),
        "bias_min": float(error.mean()) if len(error) else None,
        "mae_min": float(np.abs(error).mean()) if len(error) else None,
        "within_5_min": within,
        "within_5_fraction_union": within / union if union else None,
    }


def evaluate(obs, lattice, names):
    """Use matched complete paths per cutoff, including clear and quiet issues."""
    if (
        obs.shape != (len(obs), 15, 9)
        or lattice.shape != (len(obs), len(names), 14, 9)
        or lattice.dtype != bool
        or not np.isin(obs, (-1, 0, 1)).all()
        or (obs[:, 0] < 0).any()
        or not len(names)
        or len(names) != len(set(names))
    ):
        raise ValueError("invalid observation, method or forecast layout")
    results = {}
    for n in STEPS:
        complete = (obs[:, 1 : n + 1] >= 0).all(axis=(1, 2))
        initial = obs[complete, 0].ravel().astype(bool)
        actual = (
            obs[complete, 1 : n + 1].transpose(0, 2, 1).reshape(-1, n)
            != initial[:, None]
        )
        state = {
            "complete_origins": int(complete.sum()),
            "missing_origins": int((~complete).sum()),
        }
        conditions = {"arrival": ~initial, "clearance": initial}
        truth = {}
        for key, take in conditions.items():
            truth[key], counts = transitions(actual[take])
            state[key] = {"paths": int(take.sum()), "observed": counts, "methods": {}}
        shared = {key: {} for key in conditions}
        for i, name in enumerate(names):
            paths = lattice[complete, i, :n].transpose(0, 2, 1).reshape(-1, n)
            changed = paths != initial[:, None]
            for key, take in conditions.items():
                time, state[key]["methods"][name] = compare_times(
                    changed[take], truth[key]
                )
                if name in ("spread", "combined"):
                    shared[key][name] = time

        # Different hit sets could lower reported MAE by dropping difficult transitions.
        for key, pair in shared.items():
            if len(pair) == 2:
                subset = (
                    (truth[key] > 0) & (pair["combined"] > 0) & (pair["spread"] > 0)
                )
                state[key]["common_matches"] = int(subset.sum())
                state[key]["common_mae_min"] = {
                    name: float(np.abs(time[subset] - truth[key][subset]).mean())
                    if subset.any()
                    else None
                    for name, time in pair.items()
                }
        results[str(n * 5)] = state
    return results


def run(block):
    if block == "confirmation" and not (HERE / "freeze.json").is_file():
        raise ValueError("freeze the radar comparison before opening confirmation")
    splits = json.loads((OUT / "splits.json").read_text())[block]
    expected = json.loads((HERE / "inventory.json").read_text())[block]
    digest = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
    if expected["digest"] != digest:
        raise ValueError(f"stale split for {block}")
    shards = sorted((OUT / block).glob("*.npz"))
    if not shards:
        raise FileNotFoundError(f"no replay shards for {block}")
    names, keys, obs, lattice = [], [], [], []
    signatures = set()
    for path in shards:
        with np.load(path, allow_pickle=False) as shard:
            signatures.add(str(shard["signature"]))
            if len(signatures) != 1 or not np.array_equal(
                shard["steps"], np.arange(1, 15)
            ):
                raise ValueError(
                    f"mixed replay signatures or wrong leads at {path.name}"
                )
            methods = shard["names"].tolist()
            if names and methods != names:
                raise ValueError(f"inconsistent method order at {path.name}")
            names = methods
            rows = shard["keys"].tolist()
            keys.extend(rows)
            obs.append(shard["obs"])
            lattice.append(shard["lattice"])
            if len(rows) != len(obs[-1]) or len(rows) != len(lattice[-1]):
                raise ValueError(f"incorrect row count at {path.name}")
    if sorted(keys) != sorted(splits):
        raise ValueError(f"replay issues differ from the {block} split")
    lock = HERE / "freeze.json"
    if lock.exists() and json.loads(lock.read_text())["signature"] not in signatures:
        raise ValueError(f"replay differs from the frozen signature in {block}")
    results = evaluate(np.concatenate(obs), np.concatenate(lattice), names)
    if results["70"]["complete_origins"] != expected["continuous"]:
        raise ValueError(f"incorrect number of complete sequences in {block}")
    return {
        "split_digest": digest,
        "replay_signature": signatures.pop(),
        "scan_minutes": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "blocks", nargs="+", choices=["development", "selection", "confirmation"]
    )
    args = parser.parse_args()
    report = {block: run(block) for block in args.blocks}
    (HERE / "timing.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
