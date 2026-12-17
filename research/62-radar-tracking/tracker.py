"""Offline radar champion registry. Never touches the rain serving configuration."""

import argparse
import json
import subprocess
from datetime import datetime

import numpy as np
import replay
from inventory import BLOCKS, minute
from radar_run import DIR, OUT, ROOT, digest
from tracker_benchmark import STEPS, assess, run_window, schedule, standings

REGISTRY = DIR / "tracker_champion.json"
FIRST_UNUSED = "20261218"
BASELINE = "combined"
METRIC = "mean-fss9-v1"
DEPENDENCIES = (
    "research/models.py",
    "evaluate.py",
    "rain.py",
    "serving/geometry.py",
    "uv.lock",
)


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def source_hash():
    files = [
        *sorted(p for p in DIR.glob("*.py") if not p.name.startswith("test_")),
        *(ROOT / name for name in DEPENDENCIES),
    ]
    return fingerprint(
        {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in files}
    )


def require_committed_sources():
    study = DIR.relative_to(ROOT)
    changes = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--ignored",
            "--untracked-files=all",
            "--",
            f":(glob){study}/*.py",
            f":(exclude,glob){study}/test_*.py",
            *DEPENDENCIES,
        ],
        cwd=ROOT,
    )
    if changes:
        raise ValueError("Commit the nominated implementation before evaluation")


def champion_forecast(frames):
    """Return coverage, rank and boundary flags at +15, +30 and +60."""
    name = registry(REGISTRY.read_bytes())["champion"]
    return next(replay.predict(frames, (name,), STEPS))


def methods(candidate, incumbent):
    if incumbent not in replay.NAMES or incumbent == "still":
        raise ValueError("Unknown incumbent")
    refs = tuple(dict.fromkeys((incumbent, BASELINE, "still")))
    if candidate not in replay.NAMES or candidate in refs:
        raise ValueError("Expected one distinct radar challenger")
    return (candidate, *refs)


def validate_window(window, used_before):
    start, end = window
    for date in (start, end, used_before):
        if len(date) != 8 or not date.isdigit():
            raise ValueError("Expected YYYYMMDD")
        datetime.strptime(date, "%Y%m%d")
    if not FIRST_UNUSED <= used_before <= start < end:
        raise ValueError("Reused or invalid evaluation window")


def nomination(state, candidate, window):
    validate_window(window, state["used_before"])
    methods(candidate, state["champion"])
    index = (OUT / "index.json").read_bytes()
    data = json.loads(index)
    rows = [r for r in data.values() if "error" not in r]
    start, end = (minute(x + "0000") for x in window)
    times = [r["t"] for r in rows]
    if not times or min(times) >= start or max(times) < end:
        raise ValueError("Archive must bracket both evaluation boundaries")
    schedule(data, window)
    images = {r["sha"] for r in rows if start <= r["t"] < end}
    decoded = {}
    for sha in images:
        raw = (OUT / "decoded" / f"{sha}.bin").read_bytes()
        if len(raw) != 328**2 or np.frombuffer(raw, np.uint8).max() > 16:
            raise ValueError("Invalid decoded radar image")
        decoded[sha] = digest(raw)
    return {
        "decoded": fingerprint(decoded),
        "candidate": candidate,
        "incumbent": state["champion"],
        "window": window,
        "index": digest(index),
        "source": source_hash(),
    }


def evaluate(state, workers):
    pending = state["pending"]
    if pending is None:
        raise ValueError("Commit a nomination before evaluation")
    candidate, window = pending["candidate"], pending["window"]
    if pending != nomination(state, candidate, window):
        raise ValueError("Nomination, source or archive changed")
    names = methods(candidate, state["champion"])
    totals, counts, evidence = run_window(names, window, workers)
    if pending["index"] != evidence["index"] or pending != nomination(
        state, candidate, window
    ):
        raise ValueError("Inputs changed during evaluation")
    result = assess(names, totals, counts)
    winner = state["champion"] if result["failures"] else candidate
    return {
        "registry": fingerprint(state),
        "nomination": pending,
        "evidence": evidence,
        "result": result,
        "winner": winner,
    }


def record(state, decision, approval):
    if state["pending"] is None or decision["registry"] != fingerprint(state):
        raise ValueError("Stale decision")
    if approval != fingerprint(decision):
        raise ValueError("Approval does not match the replayed decision")
    return {
        "metric": METRIC,
        "champion": decision["winner"],
        "used_before": state["pending"]["window"][1],
        "pending": None,
        "history": [*state["history"], decision],
    }


def registry(raw):
    state = json.loads(raw)
    champion, cutoff = BASELINE, FIRST_UNUSED
    for entry in state["history"]:
        proposal = entry["nomination"]
        validate_window(proposal["window"], cutoff)
        methods(proposal["candidate"], champion)
        if proposal["incumbent"] != champion:
            raise ValueError("Broken incumbent history")
        if not entry["result"]["failures"]:
            champion = proposal["candidate"]
        if entry["winner"] != champion:
            raise ValueError("Winner disagrees with the evaluation")
        cutoff = proposal["window"][1]
    if (state["metric"], state["champion"], state["used_before"]) != (
        METRIC,
        champion,
        cutoff,
    ):
        raise ValueError("Tracker registry disagrees with decision history")
    return state


def report_json(value):
    return json.dumps(value, indent=2, allow_nan=False)


def save(state):
    tmp = REGISTRY.with_suffix(".tmp")
    tmp.write_text(report_json(state) + "\n")
    tmp.replace(REGISTRY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("standings")
    nominate = actions.add_parser("nominate")
    nominate.add_argument("candidate", choices=replay.NAMES)
    nominate.add_argument("start")
    nominate.add_argument("end")
    for command in ("historical", "evaluate", "record"):
        sub = actions.add_parser(command)
        sub.add_argument("--workers", type=int, default=4)
        if command == "record":
            sub.add_argument("--approve", required=True)
    args = parser.parse_args()
    if args.action == "standings":
        print(report_json(standings()))
        return
    if args.action == "historical":
        names = methods("rank", BASELINE)
        totals, counts, evidence = run_window(
            names, BLOCKS["confirmation"], args.workers
        )
        print(
            report_json(
                {
                    "retrospective": True,
                    "evidence": evidence,
                    "result": assess(names, totals, counts),
                }
            )
        )
        return
    original = REGISTRY.read_bytes()
    state = registry(original)
    if args.action == "nominate":
        if state["pending"] is not None:
            raise ValueError("Resolve the registered challenge first")
        save(
            dict(
                state, pending=nomination(state, args.candidate, [args.start, args.end])
            )
        )
        return
    committed = subprocess.check_output(
        ["git", "show", f"HEAD:{REGISTRY.relative_to(ROOT)}"], cwd=ROOT
    )
    if committed != original:
        raise ValueError("Commit the nomination before evaluation")
    require_committed_sources()
    decision = evaluate(state, args.workers)
    print(report_json({"decision": decision, "digest": fingerprint(decision)}))
    if args.action == "record":
        if REGISTRY.read_bytes() != original:
            raise ValueError("Registry changed during evaluation")
        save(record(state, decision, args.approve))


if __name__ == "__main__":
    main()
