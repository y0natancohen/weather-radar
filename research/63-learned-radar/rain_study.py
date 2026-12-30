"""Evaluate radar-only proposals in the unchanged Phase 62 rain experiments."""

import argparse
import hashlib
import inspect
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "62-radar-tracking"
sys.path[:0] = [str(HERE), str(REF)]
import learned
import transfer as t

CUTOFF = int(datetime(2025, 4, 2, tzinfo=UTC).timestamp()) // 60
X, Y = np.asarray(t.live.pixel(*t.live.COAST)) - t.live.CENTER + 41
PATCH = np.s_[:, Y - 12 : Y + 13, X - 12 : X + 13]


def patch(paths):
    if len(paths) != 4:
        raise ValueError("Expected four input scans")
    return learned.features([t.frame(path) for path in paths])[PATCH].copy()


def source():
    return hashlib.sha256(inspect.getsource(learned.features).encode()).hexdigest()


def extract(args):
    jobs = list(t.schedule(args.data, args.evidence, args.input))
    stamps = np.asarray([k for k, _ in jobs])
    digest = t.fingerprint(jobs)
    with np.load(args.input / "transfer/rank_pure.npz") as rank:
        np.testing.assert_array_equal(stamps, rank["issue"])
        if digest != str(rank["inputs"]):
            raise ValueError("Unpaired input scans")
    print("Verified scans", len(jobs), flush=True)
    with ProcessPoolExecutor(
        max_workers=4, initializer=t.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        rows = []
        for i, v in enumerate(pool.map(patch, (p for _, p in jobs), chunksize=16)):
            rows.append(v)
            if i % 512 == 0:
                print(i, flush=True)
    np.savez(
        args.output / "patches.npz",
        features=np.stack(rows),
        issue=stamps,
        inputs=digest,
        source=source(),
    )


def project(stamps, patches, rank, config):
    # Before training closes, even the rain fitter must not see radar outputs
    # that were trained on their own future target scans.
    use = np.arange(len(stamps))
    if config["method"] in ("single", "dual"):
        use = use[stamps >= CUTOFF]
    out = rank.copy()
    for offset in range(0, len(use), 64):
        idx = use[offset : offset + 64]
        p, _ = learned.infer(patches[idx], config)
        if p.shape != (len(idx), 3, 25, 25) or not np.all((0 <= p) & (p <= 1)):
            raise ValueError("Invalid forecast patch")
        # Keep both unquantized rank covariates exactly matched to rank LK.
        out[idx, :, 0] = np.sqrt(p[:, :, 12, 12])
        out[idx, :, 2] = np.sqrt(np.einsum("nhyx,hyx->nh", p, t.WEIGHTS))
    return out


def predictors(args, stamps, ref, selection):
    # Frozen reference outputs predate the relocation of the LK helper.
    # Pin the entire original archives and their input and transport hashes.
    tracks = {}
    for key, name in (("rank_pure", "rank"), ("lk_combined", "combined")):
        path = args.input / "transfer" / f"{key}.npz"
        if t.checksum(path) != ref["features"][key]:
            raise ValueError("Tracker reference cache changed")
        with np.load(path) as control:
            np.testing.assert_array_equal(stamps, control["issue"])
            if (
                str(control["inputs"]) != ref["images"]
                or str(control["source"]) != ref["transport"]
            ):
                raise ValueError("Mismatched historical reference")
            tracks[name] = np.sqrt(control["projected"])
    with np.load(args.output / "patches.npz") as batch:
        np.testing.assert_array_equal(stamps, batch["issue"])
        if ref["images"] != str(batch["inputs"]):
            raise ValueError("Unpaired input scans")
        if source() != str(batch["source"]):
            raise ValueError("Tracker feature code changed")
        patches = batch["features"]
    if patches.shape != (len(stamps), 3, 25, 25, learned.CHANNELS):
        raise ValueError("Invalid radar features")
    # Check the entire patch bank against the independent Phase 62 pixel and
    # neighborhood forecasts to catch order or coordinate mistakes.
    approx = project(stamps, patches, tracks["rank"], {"method": "rank"})
    np.testing.assert_allclose(
        approx**2, tracks["rank"] ** 2, rtol=0, atol=0.5 / 255 + 1e-6
    )
    configs = json.loads((HERE / "arms.json").read_bytes())
    for key in ("single", "dual", "smooth"):
        config = configs[key]
        name = (
            "tracker" if config["method"] == selection["primary"] else config["method"]
        )
        tracks[name] = project(stamps, patches, tracks["rank"], config)
    if "tracker" not in tracks:
        tracks["tracker"] = tracks[selection["primary"]]
    return tracks


def reduce_panel(report, reference, cutoff):
    result = {k: report[k] for k in ("n", "weighted", "storms", "classes")}
    scores = result["scores"] = {}
    for model, row in report["scores"].items():
        if model != "tracker" and model in reference["scores"]:
            np.testing.assert_allclose(
                row["brier"], reference["scores"][model]["brier"], atol=1e-8, rtol=0
            )
        item = scores[model] = {k: row[k] for k in ("brier", "rps")}
        if cutoff in row["alerts"]:
            item.update(
                {
                    k: row["alerts"][cutoff][k]
                    for k in ("threshold", "precision", "recall", "f1")
                }
            )
        low = row["low_during_rain"]
        item["below_one_percent"] = [0, 0] if low is None else low[:2]
        for group in ("continuing", "cessation"):
            if row["groups"][group] is not None:
                item[group] = row["groups"][group][-1]
        if model != "tracker":
            diff = report["tracker_minus"][model]
            item["winner_minus_model"] = [diff["mean"], *diff["interval"]]
    result["cutoff"] = cutoff
    return result


def sensitivity(data, tracks, j, primary):
    """Refit every challenger on dates when both networks are available."""
    h = t.LEADS[j]
    x, w = data["regional"], data["weights"]
    stamps = data["stamps"][: len(x)]
    y = t.labels(data["mm"], stamps + h - data["start"])
    train, _, test = [m & (y >= 0) for m in t.replay.splits(stamps, h)]
    later = train & (stamps >= CUTOFF)
    q, _ = t.models(x, t.subset(tracks, slice(len(x))), j, y, w, later)
    regional = t.summarize(
        stamps[test],
        x[test],
        data["mm"],
        data["start"],
        h,
        t.subset(q, test),
        w[test],
        {},
        "grid",
    )
    mask = data["train"] & (data["stamps"][len(x) :] >= CUTOFF)
    coast, *_ = t.coast_report(dict(data, train=mask), tracks, j)

    def summary(result, population, n):
        if result["n"] != population["n"] or result["classes"] != population["classes"]:
            raise ValueError("Mismatched sensitivity panel")
        return {
            "training_rows": int(n),
            "brier": {k: v["brier"] for k, v in result["scores"].items()},
            "winner_minus_rank_ci95": result["tracker_minus"]["rank"]["interval"],
        }

    return {
        "regional_pooled": summary(
            regional, primary["regional"][str(h)]["pooled"], later.sum()
        ),
        "coast_benchmark": summary(
            coast["benchmark"], primary["coast"][str(h)]["benchmark"], mask.sum()
        ),
        "coast_receipt": summary(
            coast["receipt"], primary["coast"][str(h)]["receipt"], mask.sum()
        ),
    }


def verified_inputs(args):
    ref = json.loads((REF / "transfer.json").read_bytes())
    if t.checksum(args.panel) != ref["panel"] or any(
        t.checksum(args.evidence / k) != v for k, v in ref["phase61"].items()
    ):
        raise ValueError("Inputs differ from Phase 62")
    selection = json.loads((HERE / "selection.json").read_bytes())
    if t.checksum(HERE / "arms.json") != selection["arms_sha256"]:
        raise ValueError("Unregistered radar selection")
    data = t.inputs(args)
    tracks = predictors(args, data["stamps"], ref, selection)
    return data, tracks, selection


def evaluate(args):
    args.panel = args.output / "panel.npz"
    data, tracks, selection = verified_inputs(args)
    ref = json.loads((REF / "transfer.json").read_bytes())
    print("Matched controls and projections", list(tracks), flush=True)
    report = {
        "target_id": t.TARGET,
        "benchmark": t.CONTENT_SHA256,
        "winner": selection["primary"],
        "arms": selection["arms_sha256"],
        "reference": t.checksum(REF / "transfer.json"),
        "regional": {},
        "coast": {},
        "post_warmup": {},
    }
    score(args, data, tracks, ref, report)
    (HERE / "rain.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


def score(args, data, tracks, ref, report):
    submissions, later = [], []
    for j, h in enumerate(t.LEADS):
        print("Scoring", h, flush=True)
        regional, _ = t.regional_report(data, tracks, args, j)
        coast, _, submission, post = t.coast_report(data, tracks, j)
        submissions.append(submission)
        later.append(post)
        for product, panels in (("regional", regional), ("coast", coast)):
            key = str(h)
            report[product][key] = {}
            for panel, values in panels.items():
                cutoff = "served" if panel == "benchmark" else "earlier"
                report[product][key][panel] = reduce_panel(
                    values, ref[product][key][panel], cutoff
                )
                for row in values["scores"].values():
                    del row["curve"]
            (args.output / f"{product}_{h}.json").write_text(
                json.dumps(panels, allow_nan=False)
            )
        report["post_warmup"][str(h)] = sensitivity(data, tracks, j, report)
    pipeline = t.decisions_report(data, submissions, later, args.output)
    np.testing.assert_allclose(
        pipeline["brier"],
        np.mean(
            [
                panel["benchmark"]["scores"]["tracker"]["brier"]
                for panel in report["coast"].values()
            ]
        ),
        atol=1e-12,
        rtol=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "evidence", "input", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.extract:
        extract(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
