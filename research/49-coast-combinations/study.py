"""Select the ensemble on February, then score the locked methods on matched cases."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from blends import METHODS, fit, predict, score
from panels import CACHE, HERE, coast_binary, direct, index, indices, load_panel, minute

LOCK = HERE / "selection.json"
RESULTS = HERE / "scores.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def time_folds(rows):
    first = index(minute("2026-02-01"))
    ii = rows[:, 0]
    active = rows[:, 4].astype(bool)
    for week in range(4):
        start = first + week * 7 * 288
        stop = start + 7 * 288
        valid = active & (ii >= start) & (ii < stop)
        train = active & (
            (ii + (rows[:, 2] + 5) // 5 < start - 288) | (ii >= stop + 288)
        )
        yield train, valid


def metrics(panel, p):
    h, y = panel["rows"][:, 2:4].T
    scores = {}
    for name, m in (("active", panel["active"]), ("all", np.ones(len(y), bool))):
        scores[name] = {
            "brier": score(y[m], p[m], h[m]),
            "by_lead": {
                str(k): float(np.mean((y[m & (h == k)] - p[m & (h == k)]) ** 2))
                for k in (15, 30, 60)
            },
            "cases": int(m.sum()),
            "wet": int(y[m].sum()),
            "dry_mean_p": float(p[m & (y == 0)].mean()),
            "wet_mean_p": float(p[m & (y == 1)].mean()),
        }
    return scores


def select(archive):
    panel = load_panel("select", archive)
    h, y = panel["rows"][:, 2:4].T
    active = panel["active"]
    oof = {method: np.full(len(y), np.nan) for method in METHODS}
    folds = []
    for train, valid in time_folds(panel["rows"]):
        if not valid.any() or np.isfinite(oof["champion"][valid]).any():
            raise ValueError("Empty or overlapping selection week")
        folds.append(
            {
                "train": int(train.sum()),
                "test": int(valid.sum()),
                "test_wet": int(y[valid].sum()),
            }
        )
        for method in METHODS:
            oof[method][valid] = predict(fit(method, panel, train), panel)[valid]
    if any(not np.array_equal(np.isfinite(p), active) for p in oof.values()):
        raise ValueError(
            "Out-of-fold predictions must cover every active case exactly once"
        )
    scores = {k: score(y[active], p[active], h[active]) for k, p in oof.items()}
    data = {
        "winner": min(scores, key=scores.__getitem__),
        "oof": scores,
        "folds": folds,
        "counts": panel["counts"],
        "fits": {k: fit(k, panel, active) for k in METHODS},
        "input_sha256": {
            "reference": digest(archive),
            "experts_select": digest(CACHE / "experts-select.npz"),
        },
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
    }
    LOCK.write_text(json.dumps(data, indent=2) + "\n")
    print(
        json.dumps({k: data[k] for k in ("winner", "oof", "folds", "counts")}, indent=2)
    )


def city_sources(panel, forecasts, winner):
    with np.load(CACHE / "new-sources-city.npz", allow_pickle=False) as file:
        r = panel["rows"]
        idx = indices(file["rows"][:, :3])
        take = np.array([idx[tuple(row)] for row in r[:, :3]])
        np.testing.assert_array_equal(r[:, :4], file["rows"][take, :4])
        fit_weights = coast_binary.load_model()
        direct_scores = {}
        for packet in ("official", "municipal", "personal", "all"):
            p = direct(
                fit_weights,
                file["features_" + packet][take],
                file["fields"].tolist(),
                r,
                panel["base"],
                panel["active"],
            )
            direct_scores[packet] = metrics(panel, p)
            if packet == "all":
                np.testing.assert_allclose(p, panel["champion"], rtol=0, atol=1e-8)
        added = {}
        for k in file.files:
            if k.startswith("adjustment_"):
                adjustment = file[k][take]
                for name in dict.fromkeys(
                    ["champion", winner, "equal_roles", "signed_roles"]
                ):
                    p = forecasts[name].copy()
                    m = panel["active"].copy()
                    if k == "adjustment_municipal":
                        m &= file["municipal_available"][take]
                    elif k in (
                        "adjustment_personal_inference",
                        "adjustment_personal_both",
                    ):
                        m &= file["personal_available"][take]
                    elif k.startswith("adjustment_joint"):
                        m &= (
                            file["personal_available"][take]
                            | file["municipal_available"][take]
                        )
                    p[m] = np.clip(p[m] + adjustment[m], 0, 1)
                    added[name + "+" + k.removeprefix("adjustment_")] = metrics(
                        panel, p
                    )
        coverage = {
            k: int(file[k][take][panel["active"]].sum())
            for k in file.files
            if k in ("personal_available", "municipal_available")
        }
        return {
            "direct_inputs": direct_scores,
            "overlays": added,
            "active_coverage": coverage,
        }


def confirm(archive, periods):
    lock = json.loads(LOCK.read_text())
    if (
        digest(archive) != lock["input_sha256"]["reference"]
        or digest(HERE / "PROTOCOL.md") != lock["protocol_sha256"]
    ):
        raise ValueError("Inputs differ from February lock")
    data = {"selection_sha256": digest(LOCK), "winner": lock["winner"], "periods": {}}
    for split in periods:
        ref = archive if split == "test" else CACHE / f"reference-{split}.npz"
        panel = load_panel(split, ref)
        pred = {k: predict(v, panel) for k, v in lock["fits"].items()}
        scores = {k: metrics(panel, p) for k, p in pred.items()}
        for p in pred.values():
            np.testing.assert_array_equal(
                p[~panel["active"]], panel["base"][~panel["active"]]
            )
        if split == "test":
            np.testing.assert_allclose(
                scores["champion"]["active"]["brier"], 0.12841391, atol=1e-7
            )
        period = {"counts": panel["counts"], "scores": scores}
        if split == "city":
            period["source_tests"] = city_sources(panel, pred, lock["winner"])
        data["periods"][split] = period
        print(
            split,
            [(k, round(v["active"]["brier"], 6)) for k, v in scores.items()],
            flush=True,
        )
    RESULTS.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "confirm"])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--periods",
        nargs="+",
        choices=["spring", "test", "city"],
        default=["spring", "test", "city"],
    )
    args = parser.parse_args()
    if args.stage == "select":
        select(args.archive)
    else:
        confirm(args.archive, args.periods)
