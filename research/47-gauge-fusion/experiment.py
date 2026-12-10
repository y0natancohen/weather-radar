"""Select models on February, then evaluate frozen choices on later storms."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from features47 import CORE, LEADS, Network
from panel import CACHE
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ALL = "rad sector local peer geom surface airport nwp ir sonde"
# Family, learner, and sensor availability during fitting.
ARMS = {
    "climate": ("", "constant", "full"),
    "radar": ("rad sector", "boost", "full"),
    "radar_linear": ("rad sector", "linear", "full"),
    "gauges": ("local peer geom", "boost", "mixed"),
    "radar_local": ("rad sector local", "boost", "full"),
    "radar_neighbors": ("rad sector peer geom", "boost", "mixed"),
    "radar_network": ("rad sector local peer geom", "boost", "mixed"),
    "weather": ("surface airport nwp ir sonde", "boost", "mixed"),
    "radar_nwp": ("rad sector nwp", "boost", "full"),
    "all_full": (ALL, "boost", "full"),
    "all_masked": (ALL, "boost", "mixed"),
    "all_linear": (ALL, "linear", "mixed"),
    "all_shallow": (ALL, "shallow", "mixed"),
    "all_deep": (ALL, "deep", "mixed"),
    "no_meters": ("rad sector surface airport nwp ir sonde", "boost", "mixed"),
    "no_radar": ("local peer geom surface airport nwp ir sonde", "boost", "mixed"),
}
for name in ("nwp", "ir", "airport", "sonde", "surface", "sector", "geom"):
    ARMS["without_" + name] = (
        " ".join(v for v in ALL.split() if v != name),
        "boost",
        "mixed",
    )


def assemble(net, split, sites, blocked, mode, delay=0, width=10):
    X = []
    records = []
    for j in sites:
        for lead in LEADS:
            ids, y = net.rows(split, j, lead, width)
            if not len(ids):
                continue
            vals, names, active, valid = net.features(
                ids, j, lead, blocked=blocked, mode=mode, extra_delay=delay
            )
            X.append(vals)
            records.append(
                np.column_stack(
                    (ids, np.full(len(y), j), np.full(len(y), lead), y, active, valid)
                )
            )
    if not X:
        raise ValueError(f"No supported {split} cases")
    return np.concatenate(X), names, np.concatenate(records)


def design(x, names, arm):
    families, learner, _ = ARMS[arm]
    selected = {"base", *families.split()}
    vals = x[:, [n.split("_")[0] in selected for n in names]]
    if learner == "linear":
        return np.column_stack((np.nan_to_num(vals), ~np.isfinite(vals)))
    return vals


def fit(x, names, r, arm):
    kind = ARMS[arm][1]
    if kind == "constant":
        return float(r[:, 3].mean())
    # Preserve natural frequency and the same sample of rows for all arms in a fold.
    sample = np.random.default_rng(4703).choice(
        len(x), min(120000, len(x)), replace=False
    )
    if kind == "linear":
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.05, max_iter=300)
        )
    else:
        leaves = {"shallow": 5, "boost": 12, "deep": 27}[kind]
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            max_iter=80,
            learning_rate=0.08,
            l2_regularization=6,
            min_samples_leaf=80,
            early_stopping=False,
            random_state=47,
        )
    return model.fit(design(x[sample], names, arm), r[sample, 3])


def predict(model, x, names, arm):
    if isinstance(model, float):
        return np.full(len(x), model)
    return model.predict_proba(design(x, names, arm))[:, 1]


def score(r, p):
    keep = (r[:, 4] == 1) & (r[:, 5] == 1)
    groups = np.unique(r[keep, 1:3], axis=0)
    return float(
        np.mean(
            [
                np.mean((p[m] - r[m, 3]) ** 2)
                for j, h in groups
                if (m := keep & (r[:, 1] == j) & (r[:, 2] == h)).any()
            ]
        )
    )


def run(fold, phase, width=10):
    net = Network()
    all_ids = [i for i, s in enumerate(net.sites) if s in CORE]
    blocked = () if fold == "pooled" else (net.sites.index(fold),)
    train_sites = [i for i in all_ids if i not in blocked and (i, width) in net.labels]
    tag = f"{fold}-{width}"
    path = HERE / f"lock-{tag}.json"
    modes = ("full", "hidden") if not blocked else ("hidden",)
    modeldir = CACHE / f"fits-{tag}"
    modeldir.mkdir(exist_ok=True)
    if phase == "select":
        tr = {
            m: assemble(net, "train", train_sites, blocked, m, width=width)
            for m in ("full", "mixed")
        }
        val = {
            m: assemble(net, "select", train_sites, blocked, m, width=width)
            for m in modes
        }
        scores = {m: {} for m in modes}
        for a, (_, _, train_mode) in ARMS.items():
            x, n, r = tr[train_mode]
            model = fit(x, n, r, a)
            (modeldir / (a + ".pkl")).write_bytes(pickle.dumps(model))
            for m, (vx, vn, vr) in val.items():
                scores[m][a] = score(vr, predict(model, vx, vn, a))
            print(fold, width, a, scores[m][a], flush=True)
        winners = {m: min(scores[m], key=scores[m].get) for m in modes}
        path.write_text(
            json.dumps(
                {
                    "winner": winners,
                    "selection": scores,
                    "train": len(tr["full"][2]),
                    "selection_cases": len(val[modes[0]][2]),
                    "trained_on": [net.sites[i] for i in train_sites],
                },
                indent=2,
            )
            + "\n"
        )
        return
    lock = json.loads(path.read_text())
    for split in ("spring",) if phase == "spring" else ("test", "city"):
        if split == "city" and blocked:
            continue
        targets = (
            (list(blocked) if blocked else train_sites)
            if split != "city"
            else [
                j
                for j, s in enumerate(net.sites)
                if s not in CORE and (j, width) in net.labels
            ]
        )
        if not targets:
            continue
        for mode in modes:
            for delay in (0, 10):
                x, n, r = assemble(net, split, targets, blocked, mode, delay, width)
                predictions = {}
                # Secondary arms describe mechanisms; lock-file choices determine headline results.
                arms = (
                    ARMS
                    if not delay and not blocked
                    else sorted(
                        {"radar", "radar_local", "all_masked", lock["winner"][mode]}
                    )
                )
                for a in arms:
                    model = pickle.loads((modeldir / (a + ".pkl")).read_bytes())
                    predictions[a] = predict(model, x, n, a).astype(np.float32)
                np.savez_compressed(
                    CACHE / f"pred-{tag}-{split}-{mode}-{delay}.npz",
                    rows=r,
                    availability=np.mean(np.isfinite(x), axis=0),
                    fields=n,
                    **predictions,
                )
    print("finished", tag, phase, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", choices=["pooled", *CORE])
    p.add_argument("phase", choices=["select", "confirm", "spring"])
    p.add_argument("--width", type=int, default=10, choices=(10, 15))
    a = p.parse_args()
    run(a.fold, a.phase, a.width)
