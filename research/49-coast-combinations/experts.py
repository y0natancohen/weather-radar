"""Rebuild the first eight source-role experiments as matched Coast forecasts."""

import argparse
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parent / "48-source-roles"))
import e04
import e07
import e08
import e10
import export
from common import CORE, Network, assemble, fit, predict
from experiment import design
from panel import aligned_sum

SPLITS = ("select", "test", "spring", "city")


def coast_packets(net, coast, kfar):
    named_only = tuple(i for i in range(len(net.sites)) if i != kfar)
    packets = {}
    for split in SPLITS:
        if split == "city":
            e10.update_coast(net)
            net.labels[coast, 10] = aligned_sum(net.data["rain"][:, coast], 5, 10)
        views = {
            "full": assemble(net, split, [coast], (), "full"),
            "local_hidden": assemble(net, split, [coast], (coast,), "hidden"),
            "named_donor": assemble(net, split, [coast], named_only, "hidden"),
            "no_gauges": assemble(net, split, [coast], (), "no_network"),
            "relative": e04.dataset(net, split, "coast"),
        }
        for _, _, rows in views.values():
            np.testing.assert_array_equal(rows, views["full"][2])
        packets[split] = views
    return packets


def project_tree(store, models, packets, key, training, arm, *, view="full"):
    model = fit(*training, arm)
    project_fitted_tree(store, models, packets, key, model, arm, view=view)


def project_fitted_tree(store, models, packets, key, model, arm, *, view):
    models[key] = export.tree(model, packets["select"][view][1], arm, view)
    for split, views in packets.items():
        x, names, _ = views[view]
        store[split][key] = predict(model, x, names, arm)


def tree_experts(
    net, store, models, packets, train_full, train_mixed, sites, coast, kfar
):
    for arm in ("radar", "radar_local", "radar_neighbors", "radar_network"):
        project_tree(store, models, packets, arm, train_full, arm)
    mixed_gauges = fit(*train_mixed, "radar_network")
    project_fitted_tree(
        store,
        models,
        packets,
        "radar_network_mixed",
        mixed_gauges,
        "radar_network",
        view="full",
    )
    project_fitted_tree(
        store,
        models,
        packets,
        "radar_network_mixed_local_hidden",
        mixed_gauges,
        "radar_network",
        view="local_hidden",
    )

    for arm, training in (("all_full", train_full), ("all_masked", train_mixed)):
        model = fit(*training, arm)
        project_fitted_tree(store, models, packets, arm, model, arm, view="full")
        project_fitted_tree(
            store,
            models,
            packets,
            arm + "_local_hidden",
            model,
            arm,
            view="local_hidden",
        )

    donors = [site for site in sites if site != coast]
    strict_full = assemble(net, "train", donors, (coast,), "full")
    strict_mixed = assemble(net, "train", donors, (coast,), "mixed")
    for training in (strict_full, strict_mixed):
        if coast in training[2][:, 1]:
            raise ValueError("Coast labels entered a strict holdout fit")
    for arm, training in (
        ("radar", strict_full),
        ("all_full", strict_full),
        ("all_masked", strict_mixed),
    ):
        project_tree(
            store, models, packets, "strict_" + arm, training, arm, view="local_hidden"
        )
    named_donor = fit(*strict_mixed, "radar_network")
    for key, view in (("only_named_donor", "named_donor"), ("no_gauges", "no_gauges")):
        project_fitted_tree(
            store, models, packets, key, named_donor, "radar_network", view=view
        )

    station_train = [e04.dataset(net, "train", net.sites[i]) for i in (coast, kfar)]
    indices = e04.shared_indices(*(packet[2] for packet in station_train))
    for site, (x, names, rows), keep in zip(
        ("coast", "kfar"), station_train, indices, strict=True
    ):
        project_tree(
            store,
            models,
            packets,
            site + "_relative_radar",
            (x[keep], names, rows[keep]),
            "radar",
            view="relative",
        )


def distillation_experts(store, models, packets, train_full):
    x, names, rows = train_full
    soft, _ = e07.chronological_labels(x, names, rows)
    hard = rows[:, 3]
    matched = e07.sample(np.flatnonzero(np.isfinite(soft)))
    unrestricted = e07.sample(np.arange(len(hard)))
    train = design(x, names, e07.STUDENT)
    mixed = (1 - e07.TEACHER_WEIGHT) * hard[matched] + e07.TEACHER_WEIGHT * soft[
        matched
    ]
    for key, sample, target in (
        ("hard_matched", matched, hard[matched]),
        ("distilled_matched", matched, mixed),
        ("hard_all_2025_eligible", unrestricted, hard[unrestricted]),
    ):
        model = e07.student(train[sample], target)
        models[key] = export.tree(model, names, e07.STUDENT, "full", regression=True)
        for split, views in packets.items():
            x, names, _ = views["full"]
            store[split][key] = np.clip(
                model.predict(design(x, names, e07.STUDENT)), 0, 1
            )


def auxiliary_experts(net, store, models, packets, train_full):
    x, fields, rows = train_full
    available, echo_wet = e08.future_echo(net.data["radar"], rows)
    common = np.flatnonzero(available)
    random = np.random.default_rng(4808)
    count = min(len(common), e08.SAMPLE_SIZE)
    matched = np.sort(random.choice(common, count, replace=False))
    unrestricted = np.sort(random.choice(len(rows), count, replace=False))
    y = rows[:, 3]
    eval_arrays = [packets[split]["full"][0] for split in SPLITS]
    for key, sample, targets in (
        ("gauge_only_matched", matched, y[matched]),
        (
            "gauge_and_future_radar",
            matched,
            np.column_stack((y[matched], echo_wet[matched])),
        ),
        ("gauge_only_unrestricted", unrestricted, y[unrestricted]),
    ):
        scale, networks = e08.fit_models(x[sample], targets)
        models[key] = export.neural(scale, networks, fields)
        forecasts = e08.project_models(scale, networks, eval_arrays, targets.ndim == 2)
        for split, forecast in zip(SPLITS, forecasts, strict=True):
            store[split][key] = forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=STUDY.parents[1] / ".radar-week/49"
    )
    parser.add_argument("--export-blend", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    net = Network()
    sites = [net.sites.index(name) for name in CORE]
    coast, kfar = [net.sites.index(name) for name in ("coast", "kfar")]
    train_full = assemble(net, "train", sites, (), "full")
    train_mixed = assemble(net, "train", sites, (), "mixed")
    np.testing.assert_array_equal(train_full[2], train_mixed[2])
    packets = coast_packets(net, coast, kfar)
    store = {split: {} for split in SPLITS}

    models = {}
    tree_experts(
        net, store, models, packets, train_full, train_mixed, sites, coast, kfar
    )
    print("Tree and donor forecasts fitted", flush=True)
    distillation_experts(store, models, packets, train_full)
    print("Distillation and hard-label forecasts fitted", flush=True)
    auxiliary_experts(net, store, models, packets, train_full)
    print("Paired radar and gauge auxiliary forecasts fitted", flush=True)

    if args.export_blend:
        export.write(models, args.export_blend)
    for split, predictions in store.items():
        rows = packets[split]["full"][2]
        if len(np.unique(rows[:, :3], axis=0)) != len(rows):
            raise ValueError(f"Duplicate Coast forecasts for {split}")
        for key, p in predictions.items():
            if (
                p.shape != (len(rows),)
                or not (np.isfinite(p) & (0 <= p) & (p <= 1)).all()
            ):
                raise ValueError(f"Invalid probabilities from {key} for {split}")
        path = args.output_dir / f"experts-{split}.npz"
        partial = path.with_suffix(".tmp.npz")
        np.savez_compressed(partial, rows=rows, **predictions)
        partial.replace(path)
        print(
            f"{split}: {len(predictions)} forecasts per case on {len(rows)} cases",
            flush=True,
        )


if __name__ == "__main__":
    main()
