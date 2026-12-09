"""Replay fixed municipal and personal-station add-ons at Tel Aviv Coast."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "48-source-roles"))

import e10
from common import CORE, Network, assemble, fit, predict
from e09 import city_station_names
from panel import aligned_sum, index, minute

CACHE = ROOT / ".radar-week/49"
WEIGHT = 0.25


def personal_forecasts(network, rows, off, municipal, personal, blocked):
    """Keep the extra gauge labels and every expert outcome at native 15 minutes."""
    official = [network.sites.index(name) for name in e10.OFFICIAL]
    archived, _, archived_rows = assemble(
        network, "train", official, blocked, "full", width=e10.WIDTH
    )
    sample = np.random.default_rng(4810).choice(
        len(archived_rows),
        min(len(archived_rows), e10.TRAINING_ROW_LIMIT),
        replace=False,
    )
    recent_official, recent_peers, recent_rows = e10.recent(
        network,
        official,
        blocked,
        personal,
        e10.RECENT_START,
        e10.EVALUATION_START,
        "full",
    )
    gauge_features, gauge_peers, gauge_rows = e10.recent(
        network,
        personal,
        blocked,
        personal,
        e10.RECENT_START,
        e10.EVALUATION_START,
        "full",
    )
    fit_cutoff = index(minute(e10.EVALUATION_START))
    for source_rows in (archived_rows[sample], recent_rows, gauge_rows):
        if np.any(source_rows[:, 0] + (source_rows[:, 2] + 5) // 5 >= fit_cutoff):
            raise ValueError("A personal expert's training target ends in evaluation")
    if not np.isin(gauge_rows[:, 1], personal).all():
        raise ValueError("Expected personal gauges as the only extra labels")

    official_features = np.vstack([archived[sample], recent_official])
    official_peers = np.vstack(
        [np.full((len(sample), recent_peers.shape[1]), np.nan), recent_peers]
    )
    official_labels = np.r_[archived_rows[sample, 3], recent_rows[:, 3]]
    city_peers = e10.personal_features(network, rows[:, 0], int(rows[0, 1]), personal)
    masked_peers = np.full_like(city_peers, np.nan)

    expanded_features = np.vstack([official_features, gauge_features])
    expanded_labels = np.r_[official_labels, gauge_rows[:, 3]]
    official_model = e10.train(official_features, official_labels)
    label_model = e10.train(expanded_features, expanded_labels)
    input_model = e10.train(
        np.column_stack([official_features, official_peers]), official_labels
    )
    joint_model = e10.train(
        np.column_stack([expanded_features, np.vstack([official_peers, gauge_peers])]),
        expanded_labels,
    )
    p = {
        "personal_baseline": official_model.predict_proba(off)[:, 1],
        "personal_labels_only": label_model.predict_proba(off)[:, 1],
        "personal_inputs_only": input_model.predict_proba(
            np.column_stack([off, city_peers])
        )[:, 1],
        "personal_inputs_only_masked_same_fit": input_model.predict_proba(
            np.column_stack([off, masked_peers])
        )[:, 1],
        "personal_both": joint_model.predict_proba(np.column_stack([off, city_peers]))[
            :, 1
        ],
        "personal_both_masked_same_fit": joint_model.predict_proba(
            np.column_stack([off, masked_peers])
        )[:, 1],
        "personal_both_municipal": joint_model.predict_proba(
            np.column_stack([municipal, city_peers])
        )[:, 1],
        "personal_available": np.isfinite(city_peers).any(axis=1),
        "personal_extra_training_rows": np.array(len(gauge_rows)),
        "personal_extra_wet_training_rows": np.array(gauge_rows[:, 3].sum()),
    }
    return p


def build():
    network = Network()
    coast = network.sites.index("coast")
    city = tuple(network.sites.index(name) for name in city_station_names())
    personal = tuple(network.sites.index(name) for name in e10.PERSONAL)
    official = [network.sites.index(name) for name in CORE]
    blocked = city + personal
    for name, station in zip(e10.PERSONAL, personal, strict=True):
        e10.update_personal(network, name, station)
    e10.update_coast(network)
    network.labels[coast, 10] = aligned_sum(network.data["rain"][:, coast], 5, 10)

    training, fields, tr = assemble(network, "train", official, blocked, "mixed")
    donors = {
        "official": blocked,
        "municipal": personal,
        "personal": city,
        "all": (),
    }
    weather = {}
    for label, exclusions in donors.items():
        features, data_fields, data_rows = assemble(
            network, "city", [coast], exclusions, "full"
        )
        keep = data_rows[:, 0] + (data_rows[:, 2] + 5) // 5 < index(
            minute(e10.EVALUATION_END)
        )
        if fields != data_fields or not keep.any():
            raise ValueError("Expected compatible Coast forecasts before December 9")
        if label == "official":
            rows = data_rows[keep]
        np.testing.assert_array_equal(rows, data_rows[keep])
        weather[label] = features[keep]

    is_peer = np.array([name.startswith(("peer_", "geom_")) for name in fields])
    for features in weather.values():
        np.testing.assert_array_equal(
            weather["official"][:, ~is_peer], features[:, ~is_peer]
        )

    predictions = {}
    for arm in ("radar_network", "all_masked"):
        model = fit(training, fields, tr, arm)
        for label, features in weather.items():
            predictions[f"{arm}_{label}"] = predict(model, features, fields, arm)
    personal_predictions = personal_forecasts(
        network, rows, weather["official"], weather["municipal"], personal, blocked
    )
    predictions.update(personal_predictions)
    predictions["municipal_available"] = np.isfinite(
        network.history[rows[:, 0, None] - e10.GAUGE_DELAY // 5, city, 0]
    ).any(axis=1)
    for v in ("municipal_available", "personal_available"):
        if not predictions[v].any():
            raise ValueError(f"No observations for {v}")
    np.testing.assert_array_equal(
        predictions["personal_both"][~predictions["personal_available"]],
        predictions["personal_both_masked_same_fit"][
            ~predictions["personal_available"]
        ],
    )

    differences = {
        "municipal": predictions["radar_network_municipal"]
        - predictions["radar_network_official"],
        "personal_inference": predictions["personal_both"]
        - predictions["personal_both_masked_same_fit"],
        "personal_labels": predictions["personal_labels_only"]
        - predictions["personal_baseline"],
        "personal_both": predictions["personal_both"]
        - predictions["personal_baseline"],
        "joint_sources": predictions["personal_both_municipal"]
        - predictions["personal_baseline"],
        "joint_generic_history": predictions["radar_network_all"]
        - predictions["radar_network_official"],
    }
    for k, values in differences.items():
        predictions[f"adjustment_{k}"] = WEIGHT * values
    path = CACHE / "new-sources-city.npz"
    temporary = path.with_name("new-sources-city.tmp.npz")
    np.savez_compressed(
        temporary,
        rows=rows,
        fields=fields,
        weight=WEIGHT,
        **{f"features_{k}": v for k, v in weather.items()},
        **predictions,
    )
    temporary.replace(path)
    print(f"{len(rows)} Coast ten-minute forecasts, {int(rows[:, 3].sum())} wet")
    for k in ("municipal_available", "personal_available"):
        print(k, predictions[k].sum())
    print(
        "Personal native fifteen-minute training rows:",
        predictions["personal_extra_training_rows"],
        "wet:",
        predictions["personal_extra_wet_training_rows"],
    )
    print(path)


if __name__ == "__main__":
    build()
