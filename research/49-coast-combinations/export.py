"""Export the fitted expert parameters for dependency-free Coast inference."""

import gzip
import json
from pathlib import Path

import numpy as np
from blends import ROLES
from experiment import design


def tree(model, fields, arm, view, regression=False):
    columns = design(np.arange(len(fields))[None, :], fields, arm)[0]
    trees = []
    for (estimator,) in model._predictors:
        nodes = []
        for n in estimator.nodes:
            if n["is_leaf"]:
                nodes.append([float(n["value"])])
            else:
                nodes.append(
                    [
                        int(n["feature_idx"]),
                        float(np.clip(n["num_threshold"], -1e308, 1e308)),
                        int(n["left"]),
                        int(n["right"]),
                        bool(n["missing_go_to_left"]),
                    ]
                )
        trees.append(nodes)
    return {
        "fields": [fields[i] for i in columns],
        "view": view,
        "trees": trees,
        "intercept": float(model._baseline_prediction.item()),
        "regression": regression,
    }


def neural(scale, models, fields):
    return {
        "fields": fields,
        "mean": scale.mean_.tolist(),
        "scale": scale.scale_.tolist(),
        "nets": [
            [
                m.coefs_[0].T.tolist(),
                m.intercepts_[0].tolist(),
                m.coefs_[1][:, 0].tolist(),
                float(m.intercepts_[1][0]),
            ]
            for m in models
        ],
    }


def write(models, dest):
    here = Path(__file__).resolve().parent
    selection = json.loads((here / "selection.json").read_text())
    assert set(models) == {k for keys in ROLES.values() for k in keys}
    data = {
        "groups": list(ROLES.values()),
        "experts": models,
        "fit": selection["fits"]["signed_roles"],
    }
    dest.write_bytes(
        gzip.compress(
            json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
