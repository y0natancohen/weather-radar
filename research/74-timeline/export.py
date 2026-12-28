"""Reproduce the Phase 72 spatial flow fit and export only its coefficients."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/73-motion")]
import rain73

from research.rain_target import TARGET, require_target
from serving import timeline_motion as motion


def export(bank, patches, destination):
    data = rain73.reference(bank)
    require_target(data)
    context = rain73.context(data, patches)
    with np.load(bank / "trajectories.npz") as source:
        index = np.searchsorted(source["issue"], data["issue"] // 60)
        np.testing.assert_array_equal(source["issue"][index] * 60, data["issue"])
        raw = source["motion"][index][:, rain73.STEPS]
    features = np.concatenate(
        [context, np.sqrt(raw.reshape(*raw.shape[:2], 8))], axis=2
    )
    weights = rain73.estimate(features, data)
    fit = dict(
        target_id=TARGET, **motion.LAYOUT, **{k: v.tolist() for k, v in weights.items()}
    )
    motion.validate(fit)
    with np.load(bank / "spatial.npz") as saved:
        np.testing.assert_array_equal(saved["issue"], data["issue"])
        np.testing.assert_allclose(
            rain73.infer(features, weights), saved["spatial_flow"], rtol=0, atol=1e-8
        )
    destination.write_text(json.dumps(fit, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("patches", type=Path)
    parser.add_argument("destination", type=Path)
    export(**vars(parser.parse_args()))
