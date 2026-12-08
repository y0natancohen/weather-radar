"""Frozen horizon-specific parameters shared by live grids and Coast replays."""
import json
from pathlib import Path

from champion import load_model

HORIZONS = (15, 30, 60)
# Twice the smoothed conditional counts from the historical five-class training fit.
EXPERIMENTAL_WET_COUNTS = {30: (87, 65, 209, 193), 60: (87, 65, 213, 199)}


def horizon_models():
    archive = Path(__file__).resolve().parents[1] / "research/32-maximum/model.json"
    coefficients = json.loads(archive.read_bytes())["growth_coefficients"]
    models = {15: load_model()}
    for lead, counts in EXPERIMENTAL_WET_COUNTS.items():
        models[lead] = coefficients[str(lead)], [n / sum(counts) for n in counts]
    return models
